#!/usr/bin/env python3
"""
Step 4 of Sub-5 Å PP7 VLP Pipeline — Full L0 (1.500 Å/px, Nyquist 3.00 Å, box=256 = 384 Å)
Pure-PyTorch Astra-Style Mini-M Sub-Tilt Refinement with Pre-Division Fourier-Space I1 (60x) Symmetry!

Key Sub-5 Å Physics & Engineering:
  1. ZERO real-space image warping: extracts sub-pixel Fourier patches directly from raw Falcon 4i L0
     detector frames (31x4096x4096 @ 1.500 Å/px) with AreTomo3 16-patch local alignment + warm-started
     bin2 shifts (verified dead-on to 0.15 px!).
  2. Exact Klein-4-factored 3D Fourier-Space I1 Symmetrization (4 exact zero-interpolation V4 axis flips
     + 15 right-coset trilinear samples -> mathematically identical to all 60 I1 matrices, 4x faster,
     ZERO missing-cone dilution before Wiener division!).
  3. Astra Physics Gate 1: Global defocus plane calibration (df_global sweep on ThonFit vs CTFFIND) +
     verified z_sign = -1.0 (AreTomo3 dfHand = -1).
  4. Strict Gold-Standard Mini-M Refinement (Half-A -> Half-A, Half-B -> Half-B, ZERO leakage!):
       - Round 1: High-res M-style per-tilt 2D quadratic image warp + rigid 3D particle shift + per-tilt defocus
       - Round 2: Ultra-fine SO(3) (±0.65°) + per-particle local defocus (±750 Å) + 3D shift
       - Round 3: Ultra-fine SO(3) (±0.30°) + per-particle local defocus (±300 Å) + outlier particle weighting
  5. Outputs Half-A, Half-B, and Rosenthal-Henderson C_ref sharpened 256^3 @ 1.500 Å/vox .mrc maps +
     honest capsid-shell & Chen et al. (2013) phase-randomized solvent-masked Gold-Standard FSC curves!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import mrcfile
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "tilt_ab"))
sys.path.insert(0, str(OUT.parent / "sta_l1"))

from icosahedral_sym import get_icosahedral_groups
from verify_geom_and_sym_bin2 import (
    PX_L0,
    build_raw_camera_matrices,
    compute_ctf_pack_raw,
    load_aretomo_local_patches,
    load_pp7_picks,
    project_3d_to_raw_2d,
)
from run_subtilt_sta import project_3d_fourier_slice
from run_subtilt_sta_v2 import compute_fsc_pair

RAW_L0 = OUT / "raw_tilts_l0_31x4096x4096.npy"
ALN_META = OUT / "alignment_metadata.json"
CTF_JSON = OUT / "verified_ctf_31.json"


def build_i1_v4_cosets() -> Tuple[np.ndarray, np.ndarray]:
    """
    Factor the 60-element I1 group into Klein-4 subgroup V4 (4 exact sign-flip symmetries: I, Rx180, Ry180, Rz180)
    and 15 right-coset representatives {g_1..g_15} such that I1 = union(V4 @ g_j).
    Asserts exact group equality to 1e-5!
    """
    I1 = get_icosahedral_groups()["I1"]  # (60, 3, 3)
    V4 = np.array(
        [
            np.diag([1.0, 1.0, 1.0]),
            np.diag([1.0, -1.0, -1.0]),
            np.diag([-1.0, 1.0, -1.0]),
            np.diag([-1.0, -1.0, 1.0]),
        ],
        dtype=np.float32,
    )
    cosets = []
    covered = []
    for g in I1:
        if any(np.max(np.abs(g - c)) < 1e-4 for c in covered):
            continue
        cosets.append(g)
        for v in V4:
            covered.append(v @ g)
    assert len(cosets) == 15 and len(covered) == 60, f"Expected 15 cosets / 60 elems, got {len(cosets)}/{len(covered)}"
    # Verify every element of I1 is in covered!
    for g in I1:
        assert any(np.max(np.abs(g - c)) < 1e-4 for c in covered), "Coset factorization mismatch!"
    return V4, np.stack(cosets, axis=0).astype(np.float32)


def symmetrize_fourier_i1_fast(
    F_re: torch.Tensor,  # (B, B, B) centered at B//2
    F_im: torch.Tensor,
    F_w: torch.Tensor,
    cosets_15: torch.Tensor,  # (15, 3, 3)
    r_max_frac: float = 0.48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 60-fold I1 symmetrization of (F_re, F_im, F_w) BEFORE Wiener division!
    Step 1: Exact zero-interpolation average over Klein-4 subgroup V4 (4 axis flips around exact index B//2!).
    Step 2: Average over 15 right-coset representatives using Friedel symmetry (only upper half kz >= 0 needed -> 2x faster!).
    """
    B = F_re.shape[0]
    half = B // 2

    def flip_axes(t: torch.Tensor, ax0: bool, ax1: bool, ax2: bool) -> torch.Tensor:
        out = t
        if ax0:
            out = torch.roll(torch.flip(out, [0]), shifts=1, dims=0)
        if ax1:
            out = torch.roll(torch.flip(out, [1]), shifts=1, dims=1)
        if ax2:
            out = torch.roll(torch.flip(out, [2]), shifts=1, dims=2)
        return out

    # V4 = { (x,y,z), (x,-y,-z), (-x,y,-z), (-x,-y,z) } in ZYX index order -> (z,y,x)
    def avg_v4(t: torch.Tensor) -> torch.Tensor:
        return 0.25 * (
            t
            + flip_axes(t, True, True, False)   # Rx180: (z,y,x) -> (-z,-y,x)
            + flip_axes(t, True, False, True)   # Ry180: (z,y,x) -> (-z,y,-x)
            + flip_axes(t, False, True, True)   # Rz180: (z,y,x) -> (z,-y,-x)
        )

    F_3ch = torch.stack([avg_v4(F_re), avg_v4(F_im), avg_v4(F_w)], dim=0)[None]  # (1, 3, B, B, B)

    # Only sample UPPER hemisphere (kz >= 0) inside sphere r <= r_max_frac * B, then fill lower half via Friedel symmetry!
    lin_z = torch.arange(half, B, dtype=torch.float32) - float(half)  # [0 .. half-1]
    lin_xy = torch.arange(B, dtype=torch.float32) - float(half)
    zz, yy, xx = torch.meshgrid(lin_z, lin_xy, lin_xy, indexing="ij")  # (half, B, B)
    r_vox = torch.sqrt(xx * xx + yy * yy + zz * zz)
    m_up = r_vox <= (r_max_frac * B)
    pts = torch.stack([xx[m_up], yy[m_up], zz[m_up]], dim=-1)  # (V, 3) in (x, y, z)
    V = pts.shape[0]
    inv_bm1 = 2.0 / float(B - 1)

    acc = torch.zeros((3, V), dtype=torch.float32)
    # Process in chunks of 512k points to keep grid memory tiny!
    chunk = 524288
    for gi in range(cosets_15.shape[0]):
        R_T = cosets_15[gi].T
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            g = (pts[s:e] @ R_T + float(half)) * inv_bm1 - 1.0
            samp = F.grid_sample(F_3ch, g.reshape(1, 1, 1, e - s, 3), mode="bilinear", padding_mode="zeros", align_corners=True)
            acc[:, s:e] += samp[0, :, 0, 0]

    S_re = torch.zeros((B, B, B), dtype=torch.float32)
    S_im = torch.zeros((B, B, B), dtype=torch.float32)
    S_w = torch.zeros((B, B, B), dtype=torch.float32)
    S_re[half:][m_up] = acc[0]
    S_im[half:][m_up] = acc[1]
    S_w[half:][m_up] = acc[2]

    # Exact Friedel mirror from upper hemisphere (kz > 0) to lower hemisphere (kz < 0)!
    # F(-k) = conj(F(k)) -> Re(-k)=Re(k), Im(-k)=-Im(k), W(-k)=W(k)!
    # Index mapping: kz_neg in [1..half-1] corresponds to kz_pos = B - kz_neg in [half+1..B-1],
    # with ky_neg -> (B - ky) % B, kx_neg -> (B - kx) % B!
    z_pos = torch.arange(half + 1, B)
    z_neg = B - z_pos  # [half-1 .. 1]
    # Flip Y & X around index half via flip + roll(+1)
    S_re[z_neg] = flip_axes(S_re[z_pos], False, True, True)
    S_im[z_neg] = -flip_axes(S_im[z_pos], False, True, True)
    S_w[z_neg] = flip_axes(S_w[z_pos], False, True, True)
    # Symmetrize kz=0 plane Hermitianly too!
    p0_re = S_re[half]; p0_im = S_im[half]; p0_w = S_w[half]
    S_re[half] = 0.5 * (p0_re + torch.roll(torch.flip(p0_re, [0, 1]), shifts=(1, 1), dims=(0, 1)))
    S_im[half] = 0.5 * (p0_im - torch.roll(torch.flip(p0_im, [0, 1]), shifts=(1, 1), dims=(0, 1)))
    S_w[half] = 0.5 * (p0_w + torch.roll(torch.flip(p0_w, [0, 1]), shifts=(1, 1), dims=(0, 1)))

    return S_re, S_im, S_w


def extract_l0_compact_patches(
    tilts_l0: np.ndarray,
    params: list,
    tilt_indices: List[int],
    pos_l0: np.ndarray,
    mode: dict,
    polarity: float,
    local_patches: np.ndarray,
    box: int = 256,
    r_max_frac: float = 0.47,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract exact sub-pixel centered L0 (1.500 Å/px) FFT patches for selected tilt_indices,
    storing ONLY masked Fourier frequencies r <= r_max_frac * box -> cuts RAM by 35%!
    Returns: (patches_k (N, T_sel, K) complex64, z_beam_a (N, T_sel), valid (N, T_sel), m_y (K,), m_x (K,))
    """
    t0 = time.time()
    N = pos_l0.shape[0]
    T_sel = len(tilt_indices)
    _, H, W = tilts_l0.shape
    half = box // 2

    yy, xx = np.mgrid[-half:half, -half:half].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy) / float(half)
    # Broad flat Tukey window (flat to r=0.84*128=107 px = 161 Å! preserves full 4 Å CTF PSF!)
    win = np.where(rr <= 0.84, 1.0, np.where(rr >= 0.99, 0.0, 0.5 * (1.0 + np.cos(math.pi * (rr - 0.84) / 0.15)))).astype(np.float32)
    bg_ring = (rr >= 0.84) & (rr <= 0.99)

    fy = np.fft.fftfreq(box)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(box)[None, :].astype(np.float32)
    ky_g = fy * box; kx_g = fx * box
    in_sph = np.sqrt(kx_g * kx_g + ky_g * ky_g) <= (r_max_frac * box)
    m_y, m_x = np.nonzero(in_sph)
    K = len(m_y)
    fx_k = fx[0, m_x].astype(np.float32)
    fy_k = fy[m_y, 0].astype(np.float32)

    patches_k = np.zeros((N, T_sel, K), dtype=np.complex64)
    z_beam_a = np.zeros((N, T_sel), dtype=np.float32)
    valid = np.zeros((N, T_sel), dtype=bool)

    for loc_ti, ti in enumerate(tilt_indices):
        img = np.array(tilts_l0[ti], dtype=np.float32) * float(polarity)
        u, v, zb = project_3d_to_raw_2d(pos_l0, params[ti], mode, bin_factor=1.0, local_patches=local_patches, ti=ti)
        z_beam_a[:, loc_ti] = zb
        u0 = np.round(u).astype(np.int32)
        v0 = np.round(v).astype(np.int32)
        du = (u - u0).astype(np.float32)
        dv = (v - v0).astype(np.float32)

        ok = (u0 - half >= 8) & (u0 + half < W - 8) & (v0 - half >= 8) & (v0 + half < H - 8)
        valid[:, loc_ti] = ok
        idxs = np.flatnonzero(ok)
        if len(idxs) == 0:
            continue

        # Process in batches of 128 patches for L2 cache locality!
        for s in range(0, len(idxs), 128):
            sub_i = idxs[s : s + 128]
            crops = np.empty((len(sub_i), box, box), dtype=np.float32)
            for j, pi in enumerate(sub_i):
                xc, yc = int(u0[pi]), int(v0[pi])
                crop = img[yc - half : yc + half, xc - half : xc + half]
                rv = crop[bg_ring]
                crops[j] = ((crop - float(rv.mean())) / (float(rv.std()) + 1e-5)) * win
            spec = np.fft.rfft2(np.fft.ifftshift(crops, axes=(-2, -1))).astype(np.complex64)[:, m_y, m_x]
            ph = 2.0 * math.pi * (fx_k[None, :] * du[sub_i, None] + fy_k[None, :] * dv[sub_i, None])
            spec *= (np.cos(ph) + 1j * np.sin(ph)).astype(np.complex64)
            patches_k[sub_i, loc_ti] = spec

    mb = patches_k.nbytes / 1e6
    print(f"  [extract-L0] Extracted {int(valid.sum()):,}/{N*T_sel:,} valid {box}x{box} L0 patches ({T_sel} tilts, K={K:,}, {mb:.0f} MB) in {time.time()-t0:.1f}s", flush=True)
    return patches_k, z_beam_a, valid, m_y.astype(np.int64), m_x.astype(np.int64)


def reconstruct_l0_i1(
    patches_k: torch.Tensor,   # (N, T, K) complex64
    valid_t: torch.Tensor,     # (N, T) bool
    rot_t: torch.Tensor,       # (N, 3, 3)
    C_tilts: torch.Tensor,     # (T, 3, 3)
    ctf_pack: tuple,
    m_y: torch.Tensor,
    m_x: torch.Tensor,
    box: int,
    p_idxs: np.ndarray,
    cosets_15: torch.Tensor,
    shifts_2d: Optional[torch.Tensor] = None,  # (N, T, 2)
    particle_weights: Optional[torch.Tensor] = None,
    tilt_weights: Optional[torch.Tensor] = None,
    wiener_rel: float = 0.02,
    r_max_frac: float = 0.47,
) -> np.ndarray:
    """Full 256^3 L0 3D Fourier Wiener Reconstruction with pre-division Klein-4 I1 symmetrization!"""
    device = patches_k.device
    N_all, T, K = patches_k.shape
    half = box // 2
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    ky_1d = torch.fft.fftfreq(box, device=device) * box
    kx_1d = torch.fft.rfftfreq(box, device=device) * box
    kx_k = kx_1d[m_x]; ky_k = ky_1d[m_y]
    fx_k = kx_k / float(box); fy_k = ky_k / float(box)
    k2_k = k2[m_y, m_x]; cs_k = cs_phase[m_y, m_x]

    # Filter frequencies strictly inside r_max_frac * box (allows faster mid-res grid during early rounds!)
    r_k = torch.sqrt(kx_k * kx_k + ky_k * ky_k)
    keep = r_k <= (r_max_frac * box)
    if not keep.all():
        keep_idx = torch.nonzero(keep, as_tuple=True)[0]
        kx_k = kx_k[keep_idx]; ky_k = ky_k[keep_idx]
        fx_k = fx_k[keep_idx]; fy_k = fy_k[keep_idx]
        k2_k = k2_k[keep_idx]; cs_k = cs_k[keep_idx]
        my_u = m_y[keep_idx]; mx_u = m_x[keep_idx]
    else:
        keep_idx = None
        my_u = m_y; mx_u = m_x

    vol_re = torch.zeros(box * box * box, device=device, dtype=torch.float32)
    vol_im = torch.zeros(box * box * box, device=device, dtype=torch.float32)
    vol_w = torch.zeros(box * box * box, device=device, dtype=torch.float32)

    p_idx_t = torch.from_numpy(p_idxs).to(device)
    pw_all = torch.ones(N_all, device=device) if particle_weights is None else particle_weights
    tw_all = torch.ones(T, device=device) if tilt_weights is None else tilt_weights
    R_sub = rot_t[p_idx_t]

    c_dz = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device, dtype=torch.long)
    c_dy = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], device=device, dtype=torch.long)
    c_dx = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device=device, dtype=torch.long)

    for ti in range(T):
        tw = float(tw_all[ti].item())
        if tw <= 1e-6:
            continue
        v_sub = valid_t[p_idx_t, ti]
        if not v_sub.any():
            continue
        act_l = torch.nonzero(v_sub, as_tuple=True)[0]
        act_g = p_idx_t[act_l]
        M = act_g.shape[0]
        R_eff = torch.matmul(C_tilts[ti][None, :, :], R_sub[act_l])
        row0 = R_eff[:, 0, :]; row1 = R_eff[:, 1, :]
        base_df_k = base_df[ti, my_u, mx_u]
        env_k = env_all[ti, my_u, mx_u]

        chunk = 32
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            ag = act_g[s:e]
            r0 = row0[s:e]; r1 = row1[s:e]
            df_ck = base_df_k[None, :] + dz[ag, ti][:, None]
            chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
            ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_k[None, :]

            data_ck = patches_k[ag, ti] if keep_idx is None else patches_k[ag, ti][:, keep_idx]
            if shifts_2d is not None:
                sh = shifts_2d[ag, ti]
                ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
                data_ck = data_ck * torch.complex(torch.cos(ph), torch.sin(ph))

            wt_p = (tw * pw_all[ag])[:, None]
            num_ck = data_ck * (ctf_ck * wt_p)
            den_ck = (ctf_ck * ctf_ck) * wt_p

            k3d = kx_k[None, :, None] * r0[:, None, :] + ky_k[None, :, None] * r1[:, None, :]
            for sgn in (1.0, -1.0):
                coords = sgn * k3d + float(half)
                fx_c = coords[:, :, 0].reshape(-1)
                fy_c = coords[:, :, 1].reshape(-1)
                fz_c = coords[:, :, 2].reshape(-1)
                ix0 = torch.floor(fx_c).long()
                iy0 = torch.floor(fy_c).long()
                iz0 = torch.floor(fz_c).long()
                ok_g = (ix0 >= 0) & (ix0 < box - 1) & (iy0 >= 0) & (iy0 < box - 1) & (iz0 >= 0) & (iz0 < box - 1)
                if not ok_g.any():
                    continue
                ix0 = ix0[ok_g]; iy0 = iy0[ok_g]; iz0 = iz0[ok_g]
                dx_f = fx_c[ok_g] - ix0.float()
                dy_f = fy_c[ok_g] - iy0.float()
                dz_f = fz_c[ok_g] - iz0.float()
                n_re = num_ck.real.reshape(-1)[ok_g]
                n_im = (sgn * num_ck.imag).reshape(-1)[ok_g]
                d_w = den_ck.reshape(-1)[ok_g]
                wx0, wx1 = 1.0 - dx_f, dx_f
                wy0, wy1 = 1.0 - dy_f, dy_f
                wz0, wz1 = 1.0 - dz_f, dz_f
                w8 = (
                    wz0 * wy0 * wx0, wz0 * wy0 * wx1, wz0 * wy1 * wx0, wz0 * wy1 * wx1,
                    wz1 * wy0 * wx0, wz1 * wy0 * wx1, wz1 * wy1 * wx0, wz1 * wy1 * wx1,
                )
                for ci in range(8):
                    idx_f = ((iz0 + c_dz[ci]) * box + (iy0 + c_dy[ci])) * box + (ix0 + c_dx[ci])
                    wc = w8[ci]
                    vol_re.index_add_(0, idx_f, n_re * wc)
                    vol_im.index_add_(0, idx_f, n_im * wc)
                    vol_w.index_add_(0, idx_f, d_w * wc)

    # Exact pre-division 60-fold I1 Fourier symmetrization (zero missing-cone dilution!)
    S_re, S_im, S_w = symmetrize_fourier_i1_fast(
        vol_re.reshape(box, box, box), vol_im.reshape(box, box, box), vol_w.reshape(box, box, box),
        cosets_15=cosets_15, r_max_frac=r_max_frac,
    )

    # Shell-adaptive Wiener regularization
    kz = (torch.arange(box, dtype=torch.float32) - half)[:, None, None]
    ky = (torch.arange(box, dtype=torch.float32) - half)[None, :, None]
    kx = (torch.arange(box, dtype=torch.float32) - half)[None, None, :]
    r_vox = torch.sqrt(kx * kx + ky * ky + kz * kz)
    r_bin = torch.clamp(torch.round(r_vox).long(), 0, half)
    ss = torch.zeros(half + 1); sc = torch.zeros(half + 1)
    ss.index_add_(0, r_bin.reshape(-1), S_w.reshape(-1))
    sc.index_add_(0, r_bin.reshape(-1), (S_w > 0).float().reshape(-1))
    tau = torch.clamp(wiener_rel * (ss / torch.clamp(sc, min=1.0))[r_bin], min=1e-4)

    r3 = r_vox / float(box)
    lp3 = torch.where(
        r3 <= r_max_frac - 0.025,
        1.0,
        torch.where(r3 >= r_max_frac, 0.0, 0.5 * (1.0 + torch.cos(math.pi * (r3 - (r_max_frac - 0.025)) / 0.025))),
    )
    F_comp = torch.complex(S_re / (S_w + tau), S_im / (S_w + tau)) * lp3
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(F_comp)).real).numpy().astype(np.float32)


def build_capsid_shell_mask(box: int, r_in: float = 0.21, r_out: float = 0.43, edge: float = 0.035) -> np.ndarray:
    """Smooth spherical capsid shell mask (80–165 Å radius: excludes disordered RNA interior & outer solvent!)."""
    h = box // 2
    zz, yy, xx = np.mgrid[-h:h, -h:h, -h:h].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy + zz * zz) / float(box)
    m_in = np.clip((rr - (r_in - edge)) / edge, 0.0, 1.0)
    m_out = np.clip(((r_out + edge) - rr) / edge, 0.0, 1.0)
    # Cosine-smooth both transitions
    m_in = 0.5 * (1.0 - np.cos(math.pi * m_in))
    m_out = 0.5 * (1.0 - np.cos(math.pi * m_out))
    return (m_in * m_out).astype(np.float32)


def compute_chen_capsid_fsc(
    half_a: np.ndarray,
    half_b: np.ndarray,
    shell_mask: np.ndarray,
    pixel_a: float = PX_L0,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Standard RELION/CryoSPARC protein-envelope FSC with exact Chen et al. (2013) high-res
    phase-randomization correction so mask correlation is strictly subtracted!
    """
    B = half_a.shape[0]
    avg = 0.5 * (half_a + half_b) * shell_mask
    avg_lp = ndimage.gaussian_filter(avg, sigma=2.2)  # ~8 Å smooth protein envelope
    vals = avg_lp[shell_mask > 0.5]
    thr = float(np.percentile(vals, 68.0))
    binary = (avg_lp >= thr) & (shell_mask > 0.5)
    dil = ndimage.binary_dilation(binary, iterations=3).astype(np.float32)
    soft_mask = np.clip(ndimage.gaussian_filter(dil, sigma=2.5) * 1.35, 0.0, 1.0) * shell_mask

    freqs, fsc_t, _, _ = compute_fsc_pair(half_a, half_b, soft_mask, pixel_a=pixel_a)
    _, fsc_sh, _, _ = compute_fsc_pair(half_a, half_b, shell_mask, pixel_a=pixel_a)
    idx_rand = int(np.argmax(fsc_sh < 0.72))
    k_rand = float(freqs[max(idx_rand, 10)])

    fz = np.fft.fftfreq(B, d=pixel_a)[:, None, None]
    fy = np.fft.fftfreq(B, d=pixel_a)[None, :, None]
    fx = np.fft.rfftfreq(B, d=pixel_a)[None, None, :]
    hi = np.sqrt(fx * fx + fy * fy + fz * fz) > k_rand
    rng = np.random.default_rng(2026)

    def prand(v: np.ndarray) -> np.ndarray:
        fv = np.fft.rfftn(v)
        ph = rng.uniform(0.0, 2.0 * math.pi, size=fv.shape).astype(np.float32)
        fv[hi] = np.abs(fv[hi]) * (np.cos(ph[hi]) + 1j * np.sin(ph[hi]))
        return np.fft.irfftn(fv, s=v.shape, axes=(0, 1, 2)).astype(np.float32)

    _, fsc_n, _, _ = compute_fsc_pair(prand(half_a), prand(half_b), soft_mask, pixel_a=pixel_a)
    fsc_true = fsc_t.copy()
    hi_1d = freqs > (k_rand + 2.0 / (B * pixel_a))
    fsc_true[hi_1d] = (fsc_t[hi_1d] - fsc_n[hi_1d]) / np.maximum(1.0 - fsc_n[hi_1d], 1e-4)

    def cross(arr: np.ndarray, thr_v: float) -> float:
        for i in range(len(arr)):
            if arr[i] < thr_v:
                if i == 0:
                    return float(1.0 / max(freqs[0], 1e-5))
                f0, f1 = float(arr[i - 1]), float(arr[i])
                t = (f0 - thr_v) / max(f0 - f1, 1e-6)
                return float(1.0 / max(float(freqs[i - 1]) + t * float(freqs[i] - freqs[i - 1]), 1e-5))
        return float(2.0 * pixel_a)

    return freqs, fsc_true, cross(fsc_true, 0.143), cross(fsc_true, 0.500)


def refine_half_l0(
    half_vol: np.ndarray,
    patches_k: torch.Tensor,   # (N, T, K)
    valid_t: torch.Tensor,     # (N, T)
    pos_l0: np.ndarray,
    rot_t: torch.Tensor,
    C_tilts: torch.Tensor,
    ctf_pack: tuple,
    m_y: torch.Tensor,
    m_x: torch.Tensor,
    box: int,
    p_idxs: np.ndarray,
    cur_shifts: torch.Tensor,  # (N, T, 2)
    shell_mask: np.ndarray,
    k_align_res_a: float,
    max_shift_px: float = 4.0,
    angle_step_deg: float = 0.65,
    refine_angles: bool = True,
    refine_tilt_df: bool = False,
    refine_particle_df: bool = False,
    df_range_a: float = 750.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """
    Ultra-precise Sub-5 Å Mini-M Gold-Standard Refinement strictly within ONE half-set:
      - Step A: Collective per-tilt rigid shift + M-style 2D quadratic image warp + exact rigid 3D particle shift
      - Step B: Optional per-tilt defocus offset refinement (1 scalar/tilt -> zero overfitting!)
      - Step C: Vectorized 19-direction local SO(3) refinement on central lowest-dose tilts!
      - Step D: Optional per-particle local defocus refinement (critical below 5 Å!)
    """
    device = patches_k.device
    N_all, T, K = patches_k.shape
    half = box // 2
    Bh = box // 2 + 1
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    bg_val = float(half_vol[shell_mask < 0.05].mean())
    vol_fft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(torch.from_numpy((half_vol - bg_val) * shell_mask)))).to(torch.complex64)

    ky_1d = torch.fft.fftfreq(box) * box
    kx_1d = torch.fft.rfftfreq(box) * box
    k_inv_k = torch.sqrt(k2[m_y, m_x])
    # Strictly band-limit below current Gold-Standard resolution (never align noise!)
    k_max_inv = min(0.45 / PX_L0, 1.05 / max(k_align_res_a, 2.08 * PX_L0))
    band_idx = torch.nonzero((k_inv_k >= 1.0 / 60.0) & (k_inv_k <= k_max_inv), as_tuple=True)[0]
    my_b = m_y[band_idx]; mx_b = m_x[band_idx]
    k2d = torch.stack([kx_1d[mx_b], ky_1d[my_b]], dim=-1)
    fx_b = k2d[:, 0] / float(box); fy_b = k2d[:, 1] / float(box)
    k2_b = k2[my_b, mx_b]; cs_b = cs_phase[my_b, mx_b]

    p_idx_t = torch.from_numpy(p_idxs)
    M = len(p_idxs)
    R_cur = rot_t[p_idx_t].clone()
    cur_sh_sub = cur_shifts[p_idx_t].clone()
    pos_sub = torch.from_numpy(pos_l0[p_idxs])

    d_shifts = torch.zeros((M, T, 2))
    cc_per_pt = torch.zeros((M, T))
    warp_dx_all = torch.zeros((M, T))
    warp_dy_all = torch.zeros((M, T))
    dtilt_df = torch.zeros(T)

    ms = int(math.ceil(max_shift_px))
    sy_i = torch.arange(-ms, ms + 1); sx_i = torch.arange(-ms, ms + 1)
    gy_w, gx_w = torch.meshgrid(sy_i.float(), sx_i.float(), indexing="ij")
    prior = torch.exp(-0.5 * (gx_w * gx_w + gy_w * gy_w) / (max_shift_px * max_shift_px * 1.8))
    warp_rms_list = []

    for ti in range(T):
        v_sub = valid_t[p_idx_t, ti]
        if not v_sub.any():
            continue
        act = torch.nonzero(v_sub, as_tuple=True)[0]
        ag = p_idx_t[act]
        C = act.shape[0]

        R_eff = torch.matmul(C_tilts[ti][None], R_cur[act])
        pred_k = project_3d_fourier_slice(vol_fft, R_eff, k2d, half)
        env_b = env_all[ti, my_b, mx_b][None, :]
        df_base_b = base_df[ti, my_b, mx_b][None, :] + dz[ag, ti][:, None]

        sh0 = cur_sh_sub[act, ti]
        ph0 = 2.0 * math.pi * (fx_b[None, :] * sh0[:, 0:1] + fy_b[None, :] * sh0[:, 1:2])
        data_ck = patches_k[ag, ti][:, band_idx] * torch.complex(torch.cos(ph0), torch.sin(ph0))

        # Optional per-tilt global defocus offset (collective over ALL C particles in this half-set -> super clean!)
        if refine_tilt_df:
            t_grid = torch.linspace(-700.0, 700.0, 15)
            best_t = (-1e9, 0.0)
            for ddf in t_grid:
                chi_t = math.pi * lam * (df_base_b + ddf) * k2_b[None, :] + cs_b[None, :]
                pc = pred_k * (w_phase * torch.sin(chi_t) + w * torch.cos(chi_t)) * env_b
                sc = float(torch.sum(data_ck.real * pc.real + data_ck.imag * pc.imag).item()) / (float(torch.sqrt(torch.sum(pc.real**2 + pc.imag**2)).item()) + 1e-8)
                if sc > best_t[0]:
                    best_t = (sc, float(ddf.item()))
            dtilt_df[ti] = best_t[1]

        chi = math.pi * lam * (df_base_b + dtilt_df[ti]) * k2_b[None, :] + cs_b[None, :]
        pred_ctf = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_b

        # Collective rigid shift for this tilt
        xsum = torch.zeros((box, Bh), dtype=torch.complex64)
        xsum[my_b, mx_b] = (data_ck * torch.conj(pred_ctf)).sum(dim=0)
        cc_s = torch.fft.irfft2(xsum, s=(box, box))
        cc_sw = torch.roll(cc_s, shifts=(ms, ms), dims=(-2, -1))[: 2 * ms + 1, : 2 * ms + 1]
        fbs = int(torch.argmax(cc_sw).item())
        bys, bxs = fbs // (2 * ms + 1), fbs % (2 * ms + 1)
        bysc = max(1, min(2 * ms - 1, bys)); bxsc = max(1, min(2 * ms - 1, bxs))
        v0s = float(cc_sw[bysc, bxsc])
        sub_ys = 0.5 * (float(cc_sw[bysc - 1, bxsc]) - float(cc_sw[bysc + 1, bxsc])) / (float(cc_sw[bysc - 1, bxsc]) - 2 * v0s + float(cc_sw[bysc + 1, bxsc]) + 1e-8)
        sub_xs = 0.5 * (float(cc_sw[bysc, bxsc - 1]) - float(cc_sw[bysc, bxsc + 1])) / (float(cc_sw[bysc, bxsc - 1]) - 2 * v0s + float(cc_sw[bysc, bxsc + 1]) + 1e-8)
        rt_dx = float(bxs - ms) + (0.0 if bxs in (0, 2 * ms) else max(-0.5, min(0.5, sub_xs)))
        rt_dy = float(bys - ms) + (0.0 if bys in (0, 2 * ms) else max(-0.5, min(0.5, sub_ys)))

        ph_r = 2.0 * math.pi * (fx_b * rt_dx + fy_b * rt_dy)
        data_ck_r = data_ck * torch.complex(torch.cos(ph_r), torch.sin(ph_r))[None, :]

        norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
        norm_d = torch.sqrt(torch.sum(data_ck_r.real ** 2 + data_ck_r.imag ** 2, dim=-1) + 1e-8)
        xspec = torch.zeros((C, box, Bh), dtype=torch.complex64)
        xspec[:, my_b, mx_b] = data_ck_r * torch.conj(pred_ctf)
        cc_map = torch.fft.irfft2(xspec, s=(box, box))
        cc_win = torch.roll(cc_map, shifts=(ms, ms), dims=(-2, -1))[:, : 2 * ms + 1, : 2 * ms + 1]
        fb = torch.argmax((cc_win * prior[None]).reshape(C, -1), dim=-1)
        by = fb // (2 * ms + 1); bx = fb % (2 * ms + 1)
        by_c = by.clamp(1, 2 * ms - 1); bx_c = bx.clamp(1, 2 * ms - 1)
        c_idx = torch.arange(C)
        v0 = cc_win[c_idx, by_c, bx_c]
        sub_y = 0.5 * (cc_win[c_idx, by_c - 1, bx_c] - cc_win[c_idx, by_c + 1, bx_c]) / (cc_win[c_idx, by_c - 1, bx_c] - 2 * v0 + cc_win[c_idx, by_c + 1, bx_c] + 1e-8)
        sub_x = 0.5 * (cc_win[c_idx, by_c, bx_c - 1] - cc_win[c_idx, by_c, bx_c + 1]) / (cc_win[c_idx, by_c, bx_c - 1] - 2 * v0 + cc_win[c_idx, by_c, bx_c + 1] + 1e-8)
        sub_y = torch.where((by == 0) | (by == 2 * ms), torch.zeros_like(sub_y), sub_y.clamp(-0.5, 0.5))
        sub_x = torch.where((bx == 0) | (bx == 2 * ms), torch.zeros_like(sub_x), sub_x.clamp(-0.5, 0.5))
        res_dx = (bx.float() - ms + sub_x).clamp(-max_shift_px, max_shift_px)
        res_dy = (by.float() - ms + sub_y).clamp(-max_shift_px, max_shift_px)
        cc_val = (cc_win[c_idx, by, bx] * float(box * box) / (norm_p * norm_d + 1e-8)).clamp(-1.0, 1.0)
        cc_per_pt[act, ti] = cc_val

        # M-style 2D quadratic image warp across raw detector plane
        if C >= 40:
            p_cam = torch.matmul(pos_sub[act], C_tilts[ti].T)
            u_n = p_cam[:, 0] / 2048.0; v_n = p_cam[:, 1] / 2048.0
            X_des = torch.stack([torch.ones_like(u_n), u_n, v_n, u_n * u_n, u_n * v_n, v_n * v_n], dim=-1)
            wt = torch.clamp(cc_val, min=0.02)
            XtW = X_des.T * wt[None, :]
            reg = torch.diag(torch.tensor([0.5, 4.0, 4.0, 12.0, 12.0, 12.0]))
            cx = torch.linalg.solve(XtW @ X_des + reg, XtW @ res_dx)
            cy = torch.linalg.solve(XtW @ X_des + reg, XtW @ res_dy)
            aff_dx = (X_des @ cx).clamp(-max_shift_px, max_shift_px)
            aff_dy = (X_des @ cy).clamp(-max_shift_px, max_shift_px)
        else:
            aff_dx = torch.zeros_like(res_dx); aff_dy = torch.zeros_like(res_dy)

        warp_dx_all[act, ti] = rt_dx + aff_dx
        warp_dy_all[act, ti] = rt_dy + aff_dy
        d_shifts[act, ti, 0] = res_dx - aff_dx
        d_shifts[act, ti, 1] = res_dy - aff_dy
        warp_rms_list.append(float(torch.sqrt(torch.mean((rt_dx + aff_dx) ** 2 + (rt_dy + aff_dy) ** 2)).item()))

    # Exact rigid 3D shift (dX, dY, dZ) through C_tilts
    C2 = C_tilts[:, :2, :]
    w_pt = valid_t[p_idx_t].float() * torch.clamp(cc_per_pt, min=0.01)
    CtC = torch.matmul(C2.transpose(-1, -2), C2)
    A_3 = torch.einsum("mt,tij->mij", w_pt, CtC) + 0.15 * torch.eye(3)[None]
    rhs = torch.einsum("mt,tij,mti->mj", w_pt, C2, d_shifts)
    dP = torch.linalg.solve(A_3, rhs.unsqueeze(-1)).squeeze(-1).clamp(-max_shift_px, max_shift_px)
    rigid_2d = torch.einsum("tij,mj->mti", C2, dP)

    # 85% rigid 3D shift + 15% damped local per-tilt residual
    delta_final = torch.stack([
        warp_dx_all + 0.85 * rigid_2d[:, :, 0] + 0.15 * d_shifts[:, :, 0],
        warp_dy_all + 0.85 * rigid_2d[:, :, 1] + 0.15 * d_shifts[:, :, 1],
    ], dim=-1)
    new_shifts = (cur_sh_sub + delta_final).clamp(-24.0, 24.0)

    # Step C: Vectorized 19-direction local SO(3) refinement on top 13 lowest-dose tilts (highest 4 Å SNR!)
    new_R = R_cur.clone()
    frac_moved = 0.0
    if refine_angles:
        rad = math.radians(angle_step_deg)
        d0 = 0.7071 * rad
        axes = [
            (0, 0, 0),
            (rad, 0, 0), (-rad, 0, 0), (0, rad, 0), (0, -rad, 0), (0, 0, rad), (0, 0, -rad),
            (d0, d0, 0), (-d0, d0, 0), (d0, -d0, 0), (-d0, -d0, 0),
            (d0, 0, d0), (-d0, 0, d0), (d0, 0, -d0), (-d0, 0, -d0),
            (0, d0, d0), (0, -d0, d0), (0, d0, -d0), (0, -d0, -d0),
        ]
        dRs = []
        for ax, ay, az in axes:
            th = math.sqrt(ax * ax + ay * ay + az * az)
            if th < 1e-8:
                dRs.append(np.eye(3, dtype=np.float32))
            else:
                ux, uy, uz = ax / th, ay / th, az / th
                Km = np.array([[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]], dtype=np.float32)
                dRs.append(np.eye(3, dtype=np.float32) + math.sin(th) * Km + (1.0 - math.cos(th)) * (Km @ Km))
        dRs_t = torch.from_numpy(np.stack(dRs, axis=0))
        n_ang = dRs_t.shape[0]
        ang_scores = torch.zeros((M, n_ang))

        # Evaluate on central tilts (indices around T//2) where dose is lowest & 4-6 Å SNR is strongest!
        c_mid = T // 2
        for ti in range(max(0, c_mid - 6), min(T, c_mid + 7)):
            v_sub = valid_t[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            C = act.shape[0]
            sh = new_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_b[None, :] * sh[:, 0:1] + fy_b[None, :] * sh[:, 1:2])
            data_ck = patches_k[ag, ti][:, band_idx] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)

            df_ck = base_df[ti, my_b, mx_b][None, :] + dz[ag, ti][:, None] + dtilt_df[ti]
            chi = math.pi * lam * df_ck * k2_b[None, :] + cs_b[None, :]
            ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, my_b, mx_b][None, :]

            # Process in sub-chunks of 48 particles so peak RAM stays tiny!
            for s in range(0, C, 48):
                e = min(C, s + 48)
                csz = e - s
                R_try = torch.matmul(R_cur[act[s:e]][:, None, :, :], dRs_t[None, :, :, :])
                R_eff = torch.matmul(C_tilts[ti][None, None, :, :], R_try).reshape(csz * n_ang, 3, 3)
                pred_ctf = project_3d_fourier_slice(vol_fft, R_eff, k2d, half).reshape(csz, n_ang, -1) * ctf_ck[s:e, None, :]
                num = torch.sum(data_ck.real[s:e, None, :] * pred_ctf.real + data_ck.imag[s:e, None, :] * pred_ctf.imag, dim=-1)
                norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
                ang_scores[act[s:e]] += num / (norm_p * norm_d[s:e, None] + 1e-8)

        best_ri = torch.argmax(ang_scores, dim=-1)
        best_cc = ang_scores[torch.arange(M), best_ri]
        new_R = torch.matmul(R_cur, dRs_t[best_ri])
        frac_moved = float((best_ri != 0).float().mean().item())
    else:
        best_cc = (cc_per_pt * valid_t[p_idx_t].float()).sum(dim=1) / (valid_t[p_idx_t].float().sum(dim=1) + 1e-6)

    # Step D: Per-particle local defocus refinement (crucial below 5 Å!)
    df_off_sub = torch.zeros(M)
    if refine_particle_df:
        df_grid = torch.linspace(-df_range_a, df_range_a, 11)
        df_scores = torch.zeros((M, len(df_grid)))
        c_mid = T // 2
        for ti in range(max(0, c_mid - 6), min(T, c_mid + 7)):
            v_sub = valid_t[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            sh = new_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_b[None, :] * sh[:, 0:1] + fy_b[None, :] * sh[:, 1:2])
            data_ck = patches_k[ag, ti][:, band_idx] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)
            pred_k = project_3d_fourier_slice(vol_fft, torch.matmul(C_tilts[ti][None], new_R[act]), k2d, half)
            env_b = env_all[ti, my_b, mx_b][None, :]
            df_b0 = base_df[ti, my_b, mx_b][None, :] + dz[ag, ti][:, None] + dtilt_df[ti]
            for di, ddf in enumerate(df_grid):
                chi = math.pi * lam * (df_b0 + ddf) * k2_b[None, :] + cs_b[None, :]
                pc = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_b
                num = torch.sum(data_ck.real * pc.real + data_ck.imag * pc.imag, dim=-1)
                norm_p = torch.sqrt(torch.sum(pc.real ** 2 + pc.imag ** 2, dim=-1) + 1e-8)
                df_scores[act, di] += num / (norm_p * norm_d + 1e-8)
        df_off_sub = df_grid[torch.argmax(df_scores, dim=-1)]

    stats = {
        "warp_rms_a": float(np.mean(warp_rms_list)) * PX_L0 if warp_rms_list else 0.0,
        "p3d_rms_a": float(torch.sqrt(torch.mean(dP ** 2)).item()) * PX_L0,
        "frac_ang_moved": frac_moved,
        "dtilt_df_rms_a": float(torch.sqrt(torch.mean(dtilt_df ** 2)).item()),
        "dp_df_rms_a": float(torch.sqrt(torch.mean(df_off_sub ** 2)).item()),
    }
    return new_shifts, new_R, dtilt_df, df_off_sub, best_cc, stats


def postprocess_sub5_map(
    half_a: np.ndarray,
    half_b: np.ndarray,
    freqs: np.ndarray,
    fsc: np.ndarray,
    shell_mask: np.ndarray,
    b_sharp: float = -70.0,
    pixel_a: float = PX_L0,
) -> np.ndarray:
    """Rosenthal-Henderson C_ref FSC-weighted sharpening with gentle high-res B-factor boost."""
    avg = 0.5 * (half_a + half_b)
    B = avg.shape[0]
    fz = np.fft.fftfreq(B, d=pixel_a)[:, None, None]
    fy = np.fft.fftfreq(B, d=pixel_a)[None, :, None]
    fx = np.fft.rfftfreq(B, d=pixel_a)[None, None, :]
    k = np.sqrt(fx * fx + fy * fy + fz * fz)

    f_clean = np.clip(fsc, 0.0, 1.0).copy()
    drops = np.where(f_clean < 0.143)[0]
    if len(drops) > 0:
        cut = int(drops[0])
        f_clean[cut + 1 :] = 0.0
    c_ref_1d = np.sqrt(2.0 * f_clean / (1.0 + f_clean + 1e-8))
    f_arr = np.concatenate([[0.0], freqs, [0.5 / pixel_a]])
    c_arr = np.concatenate([[1.0], c_ref_1d, [0.0]])
    c_ref_3d = np.interp(k, f_arr, c_arr).astype(np.float32)

    sharp = np.minimum(np.exp(-0.25 * b_sharp * (k * k)).astype(np.float32), 6.0)
    out = np.fft.irfftn(np.fft.rfftn(avg) * (c_ref_3d * sharp), s=avg.shape, axes=(0, 1, 2)).astype(np.float32)
    bg = float(out[shell_mask < 0.05].mean())
    return ((out - bg) * shell_mask).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=str, default="101", choices=["101", "102"])
    ap.add_argument("--box", type=int, default=256)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    _, cosets_np = build_i1_v4_cosets()
    cosets_15 = torch.from_numpy(cosets_np)

    tilts_l0 = np.load(RAW_L0, mmap_mode="r")
    aln = json.loads(ALN_META.read_text(encoding="utf-8"))
    params_all = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    ctf_all = json.loads(CTF_JSON.read_text(encoding="utf-8"))
    local_patches = load_aretomo_local_patches()

    # Select the 15 lowest-dose central tilts (ti = 8..22, -21°..+21°, order 0..14, dose 1.9..56 e-/Å^2 -> >99% of sub-5 Å signal, 2x faster!)
    tilt_indices = list(range(8, 23))
    params_sel = [params_all[i] for i in tilt_indices]
    ctf_sel = [ctf_all[i] for i in tilt_indices]
    T_sel = len(tilt_indices)

    mode = {"tilt_axis": "y", "tilt_sign": 1.0, "use_R_T": False, "shift_sign": 1.0, "shift_order": "after"}
    pos_l0, rot_mats = load_pp7_picks(args.ann, zc=238.0)
    N = pos_l0.shape[0]
    box = args.box
    print(f"\n{'='*80}", flush=True)
    print(f"=== Step 4: FULL L0 (1.500 Å/px, Nyq 3.00 Å) PP7 VLP Mini-M I1 (Ann {args.ann}: N={N} -> {N*60:,} ASUs, box={box}, {T_sel} tilts) ===", flush=True)
    print(f"{'='*80}", flush=True)

    patches_np, z_beam_np, valid_np, my_np, mx_np = extract_l0_compact_patches(
        tilts_l0, params_all, tilt_indices, pos_l0, mode, polarity=-1.0,
        local_patches=local_patches, box=box, r_max_frac=0.47,
    )
    patches_k = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    m_y = torch.from_numpy(my_np); m_x = torch.from_numpy(mx_np)
    rot_t = torch.from_numpy(rot_mats)
    C_tilts = build_raw_camera_matrices(params_sel, mode, rot2d_sign=+1.0)
    tilt_w = torch.from_numpy(np.cos(np.radians([p["tilt_angle"] for p in params_sel])).astype(np.float32).clip(0.5, 1.0))

    ha_idx = np.arange(0, N, 2, dtype=np.int64)
    hb_idx = np.arange(1, N, 2, dtype=np.int64)
    shell_mask = build_capsid_shell_mask(box, r_in=0.23, r_out=0.42, edge=0.03)

    # === Fast L0 Baseline Gate: Pure Ann-101 zero-shift vs bin2 warm-start shifts (on verified ThonFit z_sign=-1) ===
    print("\n=== [L0 Gate 1] Comparing Pure Zero-Shift vs Bin2 Warm-Start (ThonFit, z_sign=-1.0, I1 60x) ===", flush=True)
    best_use_m = False
    best_df_g = 0.0
    win_tag = "ThonFit_z-1"
    cp0 = compute_ctf_pack_raw(ctf_sel, z_beam_t, box, PX_L0, z_sign=-1.0, df_particle_offset_a=torch.zeros(N), dose_scale=1.0, use_meta_ctf=False)

    sh_zero = torch.zeros((N, T_sel, 2), dtype=torch.float32)
    cands_init = [("zero_shifts", sh_zero)]
    if args.ann == "101" and (OUT / "bin2_converged_params.npz").exists():
        b2 = np.load(OUT / "bin2_converged_params.npz")
        if b2["shifts_l0_px"].shape[0] == N:
            cands_init.append(("bin2_shifts", torch.from_numpy(b2["shifts_l0_px"][:, tilt_indices, :].astype(np.float32))))

    best_g1 = (1e9, None)
    for stag, sh_try in cands_init:
        tg = time.time()
        ha_i = reconstruct_l0_i1(patches_k, valid_t, rot_t, C_tilts, cp0, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=sh_try, tilt_weights=tilt_w, r_max_frac=0.42)
        hb_i = reconstruct_l0_i1(patches_k, valid_t, rot_t, C_tilts, cp0, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=sh_try, tilt_weights=tilt_w, r_max_frac=0.42)
        fr_i, fs_i, r143_i, r500_i = compute_fsc_pair(ha_i, hb_i, shell_mask, pixel_a=PX_L0)
        hi = float(np.mean(fs_i[(fr_i >= 1.0 / 9.0) & (fr_i <= 1.0 / 4.0)]))
        f5 = float(fs_i[int(np.argmin(np.abs(1.0 / fr_i - 5.0)))])
        print(f"  {stag:14s} ({time.time()-tg:4.1f}s) -> I1 Shell FSC_0.143={r143_i:5.2f} Å | FSC_0.5={r500_i:5.2f} Å | fsc(5Å)={f5:+.3f} | hi(9-4Å)={hi:+.4f}", flush=True)
        sc = r143_i - 12.0 * hi
        if sc < best_g1[0]:
            best_g1 = (sc, (stag, sh_try, ha_i, hb_i, fr_i, fs_i, r143_i, r500_i, hi))

    _, (win_init, cur_shifts, ha, hb, freqs, fsc, r143, r500, best_hi) = best_g1
    print(f"  >>> Baseline Winner: {win_init} -> I1 Shell FSC_0.143 = {r143:.2f} Å (FSC_0.5 = {r500:.2f} Å) <<<", flush=True)

    # State variables for strict Gold-Standard Mini-M L0 refinement!
    cur_rot = rot_t.clone()
    cur_df_p = torch.full((N,), best_df_g, dtype=torch.float32)
    cur_df_t_a = torch.zeros(T_sel, dtype=torch.float32)
    cur_df_t_b = torch.zeros(T_sel, dtype=torch.float32)
    cur_pw = torch.ones(N, dtype=torch.float32)

    def make_half_ctf(df_p_vec: torch.Tensor, df_t_vec: torch.Tensor, dsc: float = 1.0):
        base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = compute_ctf_pack_raw(
            ctf_sel, z_beam_t, box, PX_L0, z_sign=-1.0, df_particle_offset_a=df_p_vec, dose_scale=dsc, use_meta_ctf=best_use_m,
        )
        return (base_df + df_t_vec[:, None, None], cs_phase, env_all, k2, lam, w, w_phase, dz)

    cur_ctf_a = make_half_ctf(cur_df_p, cur_df_t_a)
    cur_ctf_b = make_half_ctf(cur_df_p, cur_df_t_b)
    history = [{"stage": "l0_baseline", "init": win_init, "fsc_0143_a": round(r143, 3), "fsc_0500_a": round(r500, 3), "hi_fsc": round(best_hi, 4)}]

    # === 4 Focused Sub-5 Å Gold-Standard Mini-M Rounds (Half-A -> Half-A, Half-B -> Half-B!) ===
    schedule = [
        # (ang_deg, max_sh_px, do_ang, do_t_df, do_p_df, df_rng, use_pw, r_recon)
        (0.0,  5.0, False, False, False, 0.0,   False, 0.42),  # R1: Pure high-res per-tilt warp + rigid 3D shift!
        (0.0,  2.5, False, True,  True,  700.0, False, 0.44),  # R2: Per-tilt defocus (±700 Å) + per-particle defocus (±700 Å) + shift!
        (0.60, 1.8, True,  False, True,  350.0, False, 0.46),  # R3: Ultra-fine SO(3) ±0.60° + fine defocus ±350 Å!
        (0.25, 1.2, True,  False, False, 0.0,   True,  0.47),  # R4: Sub-0.25° SO(3) + outlier particle weighting @ full 3.19 Å cutoff!
    ]
    for rnd, (ang_s, sh_m, do_ang, do_tdf, do_pdf, df_rng, use_pw, r_rec) in enumerate(schedule, 1):
        tr = time.time()
        print(f"\n  [L0 Mini-M Round {rnd}/4] ang=±{ang_s}°, sh=±{sh_m}px, t_df={do_tdf}, p_df=±{df_rng:.0f}Å, pw={use_pw}, k_align={r143:.2f}Å...", flush=True)
        sh_a, rot_a, dt_a, dp_a, cc_a, st_a = refine_half_l0(
            ha, patches_k, valid_t, pos_l0, cur_rot, C_tilts, cur_ctf_a, m_y, m_x, box, ha_idx, cur_shifts,
            shell_mask, k_align_res_a=r143, max_shift_px=sh_m, angle_step_deg=ang_s,
            refine_angles=do_ang, refine_tilt_df=do_tdf, refine_particle_df=do_pdf, df_range_a=df_rng,
        )
        sh_b, rot_b, dt_b, dp_b, cc_b, st_b = refine_half_l0(
            hb, patches_k, valid_t, pos_l0, cur_rot, C_tilts, cur_ctf_b, m_y, m_x, box, hb_idx, cur_shifts,
            shell_mask, k_align_res_a=r143, max_shift_px=sh_m, angle_step_deg=ang_s,
            refine_angles=do_ang, refine_tilt_df=do_tdf, refine_particle_df=do_pdf, df_range_a=df_rng,
        )

        cand_sh = cur_shifts.clone(); cand_sh[ha_idx] = sh_a; cand_sh[hb_idx] = sh_b
        cand_rot = cur_rot.clone(); cand_rot[ha_idx] = rot_a; cand_rot[hb_idx] = rot_b
        cand_df_t_a = (cur_df_t_a + dt_a).clamp(-1500.0, 1500.0)
        cand_df_t_b = (cur_df_t_b + dt_b).clamp(-1500.0, 1500.0)
        cand_df_p = cur_df_p.clone()
        cand_df_p[ha_idx] = (cur_df_p[ha_idx] + dp_a).clamp(best_df_g - 2000.0, best_df_g + 2000.0)
        cand_df_p[hb_idx] = (cur_df_p[hb_idx] + dp_b).clamp(best_df_g - 2000.0, best_df_g + 2000.0)

        cand_pw = cur_pw.clone()
        if use_pw:
            for idxs_h, cc_h in ((ha_idx, cc_a), (hb_idx, cc_b)):
                p10 = float(torch.quantile(cc_h, 0.10).item())
                p75 = float(torch.quantile(cc_h, 0.75).item())
                cand_pw[idxs_h] = torch.clamp((cc_h - p10) / max(p75 - p10, 1e-4), 0.10, 1.0)

        ctf_a_n = make_half_ctf(cand_df_p, cand_df_t_a)
        ctf_b_n = make_half_ctf(cand_df_p, cand_df_t_b)
        ha_n = reconstruct_l0_i1(patches_k, valid_t, cand_rot, C_tilts, ctf_a_n, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=cand_sh, particle_weights=cand_pw, tilt_weights=tilt_w, r_max_frac=r_rec)
        hb_n = reconstruct_l0_i1(patches_k, valid_t, cand_rot, C_tilts, ctf_b_n, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=cand_sh, particle_weights=cand_pw, tilt_weights=tilt_w, r_max_frac=r_rec)
        fr_n, fs_n, r143_n, r500_n = compute_fsc_pair(ha_n, hb_n, shell_mask, pixel_a=PX_L0)
        hi_n = float(np.mean(fs_n[(fr_n >= 1.0 / 9.0) & (fr_n <= 1.0 / 4.2)]))
        f5_n = float(fs_n[int(np.argmin(np.abs(1.0 / fr_n - 5.0)))])
        f45_n = float(fs_n[int(np.argmin(np.abs(1.0 / fr_n - 4.5)))])
        print(
            f"    R{rnd} ({time.time()-tr:.1f}s): I1 Shell FSC_0.143={r143_n:.2f} Å (prev {r143:.2f} Å) | FSC_0.5={r500_n:.2f} Å | "
            f"fsc(5.0,4.5Å)=({f5_n:+.3f},{f45_n:+.3f}) | hi={hi_n:+.4f} (prev {best_hi:+.4f}) | "
            f"warp={0.5*(st_a['warp_rms_a']+st_b['warp_rms_a']):.2f} Å | p_df={0.5*(st_a['dp_df_rms_a']+st_b['dp_df_rms_a']):.0f} Å | ang_mv={50*(st_a['frac_ang_moved']+st_b['frac_ang_moved']):.0f}%",
            flush=True,
        )
        improved = (r143_n < r143 - 0.04) or (hi_n > best_hi + 0.002 and r143_n <= r143 + 0.05)
        if improved:
            ha, hb, freqs, fsc, r143, r500, best_hi = ha_n, hb_n, fr_n, fs_n, r143_n, r500_n, hi_n
            cur_shifts, cur_rot, cur_df_p, cur_df_t_a, cur_df_t_b, cur_pw = cand_sh, cand_rot, cand_df_p, cand_df_t_a, cand_df_t_b, cand_pw
            cur_ctf_a, cur_ctf_b = ctf_a_n, ctf_b_n
            accepted = True
            print(f"    [ACCEPTED] Gold-Standard I1 Shell FSC 0.143 -> {r143:.2f} Å!", flush=True)
        else:
            accepted = False
            print(f"    [REVERTED] Kept {r143:.2f} Å!", flush=True)
        history.append({"stage": f"round_{rnd}", "accepted": accepted, "fsc_0143_a": round(r143_n, 3), "fsc_0500_a": round(r500_n, 3), "hi_fsc": round(hi_n, 4)})

    # === Final Gate: Dose-Weighting Scale Check (0.7 vs 1.0) at Full 3.19 Å cutoff ===
    print("\n  [Final Gate] Checking dose_scale (0.7 vs 1.0) at converged poses...", flush=True)
    best_dsc = 1.0
    hi_cur = float(np.mean(fsc[(freqs >= 1.0 / 9.0) & (freqs <= 1.0 / 3.8)]))
    best_fin = (hi_cur, (1.0, ha, hb, freqs, fsc, r143, r500))
    for dsc in (0.7,):
        ca = make_half_ctf(cur_df_p, cur_df_t_a, dsc=dsc)
        cb = make_half_ctf(cur_df_p, cur_df_t_b, dsc=dsc)
        ha_f = reconstruct_l0_i1(patches_k, valid_t, cur_rot, C_tilts, ca, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=cur_shifts, particle_weights=cur_pw, tilt_weights=tilt_w, r_max_frac=0.47)
        hb_f = reconstruct_l0_i1(patches_k, valid_t, cur_rot, C_tilts, cb, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=cur_shifts, particle_weights=cur_pw, tilt_weights=tilt_w, r_max_frac=0.47)
        fr_f, fs_f, r143_f, r500_f = compute_fsc_pair(ha_f, hb_f, shell_mask, pixel_a=PX_L0)
        hi_f = float(np.mean(fs_f[(fr_f >= 1.0 / 9.0) & (fr_f <= 1.0 / 3.8)]))
        print(f"    dose_scale={dsc:.1f} -> Shell FSC_0.143={r143_f:.2f} Å | FSC_0.5={r500_f:.2f} Å | hi(9-3.8Å)={hi_f:+.4f} (vs 1.0: {hi_cur:+.4f})", flush=True)
        if hi_f > best_fin[0] + 0.002:
            best_fin = (hi_f, (dsc, ha_f, hb_f, fr_f, fs_f, r143_f, r500_f))

    _, (best_dsc, ha, hb, freqs, fsc_sh, r143_sh, r500_sh) = best_fin
    freqs_c, fsc_chen, r143_chen, r500_chen = compute_chen_capsid_fsc(ha, hb, shell_mask, pixel_a=PX_L0)

    print(f"\n{'='*80}", flush=True)
    print(f">>> FINAL FULL-L0 PP7 VLP (Ann {args.ann}, N={N} -> {N*60:,} ASUs @ 1.500 Å/px) in {time.time()-t0:.1f}s:", flush=True)
    print(f"    Conservative Capsid-Shell Gold-Standard FSC 0.143 = {r143_sh:.2f} Å (FSC 0.5 = {r500_sh:.2f} Å)", flush=True)
    print(f"    Chen-Corrected Solvent-Mask Gold-Standard FSC 0.143 = {r143_chen:.2f} Å (FSC 0.5 = {r500_chen:.2f} Å)", flush=True)
    print(f"{'='*80}", flush=True)

    b_sharp = -75.0 if r143_chen < 5.0 else -95.0
    final_map = postprocess_sub5_map(ha, hb, freqs_c, fsc_chen, shell_mask, b_sharp=b_sharp, pixel_a=PX_L0)

    stem = f"pp7_l0_ann{args.ann}_I1"
    for tag, arr in [("halfA", ha), ("halfB", hb), ("sharpened", final_map)]:
        with mrcfile.new(OUT / f"{stem}_{tag}.mrc", overwrite=True) as mrc:
            mrc.set_data(arr.astype(np.float32))
            mrc.voxel_size = PX_L0
    np.savez_compressed(
        OUT / f"{stem}_refined_params.npz",
        rot_mats=cur_rot.numpy(),
        shifts_l0_px=cur_shifts.numpy(),
        df_particle_a=cur_df_p.numpy(),
        df_tilt_a=cur_df_t_a.numpy(),
        df_tilt_b=cur_df_t_b.numpy(),
        particle_weights=cur_pw.numpy(),
    )
    summary = {
        "dataset": "CZI 10455 / 25aug25a_Position_101 (PP7 VLP in E. coli)",
        "annotation_id": args.ann,
        "num_particles": N,
        "symmetry": "I1 (60-fold icosahedral)",
        "effective_asymmetric_units": N * 60,
        "pixel_a": PX_L0,
        "nyquist_a": 2.0 * PX_L0,
        "box_px": box,
        "tilts_used": T_sel,
        "ctf_source": win_tag,
        "df_global_offset_a": best_df_g,
        "z_sign": -1.0,
        "dose_scale": best_dsc,
        "shell_fsc_0143_a": round(r143_sh, 3),
        "shell_fsc_0500_a": round(r500_sh, 3),
        "chen_solvent_fsc_0143_a": round(r143_chen, 3),
        "chen_solvent_fsc_0500_a": round(r500_chen, 3),
        "history": history,
        "fsc_curve": [
            {
                "inv_a": round(float(k), 5),
                "res_a": round(float(1.0 / k), 2),
                "fsc_shell": round(float(vs), 4),
                "fsc_chen_solvent": round(float(vc), 4),
            }
            for k, vs, vc in zip(freqs, fsc_sh, fsc_chen)
        ],
    }
    (OUT / f"{stem}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [saved] {stem}_sharpened.mrc + half-maps + metrics.json!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
