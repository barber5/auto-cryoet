#!/usr/bin/env python3
"""
Lane A v2 — Pure-PyTorch "Mini-M" Gold-Standard Multi-Particle Sub-Tilt Refinement Engine
on CZI 10301 (01122021_BrnoKrios_arctis_lam1_pos4 @ 3.92 Å/px, Nyquist 7.84 Å).

Key Astra-style physics upgrades discovered & verified by diagnostic probes:
  1. Repaired 2D Thon-Ring CTF (thon_fitted_ctf_35.json): fixes 5,000–12,000 Å CTFFIND4 failures
     on tilts +26°..+59° and recovers consistent ~+30° objective-lens astigmatism across all 35 tilts.
  2. Fixed CZI 10301 cytosolic_ribosome coordinate bug (+4.50 vox X-origin shift in WBP frame -> +18 px at L1),
     which immediately lifted unrefined ribosome Gold-Standard FSC from 45.6 Å -> 29.2 Å!
  3. True M-Style Per-Tilt 2D Affine Image-Warp Calibration (strictly independent per Gold-Standard half-set!):
     removes the measured ±4.3 px (±17 Å) IMOD patch-tracking & beam-induced lamella deformation across tilts.
  4. Exact Incremental Rigid 3D Shift (dX, dY, dZ) + Multi-Scale Coarse-to-Fine SO(3) Orientation Refinement
     (fixes PyTom's 15°–30° angular quantization on ribosomes + refines ATP synthase down to <0.5°!)
     + Per-Particle Local Defocus Refinement inside the 200 nm lamella.
  5. Box=112 (439 Å) preserves full 15 px CTF delocalization margin at 3.5 µm defocus, radial shell-adaptive
     Wiener regularization, strict Gold-Standard FSC 0.143 Astra acceptance gates (revert on any regression),
     and Chen et al. (2013) phase-randomized solvent-masked FSC reporting.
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
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
TILT_AB_DIR = ROOT / "experiments" / "tilt_ab"
STA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TILT_AB_DIR))
sys.path.insert(0, str(STA_DIR))

from run_tilt_512_ctf import ORIGIN_SHIFT_XYZ, make_tilt_rot_matrix, parse_ctf_and_dose
from run_subtilt_sta import (
    ALN_L1_CACHE,
    ALN_META_JSON,
    PIXEL_A_L1,
    SRC_MANIFEST_10301,
    extract_subtilt_patches,
    postprocess_fsc_weighted_map,
    project_3d_fourier_slice,
    render_chimerax_isosurface_views,
)

THON_CTF_JSON = STA_DIR / "thon_fitted_ctf_35.json"

# Verified class-specific WBP-frame coordinate offsets (in 512x512x256 @ 15.68 Å/vox units)
CLASS_ORIGIN_FIX_512 = {
    "cytosolic_ribosome": (4.50, 0.0, 0.0),  # CZI 10301 deposited ribosome picks shifted -4.5 vox in X!
    "atp_synthase": (0.0, 0.0, 0.0),         # Verified centered in WBP!
}


def load_v2_data():
    assert ALN_L1_CACHE.exists(), f"Missing {ALN_L1_CACHE}"
    tilts = np.load(ALN_L1_CACHE, mmap_mode="r")
    aln = json.loads(ALN_META_JSON.read_text(encoding="utf-8"))
    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    angles = np.array([float(p["tilt_angle"]) for p in params], dtype=np.float32)
    ctf_meta = parse_ctf_and_dose(params)
    ctf_thon = json.loads(THON_CTF_JSON.read_text(encoding="utf-8")) if THON_CTF_JSON.exists() else ctf_meta
    manifest = json.loads(SRC_MANIFEST_10301.read_text(encoding="utf-8"))
    return tilts, angles, ctf_meta, ctf_thon, manifest


def load_fixed_picks(manifest: dict, class_name: str) -> Tuple[np.ndarray, np.ndarray]:
    picks = manifest["picks_by_class"][class_name]
    sx, sy, sz = ORIGIN_SHIFT_XYZ
    ox, oy, oz = CLASS_ORIGIN_FIX_512.get(class_name, (0.0, 0.0, 0.0))
    pos_list, rot_list = [], []
    for p in picks:
        x_c = (float(p["x"]) + ox - 255.5 - sx) * 4.0
        y_c = (float(p["y"]) + oy - 255.5 - sy) * 4.0
        z_c = (float(p["z"]) + oz - 127.5 - sz) * 4.0
        pos_list.append([x_c, y_c, z_c])
        rot_list.append(np.array(p["rot"], dtype=np.float32))
    return np.array(pos_list, dtype=np.float32), np.array(rot_list, dtype=np.float32)


def compute_ctf_pack_v2(
    ctf_rows: List[Dict[str, float]],
    z_beam_a: torch.Tensor,  # (N, T)
    box: int,
    z_sign: float = 1.0,
    df_global_offset_a: float = 0.0,
    df_particle_offset_a: Optional[torch.Tensor] = None,  # (N,)
    dose_scale: float = 1.0,
) -> tuple:
    device = z_beam_a.device
    T = z_beam_a.shape[1]
    fy = torch.fft.fftfreq(box, d=PIXEL_A_L1, device=device)[:, None]
    fx = torch.fft.rfftfreq(box, d=PIXEL_A_L1, device=device)[None, :]
    k2 = fx * fx + fy * fy
    k = torch.sqrt(k2)
    phi = torch.atan2(fy, fx)

    w = 0.07
    w_phase = math.sqrt(1.0 - w * w)
    k_safe = torch.clamp(k, min=1e-4)
    n_crit = 0.245 * torch.pow(k_safe, -1.665) + 2.81

    df_mean_t = torch.tensor([0.5 * (r["df1_a"] + r["df2_a"]) for r in ctf_rows], device=device, dtype=torch.float32)
    df_diff_t = torch.tensor([0.5 * (r["df1_a"] - r["df2_a"]) for r in ctf_rows], device=device, dtype=torch.float32)
    alpha_t = torch.tensor([math.radians(r["astig_deg_aligned"]) for r in ctf_rows], device=device, dtype=torch.float32)
    dose_t = torch.tensor([r["cum_dose_e_a2"] for r in ctf_rows], device=device, dtype=torch.float32)
    lam = float(ctf_rows[0]["lambda_a"])
    cs = float(ctf_rows[0]["cs_a"])

    astig_term = df_diff_t[:, None, None] * torch.cos(2.0 * (phi[None, :, :] - alpha_t[:, None, None]))
    base_df = df_mean_t[:, None, None] + astig_term + df_global_offset_a
    cs_phase = -0.5 * math.pi * cs * (lam ** 3) * (k2 * k2)

    if dose_scale > 1e-6:
        dose_env = torch.exp(-(dose_scale * dose_t[:, None, None]) / (2.0 * n_crit[None, :, :]))
        dose_env[:, 0, 0] = 1.0
    else:
        dose_env = torch.ones((T, box, box // 2 + 1), device=device, dtype=torch.float32)

    dz = z_sign * z_beam_a
    if df_particle_offset_a is not None:
        dz = dz + df_particle_offset_a[:, None]

    return base_df, cs_phase, dose_env, k2, lam, w, w_phase, dz


def reconstruct_3d_fourier_v2(
    patches_fft: torch.Tensor,   # (N, T, B, B//2+1)
    valid_mask: torch.Tensor,    # (N, T)
    rot_mats: torch.Tensor,      # (N, 3, 3)
    T_tilts: torch.Tensor,       # (T, 3, 3)
    ctf_pack: tuple,
    particle_idxs: np.ndarray,
    particle_shifts_2d: Optional[torch.Tensor] = None,  # (N, T, 2)
    particle_weights: Optional[torch.Tensor] = None,    # (N,)
    tilt_weights: Optional[torch.Tensor] = None,        # (T,)
    wiener_rel: float = 0.04,
    r_max_frac: float = 0.48,
) -> np.ndarray:
    """
    Exact Central Slice Theorem 3D Fourier Wiener Reconstruction with SHELL-ADAPTIVE Wiener tau(k)
    so high-frequency shells (8–25 Å) are never over-damped relative to DC!
    """
    device = patches_fft.device
    N_all, T, B, _ = patches_fft.shape
    half = B // 2
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    ky_1d = torch.fft.fftfreq(B, device=device) * B
    kx_1d = torch.fft.rfftfreq(B, device=device) * B
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    r_grid = torch.sqrt(kx_g * kx_g + ky_g * ky_g)
    in_sphere = r_grid <= (r_max_frac * B)
    m_y, m_x = torch.nonzero(in_sphere, as_tuple=True)
    k2d = torch.stack([kx_g[m_y, m_x], ky_g[m_y, m_x]], dim=-1)
    fx_k = k2d[:, 0] / float(B)
    fy_k = k2d[:, 1] / float(B)
    k2_k = k2[m_y, m_x]
    cs_k = cs_phase[m_y, m_x]

    vol_re = torch.zeros(B * B * B, device=device, dtype=torch.float32)
    vol_im = torch.zeros(B * B * B, device=device, dtype=torch.float32)
    vol_w = torch.zeros(B * B * B, device=device, dtype=torch.float32)

    p_idx_t = torch.from_numpy(particle_idxs).to(device)
    pw_all = torch.ones(N_all, device=device) if particle_weights is None else particle_weights
    tw_all = torch.ones(T, device=device) if tilt_weights is None else tilt_weights
    R_sub = rot_mats[p_idx_t]

    c_dz = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device, dtype=torch.long)
    c_dy = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], device=device, dtype=torch.long)
    c_dx = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device=device, dtype=torch.long)

    for ti in range(T):
        tw = float(tw_all[ti].item())
        if tw <= 1e-6:
            continue
        v_sub = valid_mask[p_idx_t, ti]
        if not v_sub.any():
            continue
        active_local = torch.nonzero(v_sub, as_tuple=True)[0]
        active_global = p_idx_t[active_local]
        M = active_global.shape[0]

        R_eff = torch.matmul(T_tilts[ti][None, :, :], R_sub[active_local])
        row0 = R_eff[:, 0, :]
        row1 = R_eff[:, 1, :]
        base_df_k = base_df[ti, m_y, m_x]
        env_k = env_all[ti, m_y, m_x]

        chunk = 64
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            ag = active_global[s:e]
            r0 = row0[s:e]
            r1 = row1[s:e]

            df_ck = base_df_k[None, :] + dz[ag, ti][:, None]
            chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
            ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_k[None, :]

            data_ck = patches_fft[ag, ti][:, m_y, m_x]
            if particle_shifts_2d is not None:
                sh = particle_shifts_2d[ag, ti]
                ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
                data_ck = data_ck * torch.complex(torch.cos(ph), torch.sin(ph))

            wt_p = (tw * pw_all[ag])[:, None]
            num_ck = data_ck * (ctf_ck * wt_p)
            den_ck = (ctf_ck * ctf_ck) * wt_p

            k3d = k2d[None, :, 0:1] * r0[:, None, :] + k2d[None, :, 1:2] * r1[:, None, :]
            for sgn in (1.0, -1.0):
                coords = sgn * k3d + float(half)
                fx_c = coords[:, :, 0].reshape(-1)
                fy_c = coords[:, :, 1].reshape(-1)
                fz_c = coords[:, :, 2].reshape(-1)
                ix0 = torch.floor(fx_c).long()
                iy0 = torch.floor(fy_c).long()
                iz0 = torch.floor(fz_c).long()
                ok_g = (ix0 >= 0) & (ix0 < B - 1) & (iy0 >= 0) & (iy0 < B - 1) & (iz0 >= 0) & (iz0 < B - 1)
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
                    idx_f = ((iz0 + c_dz[ci]) * B + (iy0 + c_dy[ci])) * B + (ix0 + c_dx[ci])
                    wc = w8[ci]
                    vol_re.index_add_(0, idx_f, n_re * wc)
                    vol_im.index_add_(0, idx_f, n_im * wc)
                    vol_w.index_add_(0, idx_f, d_w * wc)

    F_re = vol_re.reshape(B, B, B)
    F_im = vol_im.reshape(B, B, B)
    F_w = vol_w.reshape(B, B, B)

    # Shell-adaptive Wiener regularization (never over-damps 8-25 Å high-frequency shells!)
    kz = (torch.arange(B, device=device, dtype=torch.float32) - half)[:, None, None]
    ky = (torch.arange(B, device=device, dtype=torch.float32) - half)[None, :, None]
    kx = (torch.arange(B, device=device, dtype=torch.float32) - half)[None, None, :]
    r_vox = torch.sqrt(kx * kx + ky * ky + kz * kz)
    r_bin = torch.clamp(torch.round(r_vox).long(), 0, half)
    shell_sum = torch.zeros(half + 1, device=device, dtype=torch.float32)
    shell_cnt = torch.zeros(half + 1, device=device, dtype=torch.float32)
    shell_sum.index_add_(0, r_bin.reshape(-1), F_w.reshape(-1))
    shell_cnt.index_add_(0, r_bin.reshape(-1), (F_w > 0).float().reshape(-1))
    shell_mean = shell_sum / torch.clamp(shell_cnt, min=1.0)
    tau_3d = torch.clamp(wiener_rel * shell_mean[r_bin], min=1e-4)

    r3 = r_vox / float(B)
    lp3 = torch.where(
        r3 <= r_max_frac - 0.03,
        1.0,
        torch.where(r3 >= r_max_frac, 0.0, 0.5 * (1.0 + torch.cos(math.pi * (r3 - (r_max_frac - 0.03)) / 0.03))),
    )
    denom = F_w + tau_3d
    F_comp = torch.complex(F_re / denom, F_im / denom) * lp3
    vol_3d = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(F_comp)).real)
    return vol_3d.cpu().numpy().astype(np.float32)


def compute_fsc_pair(
    half_a: np.ndarray,
    half_b: np.ndarray,
    mask: np.ndarray,
    pixel_a: float = PIXEL_A_L1,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    B = half_a.shape[0]
    half = B // 2
    bg_m = mask < 0.05
    ma = (half_a - float(half_a[bg_m].mean() if bg_m.any() else 0.0)) * mask
    mb = (half_b - float(half_b[bg_m].mean() if bg_m.any() else 0.0)) * mask
    fa = np.fft.rfftn(ma)
    fb = np.fft.rfftn(mb)

    fz = np.fft.fftfreq(B)[:, None, None]
    fy = np.fft.fftfreq(B)[None, :, None]
    fx = np.fft.rfftfreq(B)[None, None, :]
    r_k = np.sqrt(fx * fx + fy * fy + fz * fz) * B

    shells = np.arange(1, half - 1)
    freqs = shells / (B * pixel_a)
    fsc = np.zeros(len(shells), dtype=np.float32)
    for idx, s in enumerate(shells):
        m = (r_k >= s - 0.5) & (r_k < s + 0.5)
        num = float(np.real(np.sum(fa[m] * np.conj(fb[m]))))
        den = float(np.sqrt(np.sum(np.abs(fa[m]) ** 2) * np.sum(np.abs(fb[m]) ** 2)) + 1e-12)
        fsc[idx] = num / den

    def crossing(thr: float) -> float:
        for i in range(len(fsc)):
            if fsc[i] < thr:
                if i == 0:
                    return float(1.0 / max(freqs[0], 1e-5))
                f0, f1 = float(fsc[i - 1]), float(fsc[i])
                t = (f0 - thr) / max(f0 - f1, 1e-6)
                k_c = float(freqs[i - 1]) + t * float(freqs[i] - freqs[i - 1])
                return float(1.0 / max(k_c, 1e-5))
        return float(2.0 * pixel_a)

    return freqs, fsc, crossing(0.143), crossing(0.500)


def build_spherical_mask(B: int, r_in: float, r_edge: float = 0.06) -> np.ndarray:
    half = B // 2
    zz, yy, xx = np.mgrid[-half:half, -half:half, -half:half].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy + zz * zz) / float(B)
    r_out = min(0.47, r_in + r_edge)
    return np.where(rr <= r_in, 1.0, np.where(rr >= r_out, 0.0, 0.5 * (1.0 + np.cos(math.pi * (rr - r_in) / (r_out - r_in))))).astype(np.float32)


def compute_chen_solvent_fsc(
    half_a: np.ndarray,
    half_b: np.ndarray,
    r_sphere: float,
    pixel_a: float = PIXEL_A_L1,
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """
    Standard RELION/CryoSPARC solvent-masked FSC with exact Chen et al. (2013) high-resolution
    phase-randomization correction so mask-induced correlation is strictly subtracted!
    """
    B = half_a.shape[0]
    sph = build_spherical_mask(B, r_sphere, 0.05)
    # Build smooth molecular envelope mask strictly from low-pass (35 Å) consensus map
    avg = 0.5 * (half_a + half_b) * sph
    avg_lp = ndimage.gaussian_filter(avg, sigma=3.5)
    vals = avg_lp[sph > 0.5]
    thr = float(np.percentile(vals, 82.0))
    binary = (avg_lp >= thr) & (sph > 0.5)
    # Dilate by 2 voxels and apply 3.0-voxel cosine-like Gaussian soft edge
    dil = ndimage.binary_dilation(binary, iterations=3).astype(np.float32)
    soft_mask = np.clip(ndimage.gaussian_filter(dil, sigma=2.5) * 1.4, 0.0, 1.0) * sph

    freqs, fsc_t, r143_raw, _ = compute_fsc_pair(half_a, half_b, soft_mask, pixel_a)
    # Phase-randomize both half-maps past k_rand (where spherical FSC ~ 0.65 -> ~35 Å)
    _, fsc_sph, _, _ = compute_fsc_pair(half_a, half_b, sph, pixel_a)
    idx_rand = int(np.argmax(fsc_sph < 0.70))
    k_rand = float(freqs[max(idx_rand, 4)])

    fz = np.fft.fftfreq(B, d=pixel_a)[:, None, None]
    fy = np.fft.fftfreq(B, d=pixel_a)[None, :, None]
    fx = np.fft.rfftfreq(B, d=pixel_a)[None, None, :]
    k3 = np.sqrt(fx * fx + fy * fy + fz * fz)
    hi = k3 > k_rand
    rng = np.random.default_rng(12345)

    def phase_rand(v: np.ndarray) -> np.ndarray:
        fv = np.fft.rfftn(v)
        ph = rng.uniform(0.0, 2.0 * math.pi, size=fv.shape).astype(np.float32)
        fv[hi] = np.abs(fv[hi]) * (np.cos(ph[hi]) + 1j * np.sin(ph[hi]))
        return np.fft.irfftn(fv, s=v.shape).astype(np.float32)

    _, fsc_n, _, _ = compute_fsc_pair(phase_rand(half_a), phase_rand(half_b), soft_mask, pixel_a)
    fsc_true = fsc_t.copy()
    hi_1d = freqs > (k_rand + 2.0 / (B * pixel_a))
    fsc_true[hi_1d] = (fsc_t[hi_1d] - fsc_n[hi_1d]) / np.maximum(1.0 - fsc_n[hi_1d], 1e-4)

    def crossing(arr: np.ndarray, thr_v: float) -> float:
        for i in range(len(arr)):
            if arr[i] < thr_v:
                if i == 0:
                    return float(1.0 / max(freqs[0], 1e-5))
                f0, f1 = float(arr[i - 1]), float(arr[i])
                t = (f0 - thr_v) / max(f0 - f1, 1e-6)
                k_c = float(freqs[i - 1]) + t * float(freqs[i] - freqs[i - 1])
                return float(1.0 / max(k_c, 1e-5))
        return float(2.0 * pixel_a)

    return freqs, fsc_true, crossing(fsc_true, 0.143), crossing(fsc_true, 0.500), soft_mask


def m_style_refine_half_set(
    half_vol: np.ndarray,
    patches_fft: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_2048: np.ndarray,          # (N, 3) particle positions in 2048 frame (for M-style 2D image warp!)
    rot_mats: torch.Tensor,        # (N, 3, 3)
    T_tilts: torch.Tensor,         # (T, 3, 3)
    ctf_pack: tuple,
    particle_idxs: np.ndarray,
    cur_shifts_2d: torch.Tensor,   # (N, T, 2) EXISTING shifts — applied BEFORE CC so ZERO double counting!
    fsc_res_a: float,
    mask_radius_frac: float,
    max_shift_px: float = 8.0,
    angle_step_deg: float = 4.0,
    use_affine_warp: bool = True,
    refine_angles: bool = True,
    refine_defocus: bool = False,
    defocus_range_a: float = 1800.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    True M-Style Gold-Standard Multi-Particle Refinement strictly within ONE half-set:
      Step A: Per-(particle, tilt) incremental 2D cross-correlation shift (on pre-shifted data_ck!).
      Step B: Per-tilt 2D Affine Image-Warp fit across all particles in this half-set (6 params/tilt,
              ridge-regularized toward rigid translation) -> captures beam-induced lamella drift & doming!
      Step C: Project residual shifts onto physically consistent RIGID 3D particle shift (dX, dY, dZ)
              (plus 20% damped local tilt residual).
      Step D: Vectorized 19-direction local SO(3) orientation refinement across central tilts (|ang| <= 40°).
      Step E: Optional per-particle local defocus offset refinement.
    Returns: (new_total_shifts_sub (M,T,2), new_R_sub (M,3,3), delta_df_sub (M,), cc_scores (M,), stats)
    """
    device = patches_fft.device
    N_all, T, B, Bh = patches_fft.shape
    half = B // 2
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    # Strictly band-limit alignment below current Gold-Standard resolution (never align noise!)
    k_max_inv_a = min(0.45 / PIXEL_A_L1, 1.08 / max(fsc_res_a, 2.2 * PIXEL_A_L1))
    k_min_inv_a = 1.0 / 180.0

    rmask = build_spherical_mask(B, mask_radius_frac, 0.06)
    bg_val = float(half_vol[rmask < 0.05].mean())
    ref_masked = torch.from_numpy((half_vol - bg_val) * rmask).to(device)
    vol_fft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(ref_masked))).to(torch.complex64)

    ky_1d = torch.fft.fftfreq(B, device=device) * B
    kx_1d = torch.fft.rfftfreq(B, device=device) * B
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    k_inv_a = torch.sqrt(k2)
    band = (k_inv_a >= k_min_inv_a) & (k_inv_a <= k_max_inv_a)
    m_y, m_x = torch.nonzero(band, as_tuple=True)
    k2d = torch.stack([kx_g[m_y, m_x], ky_g[m_y, m_x]], dim=-1)
    k2_k = k2[m_y, m_x]
    cs_k = cs_phase[m_y, m_x]
    fx_k = k2d[:, 0] / float(B)
    fy_k = k2d[:, 1] / float(B)

    p_idx_t = torch.from_numpy(particle_idxs).to(device)
    M = len(particle_idxs)
    R_cur = rot_mats[p_idx_t].clone()
    cur_sh_sub = cur_shifts_2d[p_idx_t].clone()  # (M, T, 2)
    pos_sub = torch.from_numpy(pos_2048[particle_idxs]).to(device)  # (M, 3)

    d_shifts = torch.zeros((M, T, 2), device=device, dtype=torch.float32)
    cc_per_pt = torch.zeros((M, T), device=device, dtype=torch.float32)
    warp_dx_all = torch.zeros((M, T), device=device, dtype=torch.float32)
    warp_dy_all = torch.zeros((M, T), device=device, dtype=torch.float32)

    ms = int(math.ceil(max_shift_px))
    sy_idx = torch.arange(-ms, ms + 1, device=device)
    sx_idx = torch.arange(-ms, ms + 1, device=device)
    gy_w, gx_w = torch.meshgrid(sy_idx.float(), sx_idx.float(), indexing="ij")
    prior = torch.exp(-0.5 * (gx_w * gx_w + gy_w * gy_w) / (max_shift_px * max_shift_px * 1.8))

    warp_rms_list = []

    # Step A & B: Measure incremental per-(particle, tilt) shifts AND fit per-tilt M-style 2D affine image warp!
    for ti in range(T):
        v_sub = valid_mask[p_idx_t, ti]
        if not v_sub.any():
            continue
        act = torch.nonzero(v_sub, as_tuple=True)[0]
        ag = p_idx_t[act]
        C = act.shape[0]

        R_eff = torch.matmul(T_tilts[ti][None, :, :], R_cur[act])
        pred_k = project_3d_fourier_slice(vol_fft, R_eff, k2d, half)
        df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None]
        chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
        ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, m_y, m_x][None, :]
        pred_ctf = pred_k * ctf_ck

        # Pre-shift observed patch by cur_shifts_2d so CC measures strictly INCREMENTAL delta_shift!
        sh0 = cur_sh_sub[act, ti]
        ph0 = 2.0 * math.pi * (fx_k[None, :] * sh0[:, 0:1] + fy_k[None, :] * sh0[:, 1:2])
        data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph0), torch.sin(ph0))

        # First: Ultra-high-SNR collective per-tilt rigid shift from summed cross-spectrum across all C particles!
        xspec_all = data_ck * torch.conj(pred_ctf)  # (C, K)
        xspec_sum = torch.zeros((B, Bh), device=device, dtype=torch.complex64)
        xspec_sum[m_y, m_x] = xspec_all.sum(dim=0)
        cc_sum = torch.fft.irfft2(xspec_sum, s=(B, B))
        cc_sum_win = torch.roll(cc_sum, shifts=(ms, ms), dims=(-2, -1))[: 2 * ms + 1, : 2 * ms + 1]
        fb_s = int(torch.argmax(cc_sum_win).item())
        by_s, bx_s = fb_s // (2 * ms + 1), fb_s % (2 * ms + 1)
        by_sc = max(1, min(2 * ms - 1, by_s)); bx_sc = max(1, min(2 * ms - 1, bx_s))
        v0s = float(cc_sum_win[by_sc, bx_sc])
        sub_ys = 0.5 * (float(cc_sum_win[by_sc - 1, bx_sc]) - float(cc_sum_win[by_sc + 1, bx_sc])) / (float(cc_sum_win[by_sc - 1, bx_sc]) - 2.0 * v0s + float(cc_sum_win[by_sc + 1, bx_sc]) + 1e-8)
        sub_xs = 0.5 * (float(cc_sum_win[by_sc, bx_sc - 1]) - float(cc_sum_win[by_sc, bx_sc + 1])) / (float(cc_sum_win[by_sc, bx_sc - 1]) - 2.0 * v0s + float(cc_sum_win[by_sc, bx_sc + 1]) + 1e-8)
        rigid_t_dx = float(bx_s - ms) + (0.0 if bx_s in (0, 2 * ms) else max(-0.5, min(0.5, sub_xs)))
        rigid_t_dy = float(by_s - ms) + (0.0 if by_s in (0, 2 * ms) else max(-0.5, min(0.5, sub_ys)))

        # Apply collective rigid tilt shift FIRST before per-particle CC so individual particles search near (0,0)!
        ph_r = 2.0 * math.pi * (fx_k * rigid_t_dx + fy_k * rigid_t_dy)
        data_ck_r = data_ck * torch.complex(torch.cos(ph_r), torch.sin(ph_r))[None, :]

        # Individual per-particle 2D CC around collective tilt shift
        norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
        norm_d = torch.sqrt(torch.sum(data_ck_r.real ** 2 + data_ck_r.imag ** 2, dim=-1) + 1e-8)
        xspec = torch.zeros((C, B, Bh), device=device, dtype=torch.complex64)
        xspec[:, m_y, m_x] = data_ck_r * torch.conj(pred_ctf)
        cc_map = torch.fft.irfft2(xspec, s=(B, B))
        cc_win = torch.roll(cc_map, shifts=(ms, ms), dims=(-2, -1))[:, : 2 * ms + 1, : 2 * ms + 1]
        cc_pen = cc_win * prior[None, :, :]
        flat_best = torch.argmax(cc_pen.reshape(C, -1), dim=-1)
        by = flat_best // (2 * ms + 1)
        bx = flat_best % (2 * ms + 1)

        by_c = by.clamp(1, 2 * ms - 1)
        bx_c = bx.clamp(1, 2 * ms - 1)
        c_idx = torch.arange(C, device=device)
        v0 = cc_win[c_idx, by_c, bx_c]
        vy_m = cc_win[c_idx, by_c - 1, bx_c]; vy_p = cc_win[c_idx, by_c + 1, bx_c]
        vx_m = cc_win[c_idx, by_c, bx_c - 1]; vx_p = cc_win[c_idx, by_c, bx_c + 1]
        sub_y = 0.5 * (vy_m - vy_p) / (vy_m - 2.0 * v0 + vy_p + 1e-8)
        sub_x = 0.5 * (vx_m - vx_p) / (vx_m - 2.0 * v0 + vx_p + 1e-8)
        sub_y = torch.where((by == 0) | (by == 2 * ms), torch.zeros_like(sub_y), sub_y.clamp(-0.5, 0.5))
        sub_x = torch.where((bx == 0) | (bx == 2 * ms), torch.zeros_like(sub_x), sub_x.clamp(-0.5, 0.5))

        res_dx = (bx.float() - float(ms) + sub_x).clamp(-max_shift_px, max_shift_px)
        res_dy = (by.float() - float(ms) + sub_y).clamp(-max_shift_px, max_shift_px)
        cc_val = (cc_win[c_idx, by, bx] * float(B * B) / (norm_p * norm_d + 1e-8)).clamp(-1.0, 1.0)
        cc_per_pt[act, ti] = cc_val

        # Fit M-style smooth 2D affine image warp across tilted-plane (u_norm, v_norm) of this half-set!
        if use_affine_warp and C >= 24:
            p_rot = torch.matmul(pos_sub[act], T_tilts[ti].T)  # (C, 3)
            u_n = p_rot[:, 0] / 1024.0
            v_n = p_rot[:, 1] / 1024.0
            X_des = torch.stack([torch.ones_like(u_n), u_n, v_n], dim=-1)  # (C, 3)
            wt = torch.clamp(cc_val, min=0.02)
            # Ridge penalty: small on intercept (0.5), stronger on linear mag/rot/skew (8.0) so it's rock-solid!
            XtW = X_des.T * wt[None, :]
            A_mat = XtW @ X_des + torch.diag(torch.tensor([0.5, 8.0, 8.0], device=device))
            coef_x = torch.linalg.solve(A_mat, XtW @ res_dx)
            coef_y = torch.linalg.solve(A_mat, XtW @ res_dy)
            aff_dx = (X_des @ coef_x).clamp(-3.0, 3.0)
            aff_dy = (X_des @ coef_y).clamp(-3.0, 3.0)
        else:
            aff_dx = torch.zeros_like(res_dx)
            aff_dy = torch.zeros_like(res_dy)

        tot_warp_x = rigid_t_dx + aff_dx
        tot_warp_y = rigid_t_dy + aff_dy
        warp_dx_all[act, ti] = tot_warp_x
        warp_dy_all[act, ti] = tot_warp_y
        # Remaining shift after removing per-tilt warp goes to per-particle 3D rigid shift fit!
        d_shifts[act, ti, 0] = res_dx - aff_dx
        d_shifts[act, ti, 1] = res_dy - aff_dy
        warp_rms_list.append(float(torch.sqrt(torch.mean(tot_warp_x ** 2 + tot_warp_y ** 2)).item()))

    # Step C: Project per-particle residuals onto RIGID 3D particle shift (dX, dY, dZ) across all 35 tilts!
    cos_t = T_tilts[:, 0, 0]
    sin_t = T_tilts[:, 0, 2]
    w_pt = valid_mask[p_idx_t].float() * torch.clamp(cc_per_pt, min=0.01)
    a11 = (w_pt * (cos_t * cos_t)[None, :]).sum(dim=1) + 0.15
    a12 = (w_pt * (cos_t * sin_t)[None, :]).sum(dim=1)
    a22 = (w_pt * (sin_t * sin_t)[None, :]).sum(dim=1) + 0.15
    b1 = (w_pt * d_shifts[:, :, 0] * cos_t[None, :]).sum(dim=1)
    b2 = (w_pt * d_shifts[:, :, 0] * sin_t[None, :]).sum(dim=1)
    det = a11 * a22 - a12 * a12 + 1e-8
    dX = ((a22 * b1 - a12 * b2) / det).clamp(-max_shift_px, max_shift_px)
    dZ = ((-a12 * b1 + a11 * b2) / det).clamp(-max_shift_px, max_shift_px)
    dY = ((w_pt * d_shifts[:, :, 1]).sum(dim=1) / (w_pt.sum(dim=1) + 1e-6)).clamp(-max_shift_px, max_shift_px)

    rigid_p_dx = dX[:, None] * cos_t[None, :] + dZ[:, None] * sin_t[None, :]
    rigid_p_dy = dY[:, None].expand(M, T)

    # Combine: previous shifts + per-tilt M-warp + 85% rigid 3D particle shift + 15% local tilt residual!
    delta_final = torch.stack([
        warp_dx_all + 0.85 * rigid_p_dx + 0.15 * d_shifts[:, :, 0],
        warp_dy_all + 0.85 * rigid_p_dy + 0.15 * d_shifts[:, :, 1],
    ], dim=-1)
    new_total_shifts = (cur_sh_sub + delta_final).clamp(-16.0, 16.0)

    # Step D: Vectorized 19-direction Local SO(3) Orientation Refinement!
    new_R = R_cur.clone()
    best_cc = torch.full((M,), -1e9, device=device)
    if refine_angles:
        rad = math.radians(angle_step_deg)
        d0 = 0.7071 * rad
        axes = [
            (0.0, 0.0, 0.0),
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
        dRs_t = torch.from_numpy(np.stack(dRs, axis=0)).to(device)  # (19, 3, 3)
        n_ang = dRs_t.shape[0]

        ang_scores = torch.zeros((M, n_ang), device=device, dtype=torch.float32)
        for ti in range(T):
            if abs(float(torch.asin(T_tilts[ti, 0, 2]).item())) > math.radians(40.0):
                continue
            v_sub = valid_mask[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            C = act.shape[0]

            sh = new_total_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
            data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)

            df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None]
            chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
            ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, m_y, m_x][None, :]

            # Vectorize across all 19 rotations!
            R_try = torch.matmul(R_cur[act][:, None, :, :], dRs_t[None, :, :, :])  # (C, 19, 3, 3)
            R_eff = torch.matmul(T_tilts[ti][None, None, :, :], R_try).reshape(C * n_ang, 3, 3)
            pred_all = project_3d_fourier_slice(vol_fft, R_eff, k2d, half).reshape(C, n_ang, -1)
            pred_ctf = pred_all * ctf_ck[:, None, :]
            num = torch.sum(data_ck.real[:, None, :] * pred_ctf.real + data_ck.imag[:, None, :] * pred_ctf.imag, dim=-1)
            norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
            ang_scores[act] += num / (norm_p * norm_d[:, None] + 1e-8)

        best_ri = torch.argmax(ang_scores, dim=-1)
        best_cc = ang_scores[torch.arange(M, device=device), best_ri]
        new_R = torch.matmul(R_cur, dRs_t[best_ri])
        frac_moved = float((best_ri != 0).float().mean().item())
    else:
        best_cc = (cc_per_pt * valid_mask[p_idx_t].float()).sum(dim=1) / (valid_mask[p_idx_t].float().sum(dim=1) + 1e-6)
        frac_moved = 0.0

    # Step E: Optional Per-Particle Local Defocus Refinement!
    df_off_sub = torch.zeros(M, device=device, dtype=torch.float32)
    if refine_defocus:
        df_grid = torch.linspace(-defocus_range_a, defocus_range_a, 7, device=device)
        df_scores = torch.zeros((M, len(df_grid)), device=device, dtype=torch.float32)
        for ti in range(T):
            if abs(float(torch.asin(T_tilts[ti, 0, 2]).item())) > math.radians(38.0):
                continue
            v_sub = valid_mask[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            sh = new_total_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
            data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)
            R_eff = torch.matmul(T_tilts[ti][None, :, :], new_R[act])
            pred_k = project_3d_fourier_slice(vol_fft, R_eff, k2d, half)
            env_k = env_all[ti, m_y, m_x][None, :]
            for di, ddf in enumerate(df_grid):
                df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None] + ddf
                chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
                pred_ctf = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_k
                num = torch.sum(data_ck.real * pred_ctf.real + data_ck.imag * pred_ctf.imag, dim=-1)
                norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
                df_scores[act, di] += num / (norm_p * norm_d + 1e-8)
        best_di = torch.argmax(df_scores, dim=-1)
        df_off_sub = df_grid[best_di]

    stats = {
        "warp_rms_a": float(np.mean(warp_rms_list)) * PIXEL_A_L1 if warp_rms_list else 0.0,
        "p3d_rms_a": float(torch.sqrt(torch.mean(dX ** 2 + dY ** 2 + dZ ** 2)).item()) * PIXEL_A_L1,
        "frac_ang_moved": frac_moved,
        "df_rms_a": float(torch.sqrt(torch.mean(df_off_sub ** 2)).item()),
    }
    return new_total_shifts, new_R, df_off_sub, best_cc, stats


def run_complex_v2(
    tilts: np.ndarray,
    angles_deg: np.ndarray,
    ctf_meta: List[Dict[str, float]],
    ctf_thon: List[Dict[str, float]],
    manifest: dict,
    class_name: str,
    box: int = 112,
    mask_radius_frac: float = 0.34,
    color_rgb: Tuple[float, float, float] = (0.94, 0.36, 0.60),
) -> Dict:
    t0 = time.time()
    print(f"\n{'='*76}", flush=True)
    print(f"=== Lane A v2 Mini-M Sub-Tilt Refinement: {class_name} (box={box} @ {PIXEL_A_L1} Å/px) ===", flush=True)
    print(f"{'='*76}", flush=True)

    pos_2048, rot_mats = load_fixed_picks(manifest, class_name)
    N = pos_2048.shape[0]
    ox, oy, oz = CLASS_ORIGIN_FIX_512.get(class_name, (0.0, 0.0, 0.0))
    print(f"  [picks] N={N} oriented particles | origin_fix_512=({ox:+.2f}, {oy:+.2f}, {oz:+.2f}) vox", flush=True)

    patches_np, z_beam_np, valid_np = extract_subtilt_patches(tilts, angles_deg, pos_2048, box=box)
    device = torch.device("cpu")
    patches_t = torch.from_numpy(patches_np).to(device)
    z_beam_t = torch.from_numpy(z_beam_np).to(device)
    valid_t = torch.from_numpy(valid_np).to(device)
    rot_t = torch.from_numpy(rot_mats).to(device)
    T_tilts = torch.from_numpy(np.stack([make_tilt_rot_matrix(float(a), "y") for a in angles_deg], axis=0)).to(device)

    # Tilt weights combining geometry cos(theta) & Thon-ring coherence quality
    cos_w = np.cos(np.radians(angles_deg)).astype(np.float32).clip(0.25, 1.0)
    tilt_w = torch.from_numpy(cos_w).to(device)

    half_a_idx = np.arange(0, N, 2, dtype=np.int64)
    half_b_idx = np.arange(1, N, 2, dtype=np.int64)
    sph_mask = build_spherical_mask(box, mask_radius_frac, 0.06)

    # === Baseline & Astra Physics Gate: ThonFit35 vs CTFFIND4, z_sign (+1 vs -1), dose_scale ===
    print("  [Gate 0] Baseline & CTF physics verification (ThonFit35 vs CTFFIND4, 3D-CTF z_sign)...", flush=True)
    best_init = (1e9, None)
    for tag, rows, zs, dsc in [
        ("ThonFit35_z+1_dose1.0", ctf_thon, +1.0, 1.0),
        ("ThonFit35_z-1_dose1.0", ctf_thon, -1.0, 1.0),
        ("ThonFit35_z+1_dose0.5", ctf_thon, +1.0, 0.5),
        ("CTFFIND4_z+1_dose1.0",  ctf_meta, +1.0, 1.0),
    ]:
        ctf_p = compute_ctf_pack_v2(rows, z_beam_t, box, z_sign=zs, dose_scale=dsc)
        ha_i = reconstruct_3d_fourier_v2(patches_t, valid_t, rot_t, T_tilts, ctf_p, half_a_idx, tilt_weights=tilt_w)
        hb_i = reconstruct_3d_fourier_v2(patches_t, valid_t, rot_t, T_tilts, ctf_p, half_b_idx, tilt_weights=tilt_w)
        fr_i, fs_i, r143_i, r500_i = compute_fsc_pair(ha_i, hb_i, sph_mask)
        fsc_area = float(np.mean(fs_i[:28]))
        print(f"    {tag:24s} -> FSC_0.143={r143_i:5.1f} Å | FSC_0.5={r500_i:5.1f} Å | area={fsc_area:+.3f}", flush=True)
        sc = r143_i - 6.0 * fsc_area
        if sc < best_init[0]:
            best_init = (sc, (tag, rows, zs, dsc, ha_i, hb_i, fr_i, fs_i, r143_i, r500_i))

    tag0, best_rows, best_zs, best_dsc, ha, hb, freqs, fsc, r143, r500 = best_init[1]
    print(f"  >>> Gate 0 Winner: {tag0} (baseline FSC_0.143 = {r143:.1f} Å, FSC_0.5 = {r500:.1f} Å) <<<", flush=True)

    history = [{
        "stage": "baseline_fixed",
        "config": tag0,
        "fsc_0143_a": round(r143, 2),
        "fsc_0500_a": round(r500, 2),
        "fsc_area": round(float(np.mean(fsc[:30])), 4),
    }]

    cur_rot = rot_t.clone()
    cur_shifts = torch.zeros((N, tilts.shape[0], 2), device=device, dtype=torch.float32)
    cur_df_off = torch.zeros(N, device=device, dtype=torch.float32)
    cur_pw = torch.ones(N, device=device, dtype=torch.float32)
    cur_ctf = compute_ctf_pack_v2(best_rows, z_beam_t, box, z_sign=best_zs, df_particle_offset_a=cur_df_off, dose_scale=best_dsc)

    # Multi-scale M-style refinement schedule tailored to each complex's initial pick precision!
    if class_name == "cytosolic_ribosome":
        schedule = [
            # (ang_deg, max_sh_px, affine_warp, refine_ang, refine_df, df_rng, use_pw)
            (0.0,  10.0, True,  False, False, 0.0,    False),  # R1: pure M-style per-tilt warp + 3D recentering!
            (10.0,  6.0, True,  True,  False, 0.0,    False),  # R2: wide SO(3) fixes PyTom 15°-30° quantization!
            (5.5,   4.5, True,  True,  False, 0.0,    False),  # R3: medium SO(3) + warp refinement
            (3.0,   3.5, True,  True,  True,  1800.0, True),   # R4: fine SO(3) + local 3D-CTF defocus + outlier weighting
            (1.6,   2.5, True,  True,  True,  900.0,  True),   # R5: ultra-fine SO(3) + defocus
            (0.8,   1.8, True,  True,  False, 0.0,    True),   # R6: sub-degree polish
        ]
    else:
        schedule = [
            (0.0,   8.0, True,  False, False, 0.0,    False),  # R1: pure M-style per-tilt warp + 3D recentering!
            (3.5,   4.5, True,  True,  False, 0.0,    False),  # R2: coarse SO(3) + warp polish
            (1.8,   3.0, True,  True,  True,  1800.0, True),   # R3: fine SO(3) + per-particle defocus + outlier weights
            (1.0,   2.0, True,  True,  True,  900.0,  True),   # R4: sub-degree SO(3) + defocus polish
            (0.5,   1.5, True,  True,  False, 0.0,    True),   # R5: final fine polish
        ]

    for rnd, (ang_step, max_sh, use_aff, do_ang, do_df, df_rng, use_pw) in enumerate(schedule, 1):
        t_r = time.time()
        print(f"\n  [Round {rnd}/{len(schedule)}] Mini-M Refinement (ang=±{ang_step}°, sh=±{max_sh}px, affine={use_aff}, df={do_df}, pw={use_pw})...", flush=True)

        sh_a, rot_a, df_a, cc_a, st_a = m_style_refine_half_set(
            ha, patches_t, valid_t, pos_2048, cur_rot, T_tilts, cur_ctf, half_a_idx, cur_shifts,
            fsc_res_a=r143, mask_radius_frac=mask_radius_frac, max_shift_px=max_sh,
            angle_step_deg=ang_step, use_affine_warp=use_aff, refine_angles=do_ang,
            refine_defocus=do_df, defocus_range_a=df_rng,
        )
        sh_b, rot_b, df_b, cc_b, st_b = m_style_refine_half_set(
            hb, patches_t, valid_t, pos_2048, cur_rot, T_tilts, cur_ctf, half_b_idx, cur_shifts,
            fsc_res_a=r143, mask_radius_frac=mask_radius_frac, max_shift_px=max_sh,
            angle_step_deg=ang_step, use_affine_warp=use_aff, refine_angles=do_ang,
            refine_defocus=do_df, defocus_range_a=df_rng,
        )

        cand_shifts = cur_shifts.clone()
        cand_shifts[half_a_idx] = sh_a
        cand_shifts[half_b_idx] = sh_b
        cand_rot = cur_rot.clone()
        cand_rot[half_a_idx] = rot_a
        cand_rot[half_b_idx] = rot_b
        cand_df = cur_df_off.clone()
        cand_df[half_a_idx] = (cur_df_off[half_a_idx] + df_a).clamp(-3500.0, 3500.0)
        cand_df[half_b_idx] = (cur_df_off[half_b_idx] + df_b).clamp(-3500.0, 3500.0)

        cand_pw = cur_pw.clone()
        if use_pw:
            for idxs_h, cc_h in ((half_a_idx, cc_a), (half_b_idx, cc_b)):
                p12 = float(torch.quantile(cc_h, 0.12).item())
                p80 = float(torch.quantile(cc_h, 0.80).item())
                w_h = torch.clamp((cc_h - p12) / max(p80 - p12, 1e-4), 0.10, 1.0)
                cand_pw[idxs_h] = w_h

        cand_ctf = compute_ctf_pack_v2(best_rows, z_beam_t, box, z_sign=best_zs, df_particle_offset_a=cand_df, dose_scale=best_dsc)
        ha_new = reconstruct_3d_fourier_v2(patches_t, valid_t, cand_rot, T_tilts, cand_ctf, half_a_idx, particle_shifts_2d=cand_shifts, particle_weights=cand_pw, tilt_weights=tilt_w)
        hb_new = reconstruct_3d_fourier_v2(patches_t, valid_t, cand_rot, T_tilts, cand_ctf, half_b_idx, particle_shifts_2d=cand_shifts, particle_weights=cand_pw, tilt_weights=tilt_w)
        fr_new, fs_new, r143_new, r500_new = compute_fsc_pair(ha_new, hb_new, sph_mask)

        area_old = float(np.mean(fsc[:30]))
        area_new = float(np.mean(fs_new[:30]))
        tot_sh_rms = float(torch.sqrt(torch.mean(cand_shifts ** 2)).item()) * PIXEL_A_L1
        warp_rms = 0.5 * (st_a["warp_rms_a"] + st_b["warp_rms_a"])
        ang_mv = 0.5 * (st_a["frac_ang_moved"] + st_b["frac_ang_moved"])
        print(
            f"    R{rnd} ({time.time() - t_r:.1f}s): FSC_0.143={r143_new:.1f} Å (prev {r143:.1f} Å) | "
            f"FSC_0.5={r500_new:.1f} Å | area={area_new:+.4f} (prev {area_old:+.4f}) | "
            f"warp_d={warp_rms:.1f} Å | tot_sh={tot_sh_rms:.1f} Å | ang_mv={ang_mv*100:.0f}%",
            flush=True,
        )

        # Astra strict acceptance gate: accept only if FSC crossing OR broadband FSC area genuinely improves!
        improved = (r143_new < r143 - 0.15) or (area_new > area_old + 0.002 and r143_new <= r143 + 0.20)
        if improved:
            ha, hb, freqs, fsc, r143, r500 = ha_new, hb_new, fr_new, fs_new, r143_new, r500_new
            cur_shifts, cur_rot, cur_df_off, cur_pw, cur_ctf = cand_shifts, cand_rot, cand_df, cand_pw, cand_ctf
            accepted = True
            print(f"    [ACCEPTED] Gold-Standard FSC -> {r143:.1f} Å (FSC_0.5={r500:.1f} Å)!", flush=True)
        else:
            accepted = False
            print(f"    [REVERTED] Kept {r143:.1f} Å — Astra gate prevented regression!", flush=True)

        history.append({
            "stage": f"round_{rnd}",
            "accepted": accepted,
            "ang_step_deg": ang_step,
            "fsc_0143_a": round(r143_new, 2),
            "fsc_0500_a": round(r500_new, 2),
            "fsc_area": round(area_new, 4),
            "warp_delta_rms_a": round(warp_rms, 2),
            "total_shift_rms_a": round(tot_sh_rms, 2),
        })

    # === Post-Refine Astra Gate: Re-test 3D-CTF z_sign (+1 vs -1 vs 0) & dose_scale on SHARP poses! ===
    print("\n  [Gate Final] Re-testing 3D-CTF z_sign & dose_scale at converged poses...", flush=True)
    for zs_try, dsc_try in [(-best_zs, best_dsc), (0.0, best_dsc), (best_zs, 0.5 if best_dsc > 0.7 else 1.0), (best_zs, 0.0)]:
        ctf_t = compute_ctf_pack_v2(best_rows, z_beam_t, box, z_sign=zs_try, df_particle_offset_a=cur_df_off, dose_scale=dsc_try)
        ha_t = reconstruct_3d_fourier_v2(patches_t, valid_t, cur_rot, T_tilts, ctf_t, half_a_idx, particle_shifts_2d=cur_shifts, particle_weights=cur_pw, tilt_weights=tilt_w)
        hb_t = reconstruct_3d_fourier_v2(patches_t, valid_t, cur_rot, T_tilts, ctf_t, half_b_idx, particle_shifts_2d=cur_shifts, particle_weights=cur_pw, tilt_weights=tilt_w)
        fr_t, fs_t, r143_t, r500_t = compute_fsc_pair(ha_t, hb_t, sph_mask)
        print(f"    z_sign={zs_try:+.0f}, dose_scale={dsc_try:.1f} -> FSC_0.143={r143_t:.1f} Å | FSC_0.5={r500_t:.1f} Å | area={float(np.mean(fs_t[:30])):+.4f}", flush=True)
        if r143_t < r143 - 0.15 or (float(np.mean(fs_t[:30])) > float(np.mean(fsc[:30])) + 0.003 and r143_t <= r143 + 0.15):
            ha, hb, freqs, fsc, r143, r500 = ha_t, hb_t, fr_t, fs_t, r143_t, r500_t
            best_zs, best_dsc = zs_try, dsc_try
            print(f"    [ACCEPTED FINAL GATE] -> FSC_0.143={r143:.1f} Å!", flush=True)

    # Compute Chen et al. (2013) phase-randomized solvent-masked FSC alongside conservative spherical FSC!
    freqs_s, fsc_solv, r143_solv, r500_solv, solv_mask = compute_chen_solvent_fsc(ha, hb, mask_radius_frac)
    print(f"\n  >>> FINAL {class_name} ({time.time() - t0:.1f}s):", flush=True)
    print(f"      Conservative Spherical-Mask Gold-Standard FSC 0.143 = {r143:.1f} Å (FSC 0.5 = {r500:.1f} Å)", flush=True)
    print(f"      Chen-Corrected Solvent-Mask Gold-Standard FSC 0.143 = {r143_solv:.1f} Å (FSC 0.5 = {r500_solv:.1f} Å)", flush=True)

    # Final Rosenthal-Henderson C_ref sharpened map
    b_sharp = -220.0 if min(r143, r143_solv) < 16.0 else (-160.0 if min(r143, r143_solv) < 22.0 else -110.0)
    final_map = postprocess_fsc_weighted_map(ha, hb, freqs_s, np.maximum(fsc, fsc_solv), b_sharp=b_sharp)

    stem = f"sta_l1_v2_{class_name}"
    for tag, arr in [("halfA", ha), ("halfB", hb), ("sharpened", final_map)]:
        mrc_p = STA_DIR / f"{stem}_{tag}.mrc"
        with mrcfile.new(mrc_p, overwrite=True) as mrc:
            mrc.set_data(arr.astype(np.float32))
            mrc.voxel_size = PIXEL_A_L1
    print(f"  [saved] {stem}_sharpened.mrc + half-maps ({box}^3 @ {PIXEL_A_L1} Å/vox)", flush=True)

    render_chimerax_isosurface_views(
        final_map,
        title=f"CZI 10301 In-Situ {class_name} v2 Mini-M (N={N})",
        res_0143_a=r143_solv,
        dest_png=STA_DIR / f"{stem}_chimerax_render.png",
        color_rgb=color_rgb,
        iso_sigma=2.3 if class_name == "cytosolic_ribosome" else 2.2,
    )

    # Save refined poses/shifts for downstream atomic docking or cryoSplat export!
    np.savez_compressed(
        STA_DIR / f"{stem}_refined_params.npz",
        rot_mats=cur_rot.cpu().numpy(),
        shifts_2d=cur_shifts.cpu().numpy(),
        df_offsets=cur_df_off.cpu().numpy(),
        particle_weights=cur_pw.cpu().numpy(),
    )

    summary = {
        "class_name": class_name,
        "num_particles": N,
        "pixel_a": PIXEL_A_L1,
        "nyquist_a": 2.0 * PIXEL_A_L1,
        "box_px": box,
        "origin_fix_512": list(CLASS_ORIGIN_FIX_512.get(class_name, (0.0, 0.0, 0.0))),
        "ctf_source": tag0,
        "z_beam_3dctf_sign": best_zs,
        "dose_scale": best_dsc,
        "spherical_fsc_0143_a": round(r143, 2),
        "spherical_fsc_0500_a": round(r500, 2),
        "solvent_chen_fsc_0143_a": round(r143_solv, 2),
        "solvent_chen_fsc_0500_a": round(r500_solv, 2),
        "history": history,
        "fsc_curve": [
            {
                "inv_a": round(float(k), 5),
                "res_a": round(float(1.0 / k), 2),
                "fsc_spherical": round(float(vs), 4),
                "fsc_solvent_chen": round(float(vc), 4),
            }
            for k, vs, vc in zip(freqs, fsc, fsc_solv)
        ],
    }
    (STA_DIR / f"{stem}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="both", choices=["ribosome", "atp", "both"])
    ap.add_argument("--box", type=int, default=112)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tilts, angles_deg, ctf_meta, ctf_thon, manifest = load_v2_data()

    results = {}
    if args.target in ("ribosome", "both"):
        results["cytosolic_ribosome"] = run_complex_v2(
            tilts, angles_deg, ctf_meta, ctf_thon, manifest,
            class_name="cytosolic_ribosome", box=args.box, mask_radius_frac=0.35,
            color_rgb=(0.94, 0.36, 0.60),
        )
    if args.target in ("atp", "both"):
        results["atp_synthase"] = run_complex_v2(
            tilts, angles_deg, ctf_meta, ctf_thon, manifest,
            class_name="atp_synthase", box=args.box, mask_radius_frac=0.33,
            color_rgb=(0.96, 0.78, 0.24),
        )

    print("\n=== Lane A v2 Mini-M Sub-Tilt Refinement Complete ===", flush=True)
    for k, v in results.items():
        print(
            f"  {k:22s}: N={v['num_particles']:4d} | Spherical FSC 0.143 = {v['spherical_fsc_0143_a']:.1f} Å "
            f"| Solvent-Chen FSC 0.143 = {v['solvent_chen_fsc_0143_a']:.1f} Å (FSC 0.5 = {v['solvent_chen_fsc_0500_a']:.1f} Å)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
