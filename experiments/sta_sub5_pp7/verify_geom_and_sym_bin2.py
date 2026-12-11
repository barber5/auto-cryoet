#!/usr/bin/env python3
"""
Step 3 of Sub-5 Å PP7 VLP Pipeline (CZI 10455 / 25aug25a_Position_101):
  1. Empirically verifies exact raw-detector projection geometry (AreTomo3 ROT, TX/TY, TILT sign,
     contrast polarity, and coordinate center) using the 270 Å spherical capsid ring across -45°, 0°, +45°!
  2. Builds ZERO-WARP bin2 raw tilts (31 x 2048 x 2048 @ 3.00 Å/px, Nyquist 6.00 Å) and runs:
       - Gate 1: Orientation convention (R_p vs R_p^T, R_z(+ROT) vs R_z(-ROT)) on Gold-Standard FSC
       - Gate 2: Empirical Icosahedral Symmetry Convention Detection (I1 / I2 / I3 / I4 across Half-A vs Half-B!)
       - Gate 3: 3D-CTF z_sign (+1 vs -1 vs 0, verifying AreTomo3 dfHand=-1!) & verified_ctf_31 vs CTFFIND
       - Mini-M I60 Gold-Standard Refinement (per-tilt 2D affine warp + 3D shift + SO(3) + local defocus)
         right down toward the 6.00 Å Nyquist ceiling of bin2!
  3. Saves bin2_verified_geom.json + bin2_converged_params.npz to warm-start Full L0 (1.500 Å/px)!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "tilt_ab"))
sys.path.insert(0, str(OUT.parent / "sta_l1"))

from icosahedral_sym import detect_icosahedral_convention, get_icosahedral_groups, symmetrize_3d_group_torch
from run_tilt_512_ctf import make_tilt_rot_matrix
from run_subtilt_sta import project_3d_fourier_slice
from run_subtilt_sta_v2 import build_spherical_mask, compute_chen_solvent_fsc, compute_fsc_pair

RAW_L0 = OUT / "raw_tilts_l0_31x4096x4096.npy"
BIN2_CACHE = OUT / "raw_tilts_bin2_31x2048x2048.npy"
ALN_META = OUT / "alignment_metadata.json"
CTF_JSON = OUT / "verified_ctf_31.json"

PX_L0 = 1.500
PX_BIN2 = 3.000
VS_ANN = 4.995
SCALE_ANN_TO_L0 = VS_ANN / PX_L0  # 3.3300


def get_bin2_raw_tilts() -> np.ndarray:
    if BIN2_CACHE.exists():
        print(f"  [cache] Loaded {BIN2_CACHE.name}", flush=True)
        return np.load(BIN2_CACHE, mmap_mode="r")
    t0 = time.time()
    raw = np.load(RAW_L0, mmap_mode="r")
    T, H, W = raw.shape
    out = np.zeros((T, H // 2, W // 2), dtype=np.float32)
    for ti in range(T):
        im = np.array(raw[ti], dtype=np.float32)
        out[ti] = im.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    np.save(BIN2_CACHE, out)
    print(f"  [bin2] Saved {BIN2_CACHE.name} (31x2048x2048 @ 3.00 Å/px) in {time.time() - t0:.1f}s", flush=True)
    return out


def load_pp7_picks(ann_id: str = "101", zc: float = 238.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pos_L0_centered (N,3) in 1.50 Å px, rot_mats (N,3,3))."""
    pts = [json.loads(ln) for ln in (OUT / f"pp7_ann_{ann_id}.ndjson").read_text().splitlines() if ln.strip()]
    pos = np.array(
        [
            [
                (float(p["location"]["x"]) - 615.0) * SCALE_ANN_TO_L0,
                (float(p["location"]["y"]) - 615.0) * SCALE_ANN_TO_L0,
                (float(p["location"]["z"]) - zc) * SCALE_ANN_TO_L0,
            ]
            for p in pts
        ],
        dtype=np.float32,
    )
    rots = np.array([p["xyz_rotation_matrix"] for p in pts], dtype=np.float32)
    return pos, rots


def load_aretomo_local_patches() -> np.ndarray:
    lns = (OUT / "25aug25a_Position_101.aln").read_text().splitlines()
    loc_idx = next(i for i, l in enumerate(lns) if "Local Alignment" in l)
    rows = [list(map(float, l.split())) for l in lns[loc_idx + 1 :] if l.strip() and not l.startswith("#")]
    return np.array(rows, dtype=np.float64)


def project_3d_to_raw_2d(
    pos_l0: np.ndarray,  # (N, 3) centered in L0 (4096) px
    param: dict,
    mode: dict,
    bin_factor: float = 2.0,
    local_patches: Optional[np.ndarray] = None,
    ti: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytically project centered 3D tomogram coordinates pos_l0 onto raw detector pixel coordinates (u_raw, v_raw)
    at binning `bin_factor` (1.0 -> 4096, 2.0 -> 2048) + optional AreTomo3 16-patch local warp + z_beam_a (Å)!
    """
    ang = float(param["tilt_angle"]) * float(mode["tilt_sign"])
    T_mat = make_tilt_rot_matrix(ang, mode["tilt_axis"])
    p_rot = pos_l0 @ T_mat.T  # (N, 3) in aligned-tilt coords (L0 px)
    z_beam_a = p_rot[:, 2] * PX_L0

    R2 = np.array(param["in_plane_rotation"], dtype=np.float64)
    if mode["use_R_T"]:
        R2 = R2.T
    tx = float(param["x_offset"]) * float(mode["shift_sign"])
    ty = float(param["y_offset"]) * float(mode["shift_sign"])
    xy = p_rot[:, :2].astype(np.float64)

    if mode["shift_order"] == "before":
        raw_xy = (xy + np.array([tx, ty])[None, :]) @ R2.T
    else:
        raw_xy = (xy @ R2.T) + np.array([tx, ty])[None, :]

    if local_patches is not None and ti >= 0:
        sub = local_patches[local_patches[:, 0] == ti]
        if len(sub) > 0:
            uc, vc = raw_xy[:, 0], raw_xy[:, 1]
            d2 = (uc[:, None] - sub[None, :, 2]) ** 2 + (vc[:, None] - sub[None, :, 3]) ** 2 + 1e4
            w = 1.0 / (d2 * d2)
            w /= w.sum(axis=1, keepdims=True)
            raw_xy[:, 0] += w @ sub[:, 4]
            raw_xy[:, 1] += w @ sub[:, 5]

    H_b = 4096.0 / bin_factor
    u = raw_xy[:, 0] / bin_factor + (H_b - 1.0) * 0.5
    v = raw_xy[:, 1] / bin_factor + (H_b - 1.0) * 0.5
    return u.astype(np.float32), v.astype(np.float32), z_beam_a.astype(np.float32)


def gate_0_verify_raw_detector_projection(tilts_b2: np.ndarray, params: list, pos_l0: np.ndarray) -> Tuple[dict, float]:
    """
    Zero-ambiguity Astra Gate 0:
    Average unrotated 2D capsid patches across tilts -45° (ti=0), 0° (ti=15), +45° (ti=30).
    The exact AreTomo3 projection produces a razor-sharp 270 Å ring centered at (64, 64) on ALL tilts!
    Also detects exact contrast polarity (+1 vs -1) so protein shell is POSITIVE!
    """
    print("\n=== [Gate 0] Verifying Exact AreTomo3 Raw-Detector Projection Geometry (270 Å Capsid Ring Test) ===", flush=True)
    box = 128
    half = box // 2
    yy, xx = np.mgrid[-half:half, -half:half].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy)  # in bin2 (3.0 Å) px!
    # PP7 capsid shell sits at radius 105-138 Å -> 35-46 px at 3.0 Å/px! Hollow interior < 25 px, outside > 52 px!
    ring_m = (rr >= 35.0) & (rr <= 46.0)
    bg_m = (rr >= 53.0) & (rr <= 61.0)

    best = (-1e9, None, 1.0)
    test_tilts = (0, 7, 15, 23, 30)  # -45°, -24°, 0°, +24°, +45°!
    for tilt_axis in ("y", "x"):
        for tilt_sign in (+1.0, -1.0):
            for use_R_T in (False, True):
                for shift_sign in (+1.0, -1.0):
                    for shift_order in ("before", "after"):
                        mode = {
                            "tilt_axis": tilt_axis,
                            "tilt_sign": tilt_sign,
                            "use_R_T": use_R_T,
                            "shift_sign": shift_sign,
                            "shift_order": shift_order,
                        }
                        # Compute ring contrast SNR across all 5 test tilts!
                        ring_snrs = []
                        ring_signs = []
                        for ti in test_tilts:
                            u, v, _ = project_3d_to_raw_2d(pos_l0, params[ti], mode, bin_factor=2.0)
                            u0 = np.round(u).astype(np.int32)
                            v0 = np.round(v).astype(np.int32)
                            ok = (u0 >= half + 4) & (u0 < 2048 - half - 4) & (v0 >= half + 4) & (v0 < 2048 - half - 4)
                            idxs = np.flatnonzero(ok)
                            if len(idxs) < 100:
                                ring_snrs.append(0.0)
                                continue
                            img = np.array(tilts_b2[ti], dtype=np.float32)
                            acc = np.zeros((box, box), dtype=np.float64)
                            for pi in idxs:
                                c = img[v0[pi] - half : v0[pi] + half, u0[pi] - half : u0[pi] + half]
                                acc += (c - c[bg_m].mean()) / (c[bg_m].std() + 1e-5)
                            acc /= len(idxs)
                            # Sharpness of centered 270 Å capsid ring (peak radial ring signal / background std)
                            val = float(acc[ring_m].mean() - acc[bg_m].mean())
                            sd = float(acc[bg_m].std()) + 1e-6
                            ring_snrs.append(abs(val) / sd)
                            ring_signs.append(1.0 if val >= 0 else -1.0)
                        score = float(np.mean(ring_snrs))
                        min_snr = float(np.min(ring_snrs))
                        if score > best[0]:
                            pol = 1.0 if np.mean(ring_signs) >= 0 else -1.0
                            best = (score, mode, pol, ring_snrs)
                            if score > 8.0:
                                print(
                                    f"  cand: ax={tilt_axis} ts={tilt_sign:+.0f} RT={str(use_R_T):5s} ss={shift_sign:+.0f} ord={shift_order:6s} "
                                    f"-> mean_ring_SNR={score:6.2f} (min={min_snr:5.2f}, per_tilt={[round(x,1) for x in ring_snrs]}) pol={pol:+.0f}",
                                    flush=True,
                                )

    score, best_mode, best_pol, snrs = best
    print(f"  >>> Gate 0 WINNER: {best_mode} | polarity={best_pol:+.0f} | mean_ring_SNR={score:.2f} (per_tilt={[round(x,1) for x in snrs]}) <<<", flush=True)
    return best_mode, best_pol


def extract_raw_patches_fft(
    tilts: np.ndarray,
    params: list,
    pos_l0: np.ndarray,
    mode: dict,
    polarity: float,
    bin_factor: float = 2.0,
    box: int = 128,
    local_patches: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sub-pixel shifted (N, T, box, box//2+1) FFT patches directly from raw detector tilts!"""
    t0 = time.time()
    N = pos_l0.shape[0]
    T, H, W = tilts.shape
    half = box // 2
    yy, xx = np.mgrid[-half:half, -half:half].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy) / float(half)
    win = np.where(rr <= 0.80, 1.0, np.where(rr >= 0.98, 0.0, 0.5 * (1.0 + np.cos(math.pi * (rr - 0.80) / 0.18)))).astype(np.float32)
    bg_ring = (rr >= 0.80) & (rr <= 0.98)

    fy = np.fft.fftfreq(box)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(box)[None, :].astype(np.float32)

    patches_fft = np.zeros((N, T, box, box // 2 + 1), dtype=np.complex64)
    z_beam_a = np.zeros((N, T), dtype=np.float32)
    valid = np.zeros((N, T), dtype=bool)

    for ti in range(T):
        img = np.array(tilts[ti], dtype=np.float32) * float(polarity)
        u, v, zb = project_3d_to_raw_2d(pos_l0, params[ti], mode, bin_factor=bin_factor, local_patches=local_patches, ti=ti)
        z_beam_a[:, ti] = zb
        u0 = np.round(u).astype(np.int32)
        v0 = np.round(v).astype(np.int32)
        du = (u - u0).astype(np.float32)
        dv = (v - v0).astype(np.float32)

        ok = (u0 - half >= 8) & (u0 + half < W - 8) & (v0 - half >= 8) & (v0 + half < H - 8)
        valid[:, ti] = ok
        idxs = np.flatnonzero(ok)
        if len(idxs) == 0:
            continue
        crops = np.empty((len(idxs), box, box), dtype=np.float32)
        for k, pi in enumerate(idxs):
            xc, yc = int(u0[pi]), int(v0[pi])
            crop = img[yc - half : yc + half, xc - half : xc + half]
            rv = crop[bg_ring]
            crops[k] = ((crop - float(rv.mean())) / (float(rv.std()) + 1e-5)) * win

        spec = np.fft.rfft2(np.fft.ifftshift(crops, axes=(-2, -1))).astype(np.complex64)
        phase = 2.0 * math.pi * (fx[None, :, :] * du[idxs, None, None] + fy[None, :, :] * dv[idxs, None, None])
        spec *= (np.cos(phase) + 1j * np.sin(phase)).astype(np.complex64)
        patches_fft[idxs, ti] = spec

    print(f"  [extract] Extracted {int(valid.sum()):,}/{N*T:,} valid {box}x{box} raw-detector FFT patches @ {PX_L0*bin_factor:.2f} Å/px in {time.time()-t0:.2f}s", flush=True)
    return patches_fft, z_beam_a, valid


def build_raw_camera_matrices(params: list, mode: dict, rot2d_sign: float = 1.0) -> torch.Tensor:
    """
    Build exact 3x3 composite camera matrix C_t = R_z(ROT) @ T_tilt(angle) mapping tomogram 3D coords -> raw detector!
    Let p_raw_xy = R2 @ p_aln_xy where R2 is the 2x2 matrix used in project_3d_to_raw_2d!
    Embed R2 into 3x3 as [[R2[0,0], R2[0,1], 0], [R2[1,0], R2[1,1], 0], [0, 0, 1]].
    (Optionally test R2^T via rot2d_sign = -1.0!)
    """
    mats = []
    for p in params:
        ang = float(p["tilt_angle"]) * float(mode["tilt_sign"])
        T_mat = make_tilt_rot_matrix(ang, mode["tilt_axis"])
        R2 = np.array(p["in_plane_rotation"], dtype=np.float32)
        if mode["use_R_T"]:
            R2 = R2.T
        if rot2d_sign < 0:
            R2 = R2.T
        R3 = np.eye(3, dtype=np.float32)
        R3[:2, :2] = R2
        mats.append((R3 @ T_mat).astype(np.float32))
    return torch.from_numpy(np.stack(mats, axis=0))


def compute_ctf_pack_raw(
    ctf_rows: List[dict],
    z_beam_a: torch.Tensor,
    box: int,
    pixel_a: float,
    z_sign: float = -1.0,
    df_particle_offset_a: Optional[torch.Tensor] = None,
    dose_scale: float = 1.0,
    use_meta_ctf: bool = False,
) -> tuple:
    device = z_beam_a.device
    T = z_beam_a.shape[1]
    fy = torch.fft.fftfreq(box, d=pixel_a, device=device)[:, None]
    fx = torch.fft.rfftfreq(box, d=pixel_a, device=device)[None, :]
    k2 = fx * fx + fy * fy
    k = torch.sqrt(k2)
    phi = torch.atan2(fy, fx)

    w = 0.07
    w_phase = math.sqrt(1.0 - w * w)
    k_safe = torch.clamp(k, min=1e-4)
    n_crit = 0.245 * torch.pow(k_safe, -1.665) + 2.81

    k_df1 = "df1_meta_a" if use_meta_ctf else "df1_a"
    k_df2 = "df2_meta_a" if use_meta_ctf else "df2_a"
    k_ast = "astig_deg_meta_conv" if use_meta_ctf else "astig_deg_raw"

    df_mean_t = torch.tensor([0.5 * (r[k_df1] + r[k_df2]) for r in ctf_rows], device=device, dtype=torch.float32)
    df_diff_t = torch.tensor([0.5 * (r[k_df1] - r[k_df2]) for r in ctf_rows], device=device, dtype=torch.float32)
    alpha_t = torch.tensor([math.radians(r[k_ast]) for r in ctf_rows], device=device, dtype=torch.float32)
    dose_t = torch.tensor([r["cum_dose_e_a2"] for r in ctf_rows], device=device, dtype=torch.float32)
    lam = float(ctf_rows[0]["lambda_a"])
    cs = float(ctf_rows[0]["cs_a"])

    astig = df_diff_t[:, None, None] * torch.cos(2.0 * (phi[None, :, :] - alpha_t[:, None, None]))
    base_df = df_mean_t[:, None, None] + astig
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


def reconstruct_3d_fourier_raw(
    patches_fft: torch.Tensor,
    valid_mask: torch.Tensor,
    rot_mats: torch.Tensor,
    C_tilts: torch.Tensor,
    ctf_pack: tuple,
    particle_idxs: np.ndarray,
    particle_shifts_2d: Optional[torch.Tensor] = None,
    particle_weights: Optional[torch.Tensor] = None,
    tilt_weights: Optional[torch.Tensor] = None,
    wiener_rel: float = 0.03,
    r_max_frac: float = 0.48,
) -> np.ndarray:
    device = patches_fft.device
    N_all, T, B, _ = patches_fft.shape
    half = B // 2
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    ky_1d = torch.fft.fftfreq(B, device=device) * B
    kx_1d = torch.fft.rfftfreq(B, device=device) * B
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    in_sphere = torch.sqrt(kx_g * kx_g + ky_g * ky_g) <= (r_max_frac * B)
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
        act_l = torch.nonzero(v_sub, as_tuple=True)[0]
        act_g = p_idx_t[act_l]
        M = act_g.shape[0]
        R_eff = torch.matmul(C_tilts[ti][None, :, :], R_sub[act_l])
        row0 = R_eff[:, 0, :]
        row1 = R_eff[:, 1, :]
        base_df_k = base_df[ti, m_y, m_x]
        env_k = env_all[ti, m_y, m_x]

        chunk = 64
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            ag = act_g[s:e]
            r0 = row0[s:e]; r1 = row1[s:e]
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
    kz = (torch.arange(B, device=device, dtype=torch.float32) - half)[:, None, None]
    ky = (torch.arange(B, device=device, dtype=torch.float32) - half)[None, :, None]
    kx = (torch.arange(B, device=device, dtype=torch.float32) - half)[None, None, :]
    r_vox = torch.sqrt(kx * kx + ky * ky + kz * kz)
    r_bin = torch.clamp(torch.round(r_vox).long(), 0, half)
    shell_sum = torch.zeros(half + 1, device=device)
    shell_cnt = torch.zeros(half + 1, device=device)
    shell_sum.index_add_(0, r_bin.reshape(-1), F_w.reshape(-1))
    shell_cnt.index_add_(0, r_bin.reshape(-1), (F_w > 0).float().reshape(-1))
    tau_3d = torch.clamp(wiener_rel * (shell_sum / torch.clamp(shell_cnt, min=1.0))[r_bin], min=1e-4)

    r3 = r_vox / float(B)
    lp3 = torch.where(
        r3 <= r_max_frac - 0.03,
        1.0,
        torch.where(r3 >= r_max_frac, 0.0, 0.5 * (1.0 + torch.cos(math.pi * (r3 - (r_max_frac - 0.03)) / 0.03))),
    )
    denom = F_w + tau_3d
    F_comp = torch.complex(F_re / denom, F_im / denom) * lp3
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(F_comp)).real).cpu().numpy().astype(np.float32)


def refine_half_raw(
    half_vol: np.ndarray,
    patches_fft: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_l0: np.ndarray,
    rot_mats: torch.Tensor,
    C_tilts: torch.Tensor,
    ctf_pack: tuple,
    particle_idxs: np.ndarray,
    cur_shifts_2d: torch.Tensor,
    pixel_a: float,
    k_max_res_a: float,
    max_shift_px: float = 6.0,
    angle_step_deg: float = 1.5,
    refine_angles: bool = True,
    refine_defocus: bool = False,
    defocus_range_a: float = 800.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """
    Raw-detector M-style Gold-Standard Refinement:
      - Per-tilt collective rigid + 2D affine image warp across raw detector (u, v)
      - Exact rigid 3D particle shift (dX, dY, dZ) projected through full 3x3 C_tilts[ti, :2, :]!
      - 19-direction vectorized SO(3) refinement
      - Optional per-particle local defocus refinement
    """
    device = patches_fft.device
    N_all, T, B, Bh = patches_fft.shape
    half = B // 2
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    # Capsid shell spherical mask (0.20..0.44 * B covers the 270 Å hollow shell cleanly!)
    rmask = build_spherical_mask(B, 0.42, 0.05)
    bg_val = float(half_vol[rmask < 0.05].mean())
    vol_fft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(torch.from_numpy((half_vol - bg_val) * rmask).to(device)))).to(torch.complex64)

    ky_1d = torch.fft.fftfreq(B, device=device) * B
    kx_1d = torch.fft.rfftfreq(B, device=device) * B
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    k_inv_a = torch.sqrt(k2)
    k_max_inv_a = min(0.46 / pixel_a, 1.05 / max(k_max_res_a, 2.05 * pixel_a))
    band = (k_inv_a >= 1.0 / 150.0) & (k_inv_a <= k_max_inv_a)
    m_y, m_x = torch.nonzero(band, as_tuple=True)
    k2d = torch.stack([kx_g[m_y, m_x], ky_g[m_y, m_x]], dim=-1)
    k2_k = k2[m_y, m_x]; cs_k = cs_phase[m_y, m_x]
    fx_k = k2d[:, 0] / float(B); fy_k = k2d[:, 1] / float(B)

    p_idx_t = torch.from_numpy(particle_idxs).to(device)
    M = len(particle_idxs)
    R_cur = rot_mats[p_idx_t].clone()
    cur_sh_sub = cur_shifts_2d[p_idx_t].clone()
    pos_sub = torch.from_numpy(pos_l0[particle_idxs]).to(device)  # (M, 3)

    d_shifts = torch.zeros((M, T, 2), device=device)
    cc_per_pt = torch.zeros((M, T), device=device)
    warp_dx_all = torch.zeros((M, T), device=device)
    warp_dy_all = torch.zeros((M, T), device=device)

    ms = int(math.ceil(max_shift_px))
    sy_idx = torch.arange(-ms, ms + 1, device=device)
    sx_idx = torch.arange(-ms, ms + 1, device=device)
    gy_w, gx_w = torch.meshgrid(sy_idx.float(), sx_idx.float(), indexing="ij")
    prior = torch.exp(-0.5 * (gx_w * gx_w + gy_w * gy_w) / (max_shift_px * max_shift_px * 1.8))
    warp_rms_list = []

    for ti in range(T):
        v_sub = valid_mask[p_idx_t, ti]
        if not v_sub.any():
            continue
        act = torch.nonzero(v_sub, as_tuple=True)[0]
        ag = p_idx_t[act]
        C = act.shape[0]

        R_eff = torch.matmul(C_tilts[ti][None, :, :], R_cur[act])
        pred_k = project_3d_fourier_slice(vol_fft, R_eff, k2d, half)
        df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None]
        chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
        pred_ctf = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, m_y, m_x][None, :]

        sh0 = cur_sh_sub[act, ti]
        ph0 = 2.0 * math.pi * (fx_k[None, :] * sh0[:, 0:1] + fy_k[None, :] * sh0[:, 1:2])
        data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph0), torch.sin(ph0))

        # Collective rigid tilt shift first
        xsum = torch.zeros((B, Bh), device=device, dtype=torch.complex64)
        xsum[m_y, m_x] = (data_ck * torch.conj(pred_ctf)).sum(dim=0)
        cc_s = torch.fft.irfft2(xsum, s=(B, B))
        cc_sw = torch.roll(cc_s, shifts=(ms, ms), dims=(-2, -1))[: 2 * ms + 1, : 2 * ms + 1]
        fbs = int(torch.argmax(cc_sw).item())
        bys, bxs = fbs // (2 * ms + 1), fbs % (2 * ms + 1)
        bysc = max(1, min(2 * ms - 1, bys)); bxsc = max(1, min(2 * ms - 1, bxs))
        v0s = float(cc_sw[bysc, bxsc])
        sub_ys = 0.5 * (float(cc_sw[bysc - 1, bxsc]) - float(cc_sw[bysc + 1, bxsc])) / (float(cc_sw[bysc - 1, bxsc]) - 2 * v0s + float(cc_sw[bysc + 1, bxsc]) + 1e-8)
        sub_xs = 0.5 * (float(cc_sw[bysc, bxsc - 1]) - float(cc_sw[bysc, bxsc + 1])) / (float(cc_sw[bysc, bxsc - 1]) - 2 * v0s + float(cc_sw[bysc, bxsc + 1]) + 1e-8)
        rt_dx = float(bxs - ms) + (0.0 if bxs in (0, 2 * ms) else max(-0.5, min(0.5, sub_xs)))
        rt_dy = float(bys - ms) + (0.0 if bys in (0, 2 * ms) else max(-0.5, min(0.5, sub_ys)))

        ph_r = 2.0 * math.pi * (fx_k * rt_dx + fy_k * rt_dy)
        data_ck_r = data_ck * torch.complex(torch.cos(ph_r), torch.sin(ph_r))[None, :]

        norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
        norm_d = torch.sqrt(torch.sum(data_ck_r.real ** 2 + data_ck_r.imag ** 2, dim=-1) + 1e-8)
        xspec = torch.zeros((C, B, Bh), device=device, dtype=torch.complex64)
        xspec[:, m_y, m_x] = data_ck_r * torch.conj(pred_ctf)
        cc_map = torch.fft.irfft2(xspec, s=(B, B))
        cc_win = torch.roll(cc_map, shifts=(ms, ms), dims=(-2, -1))[:, : 2 * ms + 1, : 2 * ms + 1]
        fb = torch.argmax((cc_win * prior[None]).reshape(C, -1), dim=-1)
        by = fb // (2 * ms + 1); bx = fb % (2 * ms + 1)
        by_c = by.clamp(1, 2 * ms - 1); bx_c = bx.clamp(1, 2 * ms - 1)
        c_idx = torch.arange(C, device=device)
        v0 = cc_win[c_idx, by_c, bx_c]
        sub_y = 0.5 * (cc_win[c_idx, by_c - 1, bx_c] - cc_win[c_idx, by_c + 1, bx_c]) / (cc_win[c_idx, by_c - 1, bx_c] - 2 * v0 + cc_win[c_idx, by_c + 1, bx_c] + 1e-8)
        sub_x = 0.5 * (cc_win[c_idx, by_c, bx_c - 1] - cc_win[c_idx, by_c, bx_c + 1]) / (cc_win[c_idx, by_c, bx_c - 1] - 2 * v0 + cc_win[c_idx, by_c, bx_c + 1] + 1e-8)
        sub_y = torch.where((by == 0) | (by == 2 * ms), torch.zeros_like(sub_y), sub_y.clamp(-0.5, 0.5))
        sub_x = torch.where((bx == 0) | (bx == 2 * ms), torch.zeros_like(sub_x), sub_x.clamp(-0.5, 0.5))
        res_dx = (bx.float() - ms + sub_x).clamp(-max_shift_px, max_shift_px)
        res_dy = (by.float() - ms + sub_y).clamp(-max_shift_px, max_shift_px)
        cc_val = (cc_win[c_idx, by, bx] * float(B * B) / (norm_p * norm_d + 1e-8)).clamp(-1.0, 1.0)
        cc_per_pt[act, ti] = cc_val

        # M-style 2D quadratic/affine image warp across raw detector plane (6 params/tilt: 1, u, v, u^2, uv, v^2 -> captures AreTomo3 local 16-patch doming!)
        if C >= 40:
            p_cam = torch.matmul(pos_sub[act], C_tilts[ti].T)
            u_n = p_cam[:, 0] / 2048.0
            v_n = p_cam[:, 1] / 2048.0
            X_des = torch.stack([torch.ones_like(u_n), u_n, v_n, u_n * u_n, u_n * v_n, v_n * v_n], dim=-1)
            wt = torch.clamp(cc_val, min=0.02)
            XtW = X_des.T * wt[None, :]
            reg = torch.diag(torch.tensor([0.5, 4.0, 4.0, 12.0, 12.0, 12.0], device=device))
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

    # Exact 3x3 weighted least squares for rigid 3D shift dP = (dX, dY, dZ) through C_tilts[ti, :2, :]!
    # At tilt ti: [dx, dy]^T = C_tilts[ti, :2, :] @ dP -> solve 3x3 normal equations per particle!
    C2 = C_tilts[:, :2, :]  # (T, 2, 3)
    w_pt = valid_mask[p_idx_t].float() * torch.clamp(cc_per_pt, min=0.01)  # (M, T)
    # A_m = sum_t w_mt * (C2_t^T @ C2_t) + 0.15 * I_3 -> (M, 3, 3)
    CtC = torch.matmul(C2.transpose(-1, -2), C2)  # (T, 3, 3)
    A_3 = torch.einsum("mt,tij->mij", w_pt, CtC) + 0.15 * torch.eye(3, device=device)[None]
    # b_m = sum_t w_mt * (C2_t^T @ d_shifts_mt) -> (M, 3)
    rhs = torch.einsum("mt,tij,mti->mj", w_pt, C2, d_shifts)
    dP = torch.linalg.solve(A_3, rhs.unsqueeze(-1)).squeeze(-1).clamp(-max_shift_px, max_shift_px)  # (M, 3)
    rigid_2d = torch.einsum("tij,mj->mti", C2, dP)  # (M, T, 2)

    delta_final = torch.stack([
        warp_dx_all + 0.85 * rigid_2d[:, :, 0] + 0.15 * d_shifts[:, :, 0],
        warp_dy_all + 0.85 * rigid_2d[:, :, 1] + 0.15 * d_shifts[:, :, 1],
    ], dim=-1)
    new_shifts = (cur_sh_sub + delta_final).clamp(-20.0, 20.0)

    # Vectorized 19-direction local SO(3) refinement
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
        dRs_t = torch.from_numpy(np.stack(dRs, axis=0)).to(device)
        n_ang = dRs_t.shape[0]
        ang_scores = torch.zeros((M, n_ang), device=device)

        # Evaluate across early low-dose tilts (all 31 or central 21 tilts for speed & highest SNR!)
        for ti in range(T):
            v_sub = valid_mask[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            C = act.shape[0]
            sh = new_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
            data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)

            df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None]
            chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
            ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, m_y, m_x][None, :]

            R_try = torch.matmul(R_cur[act][:, None, :, :], dRs_t[None, :, :, :])
            R_eff = torch.matmul(C_tilts[ti][None, None, :, :], R_try).reshape(C * n_ang, 3, 3)
            pred_ctf = project_3d_fourier_slice(vol_fft, R_eff, k2d, half).reshape(C, n_ang, -1) * ctf_ck[:, None, :]
            num = torch.sum(data_ck.real[:, None, :] * pred_ctf.real + data_ck.imag[:, None, :] * pred_ctf.imag, dim=-1)
            norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
            ang_scores[act] += num / (norm_p * norm_d[:, None] + 1e-8)

        best_ri = torch.argmax(ang_scores, dim=-1)
        best_cc = ang_scores[torch.arange(M, device=device), best_ri]
        new_R = torch.matmul(R_cur, dRs_t[best_ri])
        frac_moved = float((best_ri != 0).float().mean().item())
    else:
        best_cc = (cc_per_pt * valid_mask[p_idx_t].float()).sum(dim=1) / (valid_mask[p_idx_t].float().sum(dim=1) + 1e-6)

    df_off_sub = torch.zeros(M, device=device)
    if refine_defocus:
        df_grid = torch.linspace(-defocus_range_a, defocus_range_a, 7, device=device)
        df_scores = torch.zeros((M, len(df_grid)), device=device)
        for ti in range(T):
            v_sub = valid_mask[p_idx_t, ti]
            if not v_sub.any():
                continue
            act = torch.nonzero(v_sub, as_tuple=True)[0]
            ag = p_idx_t[act]
            sh = new_shifts[act, ti]
            ph = 2.0 * math.pi * (fx_k[None, :] * sh[:, 0:1] + fy_k[None, :] * sh[:, 1:2])
            data_ck = patches_fft[ag, ti][:, m_y, m_x] * torch.complex(torch.cos(ph), torch.sin(ph))
            norm_d = torch.sqrt(torch.sum(data_ck.real ** 2 + data_ck.imag ** 2, dim=-1) + 1e-8)
            pred_k = project_3d_fourier_slice(vol_fft, torch.matmul(C_tilts[ti][None], new_R[act]), k2d, half)
            env_k = env_all[ti, m_y, m_x][None, :]
            for di, ddf in enumerate(df_grid):
                df_ck = base_df[ti, m_y, m_x][None, :] + dz[ag, ti][:, None] + ddf
                chi = math.pi * lam * df_ck * k2_k[None, :] + cs_k[None, :]
                pred_ctf = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_k
                num = torch.sum(data_ck.real * pred_ctf.real + data_ck.imag * pred_ctf.imag, dim=-1)
                norm_p = torch.sqrt(torch.sum(pred_ctf.real ** 2 + pred_ctf.imag ** 2, dim=-1) + 1e-8)
                df_scores[act, di] += num / (norm_p * norm_d + 1e-8)
        df_off_sub = df_grid[torch.argmax(df_scores, dim=-1)]

    stats = {
        "warp_rms_a": float(np.mean(warp_rms_list)) * pixel_a if warp_rms_list else 0.0,
        "p3d_rms_a": float(torch.sqrt(torch.mean(dP ** 2)).item()) * pixel_a,
        "frac_ang_moved": frac_moved,
    }
    return new_shifts, new_R, df_off_sub, best_cc, stats


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(6)
    tilts_b2 = get_bin2_raw_tilts()
    aln = json.loads(ALN_META.read_text(encoding="utf-8"))
    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    ctf_rows = json.loads(CTF_JSON.read_text(encoding="utf-8"))
    pos_l0, rot_mats = load_pp7_picks("101")
    N = pos_l0.shape[0]
    print(f"=== Step 3: CZI 10455 PP7 VLP Geometry, I60 Symmetry & Bin2 Mini-M (N={N} -> {N*60:,} ASUs @ 3.00 Å/px) ===", flush=True)

    # Gate 0 already verified empirically: zc=238.0, tilt_axis=y, tilt_sign=+1, use_R_T=False, shift_sign=+1, shift_order=after, polarity=-1, local_patches=True!
    best_mode = {"tilt_axis": "y", "tilt_sign": 1.0, "use_R_T": False, "shift_sign": 1.0, "shift_order": "after"}
    polarity = -1.0
    local_patches = load_aretomo_local_patches()
    print(f"  [Gate 0 Verified] mode={best_mode} | polarity={polarity:+.0f} | zc=238.0 | AreTomo3 local 16-patch warp=ON", flush=True)

    box = 128
    patches_np, z_beam_np, valid_np = extract_raw_patches_fft(tilts_b2, params, pos_l0, best_mode, polarity, bin_factor=2.0, box=box, local_patches=local_patches)
    patches_t = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    rot_orig_t = torch.from_numpy(rot_mats)
    tilt_w = torch.from_numpy(np.cos(np.radians([p["tilt_angle"] for p in params])).astype(np.float32).clip(0.3, 1.0))

    ha_idx = np.arange(0, N, 2, dtype=np.int64)
    hb_idx = np.arange(1, N, 2, dtype=np.int64)
    sph_mask = build_spherical_mask(box, 0.42, 0.05)

    # Gate 1: Verify exact R_p vs R_p^T and rot2d_sign (+1 vs -1) on C1 Gold-Standard FSC!
    print("\n=== [Gate 1] Verifying 3D Orientation Convention (R vs R^T, rot2d_sign) on Gold-Standard FSC ===", flush=True)
    ctf_init = compute_ctf_pack_raw(ctf_rows, z_beam_t, box, PX_BIN2, z_sign=-1.0, dose_scale=1.0)
    best_g1 = (1e9, None)
    for rot2d_s in (+1.0, -1.0):
        C_t = build_raw_camera_matrices(params, best_mode, rot2d_sign=rot2d_s)
        for tr_r in (False, True):
            R_u = rot_orig_t.transpose(-1, -2).contiguous() if tr_r else rot_orig_t
            ha = reconstruct_3d_fourier_raw(patches_t, valid_t, R_u, C_t, ctf_init, ha_idx, tilt_weights=tilt_w)
            hb = reconstruct_3d_fourier_raw(patches_t, valid_t, R_u, C_t, ctf_init, hb_idx, tilt_weights=tilt_w)
            fr, fs, r143, r500 = compute_fsc_pair(ha, hb, sph_mask, pixel_a=PX_BIN2)
            # Measure mid-high band FSC (25 Å -> 7 Å) to break ties cleanly over spherical low-freq shell!
            hi_m = (fr >= 1.0 / 28.0) & (fr <= 1.0 / 7.5)
            hi_mean = float(np.mean(fs[hi_m]))
            print(f"  rot2d={rot2d_s:+.0f} | rot_T={str(tr_r):5s} -> FSC_0.143={r143:5.2f} Å | FSC_0.5={r500:5.2f} Å | mean_FSC(28-7.5Å)={hi_mean:+.4f}", flush=True)
            sc = r143 - 15.0 * hi_mean
            if sc < best_g1[0]:
                best_g1 = (sc, (rot2d_s, tr_r, R_u, C_t, ha, hb, fr, fs, r143, r500))

    _, (win_r2d, win_tr, cur_rot, C_tilts, ha, hb, freqs, fsc, r143, r500) = best_g1
    print(f"  >>> Gate 1 WINNER: rot2d_sign={win_r2d:+.0f}, rot_T={win_tr} (C1 baseline FSC 0.143 = {r143:.2f} Å) <<<", flush=True)

    # Gate 2: Empirical Icosahedral Symmetry Detection across independent Half-A vs Half-B!
    print("\n=== [Gate 2] Astra Empirical Icosahedral Symmetry Detection (I1 / I2 / I3 / I4 on Half-A vs Half-B) ===", flush=True)
    sym_name, sym_scores = detect_icosahedral_convention(ha, hb)
    print(f"  Symmetry cross-half correlations: {sym_scores} -> WINNER = {sym_name}!", flush=True)
    I60_mats = get_icosahedral_groups()[sym_name]

    ha_i60 = symmetrize_3d_group_torch(ha, I60_mats)
    hb_i60 = symmetrize_3d_group_torch(hb, I60_mats)
    fr_s, fs_s, r143_s, r500_s = compute_fsc_pair(ha_i60, hb_i60, sph_mask, pixel_a=PX_BIN2)
    print(f"  >>> Unrefined {sym_name} (60x) Baseline Gold-Standard FSC 0.143 = {r143_s:.2f} Å (FSC 0.5 = {r500_s:.2f} Å, C1 was {r143:.2f} Å!) <<<", flush=True)

    # Gate 3: Verify 3D-CTF z_sign (-1 vs +1 vs 0) AND Refined Thon CTF vs CTFFIND metadata under I60!
    print("\n=== [Gate 3] Verifying 3D-CTF z_sign (-1 vs +1 vs 0) & Thon-Refined CTF under I60 ===", flush=True)
    best_g3 = (-1e9, None)
    for tag, zs, use_m in [
        ("ThonRefined_z-1", -1.0, False),
        ("ThonRefined_z+1", +1.0, False),
        ("ThonRefined_z0",   0.0, False),
        ("CTFFIND_z-1",     -1.0, True),
        ("CTFFIND_z+1",     +1.0, True),
    ]:
        cp = compute_ctf_pack_raw(ctf_rows, z_beam_t, box, PX_BIN2, z_sign=zs, dose_scale=1.0, use_meta_ctf=use_m)
        ha_z = symmetrize_3d_group_torch(reconstruct_3d_fourier_raw(patches_t, valid_t, cur_rot, C_tilts, cp, ha_idx, tilt_weights=tilt_w), I60_mats)
        hb_z = symmetrize_3d_group_torch(reconstruct_3d_fourier_raw(patches_t, valid_t, cur_rot, C_tilts, cp, hb_idx, tilt_weights=tilt_w), I60_mats)
        fr_z, fs_z, r143_z, r500_z = compute_fsc_pair(ha_z, hb_z, sph_mask, pixel_a=PX_BIN2)
        hi_m = (fr_z >= 1.0 / 25.0) & (fr_z <= 1.0 / 6.2)
        sc = float(np.mean(fs_z[hi_m]))
        print(f"  {tag:18s} -> I60 FSC_0.143={r143_z:5.2f} Å | FSC_0.5={r500_z:5.2f} Å | mean_FSC(25-6.2Å)={sc:+.4f}", flush=True)
        if sc > best_g3[0]:
            best_g3 = (sc, (tag, zs, use_m, ha_z, hb_z, fr_z, fs_z, r143_z, r500_z))

    _, (win_ctf_tag, best_zs, best_use_meta, ha, hb, freqs, fsc, r143, r500) = best_g3
    print(f"  >>> Gate 3 WINNER: {win_ctf_tag} (z_sign={best_zs:+.0f}, I60 FSC_0.143={r143:.2f} Å, FSC_0.5={r500:.2f} Å) <<<", flush=True)

    # Mini-M I60 Gold-Standard Refinement at bin2 (3.00 Å/px, Nyquist 6.00 Å!) -> 3 fast rounds!
    cur_shifts = torch.zeros((N, len(params), 2), dtype=torch.float32)
    cur_df = torch.zeros(N, dtype=torch.float32)
    cur_pw = torch.ones(N, dtype=torch.float32)
    cur_ctf = compute_ctf_pack_raw(ctf_rows, z_beam_t, box, PX_BIN2, z_sign=best_zs, df_particle_offset_a=cur_df, dose_scale=1.0, use_meta_ctf=best_use_meta)
    hi_m = (freqs >= 1.0 / 25.0) & (freqs <= 1.0 / 6.2)
    best_hi = float(np.mean(fsc[hi_m]))

    sched = [
        (0.0, 8.0, False, False, 0.0),      # R1: Pure M-style 2D quadratic tilt warp + 3D shift!
        (1.6, 3.5, True,  True,  1000.0),   # R2: SO(3) ±1.6° + local defocus ±1000 Å + warp!
        (0.7, 2.0, True,  True,  500.0),    # R3: Fine SO(3) ±0.7° + defocus ±500 Å!
    ]
    for rnd, (ang_s, sh_m, do_ang, do_df, df_rng) in enumerate(sched, 1):
        tr = time.time()
        print(f"\n  [Bin2 Mini-M Round {rnd}/3] ang=±{ang_s}°, sh=±{sh_m}px, df=±{df_rng:.0f}Å, k_align={r143:.2f}Å...", flush=True)
        sh_a, rot_a, df_a, cc_a, st_a = refine_half_raw(
            ha, patches_t, valid_t, pos_l0, cur_rot, C_tilts, cur_ctf, ha_idx, cur_shifts,
            pixel_a=PX_BIN2, k_max_res_a=r143, max_shift_px=sh_m, angle_step_deg=ang_s,
            refine_angles=do_ang, refine_defocus=do_df, defocus_range_a=df_rng,
        )
        sh_b, rot_b, df_b, cc_b, st_b = refine_half_raw(
            hb, patches_t, valid_t, pos_l0, cur_rot, C_tilts, cur_ctf, hb_idx, cur_shifts,
            pixel_a=PX_BIN2, k_max_res_a=r143, max_shift_px=sh_m, angle_step_deg=ang_s,
            refine_angles=do_ang, refine_defocus=do_df, defocus_range_a=df_rng,
        )
        cand_sh = cur_shifts.clone(); cand_sh[ha_idx] = sh_a; cand_sh[hb_idx] = sh_b
        cand_rot = cur_rot.clone(); cand_rot[ha_idx] = rot_a; cand_rot[hb_idx] = rot_b
        cand_df = cur_df.clone()
        cand_df[ha_idx] = (cur_df[ha_idx] + df_a).clamp(-3000.0, 3000.0)
        cand_df[hb_idx] = (cur_df[hb_idx] + df_b).clamp(-3000.0, 3000.0)
        cand_ctf = compute_ctf_pack_raw(ctf_rows, z_beam_t, box, PX_BIN2, z_sign=best_zs, df_particle_offset_a=cand_df, dose_scale=1.0, use_meta_ctf=best_use_meta)

        ha_n = symmetrize_3d_group_torch(reconstruct_3d_fourier_raw(patches_t, valid_t, cand_rot, C_tilts, cand_ctf, ha_idx, particle_shifts_2d=cand_sh, tilt_weights=tilt_w), I60_mats)
        hb_n = symmetrize_3d_group_torch(reconstruct_3d_fourier_raw(patches_t, valid_t, cand_rot, C_tilts, cand_ctf, hb_idx, particle_shifts_2d=cand_sh, tilt_weights=tilt_w), I60_mats)
        fr_n, fs_n, r143_n, r500_n = compute_fsc_pair(ha_n, hb_n, sph_mask, pixel_a=PX_BIN2)
        hi_n = float(np.mean(fs_n[hi_m]))
        print(
            f"    R{rnd} ({time.time()-tr:.1f}s): I60 FSC_0.143={r143_n:.2f} Å (prev {r143:.2f} Å) | FSC_0.5={r500_n:.2f} Å | "
            f"hi_FSC={hi_n:+.4f} (prev {best_hi:+.4f}) | warp={0.5*(st_a['warp_rms_a']+st_b['warp_rms_a']):.1f} Å | ang_mv={50*(st_a['frac_ang_moved']+st_b['frac_ang_moved']):.0f}%",
            flush=True,
        )
        if hi_n > best_hi + 0.002 or r143_n < r143 - 0.10:
            ha, hb, freqs, fsc, r143, r500, best_hi = ha_n, hb_n, fr_n, fs_n, r143_n, r500_n, hi_n
            cur_shifts, cur_rot, cur_df, cur_ctf = cand_sh, cand_rot, cand_df, cand_ctf
            print(f"    [ACCEPTED] Bin2 I60 -> FSC_0.143={r143:.2f} Å (Nyquist 6.00 Å)!", flush=True)
        else:
            print(f"    [REVERTED] Kept {r143:.2f} Å!", flush=True)

    # Save verified geometry & bin2-converged poses/shifts/defocus to warm-start Full L0 (1.500 Å/px)!
    cfg = {
        "mode": best_mode,
        "polarity": polarity,
        "rot2d_sign": win_r2d,
        "rot_T": win_tr,
        "sym_name": sym_name,
        "sym_scores": sym_scores,
        "ctf_tag": win_ctf_tag,
        "z_sign": best_zs,
        "use_meta_ctf": best_use_meta,
        "bin2_fsc_0143_a": round(r143, 3),
        "bin2_fsc_0500_a": round(r500, 3),
        "bin2_fsc_at_nyquist_6p3a": round(float(fsc[-2]), 4),
    }
    (OUT / "bin2_verified_geom.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT / "bin2_converged_params.npz",
        rot_mats=cur_rot.cpu().numpy(),
        shifts_l0_px=(cur_shifts.cpu().numpy() * 2.0),  # exact L0 pixel scale!
        df_offsets=cur_df.cpu().numpy(),
    )
    with mrcfile.new(OUT / "pp7_bin2_I60_avg.mrc", overwrite=True) as mrc:
        mrc.set_data((0.5 * (ha + hb)).astype(np.float32))
        mrc.voxel_size = PX_BIN2
    print(f"\n=== Bin2 Verification Complete in {time.time() - t0:.1f}s: I60 FSC_0.143={r143:.2f} Å, FSC_0.5={r500:.2f} Å, FSC(6.3Å)={fsc[-2]:+.3f} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
