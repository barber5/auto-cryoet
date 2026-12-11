#!/usr/bin/env python3
"""
vol2splat.py (v0.4) — Paper-Backed Volumetric 3D Gaussian Splatting for Cryo-ET.

Incorporates three key breakthroughs from recent Cryo-EM / Tomography 3DGS literature:
  1. Cryo-ET Frequency Conditioning & Missing-Wedge Suppression (DenZa-Gaussian / TomoGS):
     - Smooth 3D FFT Butterworth bandpass removes high-frequency shot noise & uneven ice ramps
       while soft-thresholding empty vitreous ice background.
     - Z-weighted 3D Total Variation (TV) loss damps missing-wedge vertical Z-streaks.
  2. VEG Residual-Guided Adaptive Densification & Anisotropy Regularization (PacificVis VEG):
     - Penalizes non-membrane noise needles (s_max / s_min > 2.2) while preserving sleek lipid sheets.
     - Periodically prunes weak background noise splats and respawns them directly at the
       highest 3D reconstruction residual errors |rho - rho_hat| (cristae walls & macromolecules!).
  3. Gradient-Normal + Radiative Density Encoding (R2-Gaussian compatible):
     - Stores exact 3D density-gradient surface normals + boundary strength per splat so Unity's
       R2-Gaussian shader computes view-consistent ray-thickness integration & Beer-Lambert absorption.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mrcfile
import numpy as np
from PIL import Image
from scipy import ndimage
import torch


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXPORT_DIR = ROOT / "exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

UNITY_UNITS_PER_NM = 0.1

CLASS_COLORS = {
    "unassigned": [0.55, 0.78, 0.96],
    "ribosome": [0.98, 0.36, 0.62],
    "cytosolic_ribosome": [0.98, 0.36, 0.62],
    "atp_synthase": [1.00, 0.80, 0.24],
    "apo-ferritin": [0.22, 0.94, 0.78],
    "apoferritin": [0.22, 0.94, 0.78],
    "ferritin_complex": [0.22, 0.94, 0.78],
    "beta-galactosidase": [1.00, 0.74, 0.22],
    "beta-amylase": [0.68, 0.54, 1.00],
    "thyroglobulin": [0.36, 0.88, 0.48],
    "virus-like-particle": [1.00, 0.34, 0.28],
    "virus-like_capsid": [1.00, 0.34, 0.28],
    "lipid_membrane": [0.16, 0.86, 0.98],
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    det = np.linalg.det(R)
    R = R.copy()
    R[det < 0, :, 2] *= -1.0

    N = R.shape[0]
    q = np.zeros((N, 4), dtype=np.float32)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    m0 = tr > 0.0
    s0 = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2.0
    q[m0, 3] = 0.25 * s0
    q[m0, 0] = (R[m0, 2, 1] - R[m0, 1, 2]) / s0
    q[m0, 1] = (R[m0, 0, 2] - R[m0, 2, 0]) / s0
    q[m0, 2] = (R[m0, 1, 0] - R[m0, 0, 1]) / s0

    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s1 = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2.0
    q[m1, 3] = (R[m1, 2, 1] - R[m1, 1, 2]) / s1
    q[m1, 0] = 0.25 * s1
    q[m1, 1] = (R[m1, 0, 1] + R[m1, 1, 0]) / s1
    q[m1, 2] = (R[m1, 0, 2] + R[m1, 2, 0]) / s1

    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    s2 = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2.0
    q[m2, 3] = (R[m2, 0, 2] - R[m2, 2, 0]) / s2
    q[m2, 0] = (R[m2, 0, 1] + R[m2, 1, 0]) / s2
    q[m2, 1] = 0.25 * s2
    q[m2, 2] = (R[m2, 1, 2] + R[m2, 2, 1]) / s2

    m3 = (~m0) & (~m1) & (~m2)
    s3 = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2.0
    q[m3, 3] = (R[m3, 1, 0] - R[m3, 0, 1]) / s3
    q[m3, 0] = (R[m3, 0, 2] + R[m3, 2, 0]) / s3
    q[m3, 1] = (R[m3, 1, 2] + R[m3, 2, 1]) / s3
    q[m3, 2] = 0.25 * s3

    norms = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return (q / norms).astype(np.float32)


def detect_pick_units(picks_by_class: Dict[str, List[Dict[str, Any]]], vol_shape_zyx: Tuple[int, int, int]) -> str:
    Z, Y, X = vol_shape_zyx
    max_x = max_y = max_z = 0.0
    for pts in picks_by_class.values():
        for p in pts:
            max_x = max(max_x, float(p["x"]))
            max_y = max(max_y, float(p["y"]))
            max_z = max(max_z, float(p["z"]))
    return "angstrom" if (max_x > X * 1.5 or max_y > Y * 1.5 or max_z > Z * 1.5) else "voxel"


def picks_to_voxels(
    picks_by_class: Dict[str, List[Dict[str, Any]]],
    vol_shape_zyx: Tuple[int, int, int],
    voxel_spacing_a: float,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], str]:
    units = detect_pick_units(picks_by_class, vol_shape_zyx)
    scale = (1.0 / voxel_spacing_a) if units == "angstrom" else 1.0
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cname, pts in picks_by_class.items():
        if not pts:
            continue
        coords = np.array([[p["x"] * scale, p["y"] * scale, p["z"] * scale] for p in pts], dtype=np.float32)
        quats = np.zeros((len(pts), 4), dtype=np.float32)
        quats[:, 3] = 1.0
        for i, p in enumerate(pts):
            if "rot" in p and isinstance(p["rot"], list) and len(p["rot"]) == 3:
                try:
                    R = np.array(p["rot"], dtype=np.float32).reshape(1, 3, 3)
                    quats[i] = rotmat_to_quat_xyzw(R)[0]
                except Exception:
                    pass
        out[cname] = (coords, quats)
    return out, units


def select_richest_crop(
    vol_shape_zyx: Tuple[int, int, int],
    picks_vox: Dict[str, Tuple[np.ndarray, np.ndarray]],
    crop_zyx: Tuple[int, int, int],
    mem_mask: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int, int, int]:
    Z, Y, X = vol_shape_zyx
    cz, cy, cx = min(crop_zyx[0], Z), min(crop_zyx[1], Y), min(crop_zyx[2], X)

    all_pts, all_cls = [], []
    for ci, (_, (pts, _)) in enumerate(picks_vox.items()):
        if len(pts) > 0:
            all_pts.append(pts)
            all_cls.append(np.full(len(pts), ci, dtype=np.int32))

    if not all_pts:
        z0, y0, x0 = (Z - cz) // 2, (Y - cy) // 2, (X - cx) // 2
        return z0, z0 + cz, y0, y0 + cy, x0, x0 + cx

    pts_xyz = np.concatenate(all_pts, axis=0)
    cls_arr = np.concatenate(all_cls, axis=0)
    best_score = -1.0
    best_origin = ((Z - cz) // 2, (Y - cy) // 2, (X - cx) // 2)

    z_steps = np.linspace(0, max(0, Z - cz), num=min(6, max(1, Z - cz + 1)), dtype=int)
    y_steps = np.linspace(0, max(0, Y - cy), num=min(9, max(1, Y - cy + 1)), dtype=int)
    x_steps = np.linspace(0, max(0, X - cx), num=min(9, max(1, X - cx + 1)), dtype=int)

    margin = 10.0
    for z0 in z_steps:
        for y0 in y_steps:
            for x0 in x_steps:
                inside = (
                    (pts_xyz[:, 0] >= x0 + margin) & (pts_xyz[:, 0] <= x0 + cx - margin) &
                    (pts_xyz[:, 1] >= y0 + margin) & (pts_xyz[:, 1] <= y0 + cy - margin) &
                    (pts_xyz[:, 2] >= z0 + 4) & (pts_xyz[:, 2] <= z0 + cz - 4)
                )
                count = int(inside.sum())
                if count == 0:
                    continue
                n_classes = int(len(np.unique(cls_arr[inside])))
                mem_bonus = 0.0
                if mem_mask is not None:
                    sub_m = mem_mask[z0:z0 + cz:4, y0:y0 + cy:4, x0:x0 + cx:4]
                    mem_bonus = 40.0 * min(float((sub_m > 0).mean()), 0.15)
                score = min(count, 85) + 12.0 * n_classes + mem_bonus
                if score > best_score:
                    best_score = score
                    best_origin = (int(z0), int(y0), int(x0))

    z0, y0, x0 = best_origin
    return z0, z0 + cz, y0, y0 + cy, x0, x0 + cx


def cryo_fft_bandpass(vol: np.ndarray, low_cut: float = 0.012, high_cut: float = 0.28, order: int = 3) -> np.ndarray:
    """
    3D FFT Butterworth bandpass filter tailored to Cryo-ET:
      - Removes uneven low-frequency ice-thickness gradient (< low_cut cycles/voxel)
      - Suppresses high-frequency electron shot noise (> high_cut cycles/voxel)
      - Slightly tighter Z-cutoff to damp missing-wedge Z-streak noise!
    """
    Z, Y, X = vol.shape
    fz = np.fft.fftfreq(Z)[:, None, None]
    fy = np.fft.fftfreq(Y)[None, :, None]
    fx = np.fft.rfftfreq(X)[None, None, :]

    # Slight Z-anisotropy penalty in frequency space to attenuate missing-wedge streak artifacts
    r2_low = fx * fx + fy * fy + fz * fz
    r2_high = fx * fx + fy * fy + (1.20 * fz) ** 2

    lp = 1.0 / (1.0 + np.power(r2_high / (high_cut * high_cut + 1e-12), order))
    hp = 1.0 - np.exp(-r2_low / (2.0 * low_cut * low_cut + 1e-12))
    filt = (lp * (0.25 + 0.75 * hp)).astype(np.float32)

    spec = np.fft.rfftn(vol)
    filtered = np.fft.irfftn(spec * filt, s=vol.shape).astype(np.float32)
    return filtered


def detect_polarity_and_normalize(
    subvol: np.ndarray,
    crop_picks: Dict[str, Tuple[np.ndarray, np.ndarray]],
    mem_sub: Optional[np.ndarray] = None,
    force_invert: Optional[bool] = None,
) -> Tuple[np.ndarray, bool]:
    t0 = time.time()
    vol = subvol.astype(np.float32)
    vol_z = (vol - float(vol.mean())) / (float(vol.std()) + 1e-8)

    if force_invert is not None:
        inverted = force_invert
    else:
        samples = []
        Z, Y, X = vol_z.shape
        for pts, _ in crop_picks.values():
            for px, py, pz in pts:
                ix, iy, iz = int(round(px)), int(round(py)), int(round(pz))
                if 2 <= ix < X - 2 and 2 <= iy < Y - 2 and 2 <= iz < Z - 2:
                    samples.append(float(vol_z[iz - 2 : iz + 3, iy - 2 : iy + 3, ix - 2 : ix + 3].mean()))
        if samples:
            mean_at_particles = float(np.mean(samples))
            inverted = mean_at_particles < 0.0
            print(f"  [polarity] Mean z-score at {len(samples)} GT particles = {mean_at_particles:+.3f} -> invert={inverted}")
        else:
            q01, q99 = np.percentile(vol_z, [1, 99])
            inverted = abs(q01) > abs(q99)

    if inverted:
        vol_z = -vol_z

    # Paper-backed 3D FFT Cryo-ET bandpass conditioning (eliminates shot noise & ice-ramp artifacts!)
    vol_bp = cryo_fft_bandpass(vol_z, low_cut=0.012, high_cut=0.26, order=3)
    print(f"  [fft] Applied 3D Butterworth Cryo-ET bandpass + missing-wedge damping in {time.time() - t0:.2f}s")

    bg = float(np.median(vol_bp))
    mad = float(np.median(np.abs(vol_bp - bg))) * 1.4826 + 1e-6
    z_clean = (vol_bp - bg) / mad

    # Soft-threshold background ice noise below 1.45 MAD so empty vitreous ice stays clean zero
    pos = np.clip(z_clean - 1.45, 0.0, None)
    hi = float(np.percentile(pos[pos > 0], 99.6)) if np.any(pos > 0) else 1.0
    norm = np.clip(pos / max(hi, 1e-5), 0.0, 1.0).astype(np.float32)

    # Suppress tiny isolated 3D shot-noise flecks (< 18 connected voxels) while preserving every macromolecule
    norm, n_pruned_cc = suppress_isolated_ice_confetti(norm, min_voxels=18, density_thr=0.12, peak_keep=0.55)
    print(f"  [denoise] Suppressed {n_pruned_cc:,} isolated vitreous-ice shot-noise flecks (<18 vox)")

    if mem_sub is not None and np.any(mem_sub > 0):
        mem_smooth = ndimage.gaussian_filter((mem_sub > 0).astype(np.float32), sigma=1.05)
        norm = np.clip(np.maximum(norm, mem_smooth * 0.80), 0.0, 1.0).astype(np.float32)
        print(f"  [membrain] Reinforced real MemBrain membrane sheets ({int((mem_sub > 0).sum()):,} voxels)")

    return norm, inverted


def suppress_isolated_ice_confetti(
    norm_vol: np.ndarray,
    min_voxels: int = 18,
    density_thr: float = 0.12,
    peak_keep: float = 0.55,
) -> Tuple[np.ndarray, int]:
    """
    Remove isolated tiny 3D vitreous-ice shot-noise speckles without touching real macromolecules
    (even a small 7-8 nm protein spans >= 60-150 voxels; 1-17 voxel flecks are pure shot noise).
    """
    fg = norm_vol >= density_thr
    if not np.any(fg):
        return norm_vol, 0
    labeled, n_feat = ndimage.label(fg)
    if n_feat == 0:
        return norm_vol, 0

    sizes = np.bincount(labeled.ravel())
    max_per_cc = ndimage.maximum(norm_vol, labeled, index=np.arange(1, n_feat + 1))
    small_mask = np.zeros(n_feat + 1, dtype=bool)
    small_mask[1:] = (sizes[1:] < min_voxels) & (max_per_cc < peak_keep)
    n_pruned = int(small_mask.sum())
    if n_pruned == 0:
        return norm_vol, 0

    kill_vox = small_mask[labeled]
    cleaned = norm_vol.copy()
    cleaned[kill_vox] *= 0.15
    # Also gently zero isolated sub-threshold haze far from surviving structures
    surv = (labeled > 0) & (~kill_vox)
    if np.any(surv):
        near_surv = ndimage.binary_dilation(surv, iterations=2)
        cleaned[(~near_surv) & (cleaned < density_thr)] = 0.0
    return cleaned.astype(np.float32), n_pruned


def compute_volumetric_ao_and_coherence(
    norm_vol: np.ndarray,
    fields: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Compute ChimeraX-grade per-voxel 3D Volumetric Ambient Occlusion (directional outward-hemisphere
    + multi-scale cavity), DoG ridge/cavity curvature, and 3D local structural coherence.
    """
    t0 = time.time()
    Z, Y, X = norm_vol.shape
    occ = np.clip(norm_vol / 0.34, 0.0, 1.0).astype(np.float32)

    b_loc = ndimage.gaussian_filter(occ, sigma=1.6)
    b_near = ndimage.gaussian_filter(occ, sigma=2.5)
    b_mid = ndimage.gaussian_filter(occ, sigma=5.8)
    b_far = ndimage.gaussian_filter(occ, sigma=12.5)

    # Directional outward-hemisphere sampling along each voxel's outward surface normal (-grad)
    gz, gy, gx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    nx, ny, nz = fields["nx_vol"], fields["ny_vol"], fields["nz_vol"]

    def sample_shifted(vol_b: np.ndarray, step: float) -> np.ndarray:
        sx = np.clip(np.round(gx + nx * step).astype(np.int32), 0, X - 1)
        sy = np.clip(np.round(gy + ny * step).astype(np.int32), 0, Y - 1)
        sz = np.clip(np.round(gz + nz * step).astype(np.int32), 0, Z - 1)
        return vol_b[sz, sy, sx]

    dir_occ = (
        0.46 * sample_shifted(b_near, 2.2)
        + 0.34 * sample_shifted(b_mid, 5.0)
        + 0.20 * sample_shifted(b_far, 10.0)
    )
    iso_occ = 0.45 * b_near + 0.35 * b_mid + 0.20 * b_far
    raw_occ = 0.72 * dir_occ + 0.28 * iso_occ

    # Normalize AO cleanly across foreground voxels so crevices darken richly while outer ridges stay sunlit
    fg = norm_vol > 0.14
    if np.any(fg):
        o_lo = float(np.percentile(raw_occ[fg], 3.0))
        o_hi = float(np.percentile(raw_occ[fg], 96.5))
        occ_norm = np.clip((raw_occ - o_lo) / max(o_hi - o_lo, 1e-5), 0.0, 1.0)
    else:
        occ_norm = np.clip(raw_occ, 0.0, 1.0)
    ao_vol = np.clip(1.0 - 0.90 * np.power(occ_norm, 0.88), 0.08, 1.0).astype(np.float32)

    # Multi-scale Difference-of-Gaussians ridge (+1) vs pocket (-1) curvature prominence
    dog = ndimage.gaussian_filter(norm_vol, sigma=0.9) - ndimage.gaussian_filter(norm_vol, sigma=3.0)
    if np.any(fg):
        dog_scale = float(np.percentile(np.abs(dog[fg]), 97.5)) + 1e-6
    else:
        dog_scale = 1.0
    curvature_vol = np.clip(dog / dog_scale, -1.0, 1.0).astype(np.float32)

    # 3D Local Structural Coherence: tight-threshold CC (prevents noise percolation!) + sustained 3D support
    b_sust = ndimage.gaussian_filter(occ, sigma=2.1)
    cc_fg = norm_vol >= 0.25
    labeled, n_feat = ndimage.label(cc_fg)
    if n_feat > 0:
        sizes = np.bincount(labeled.ravel()).astype(np.float32)
        sizes[0] = 0.0
        cc_size_vol = sizes[labeled]
        cc_support = np.clip(np.log1p(cc_size_vol) / math.log1p(55.0), 0.0, 1.0)
    else:
        cc_support = np.zeros_like(norm_vol, dtype=np.float32)
    sust_support = np.clip(b_sust / 0.24, 0.0, 1.0)
    loc_support = np.clip(b_loc / 0.30, 0.0, 1.0)
    coherence_vol = np.clip(0.45 * cc_support + 0.38 * sust_support + 0.17 * loc_support, 0.0, 1.0).astype(np.float32)

    print(
        f"  [ao+coherence] Computed 3D directional AO (mean fg={float(ao_vol[fg].mean()) if np.any(fg) else 1.0:.2f}), "
        f"curvature & coherence in {time.time() - t0:.2f}s"
    )
    return {
        "ao_vol": ao_vol,
        "coherence_vol": coherence_vol,
        "curvature_vol": curvature_vol,
    }


def compute_structure_tensor_fields(norm_vol: np.ndarray, normal_sigma: float = 1.65) -> Dict[str, np.ndarray]:
    field_n = ndimage.gaussian_filter(norm_vol, sigma=normal_sigma)
    gz, gy, gx = np.gradient(field_n)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-7
    nx_vol = (-gx / gmag).astype(np.float32)
    ny_vol = (-gy / gmag).astype(np.float32)
    nz_vol = (-gz / gmag).astype(np.float32)
    fg = norm_vol > 0.12
    gmag_hi = float(np.percentile(gmag[fg], 98.5)) if np.any(fg) else 1.0
    gmag_norm = np.clip(gmag / max(gmag_hi, 1e-6), 0.0, 1.0).astype(np.float32)

    sigma_t = 1.8
    return {
        "nx_vol": nx_vol, "ny_vol": ny_vol, "nz_vol": nz_vol, "gmag_norm": gmag_norm,
        "jxx": ndimage.gaussian_filter(gx * gx, sigma=sigma_t),
        "jyy": ndimage.gaussian_filter(gy * gy, sigma=sigma_t),
        "jzz": ndimage.gaussian_filter(gz * gz, sigma=sigma_t),
        "jxy": ndimage.gaussian_filter(gx * gy, sigma=sigma_t),
        "jxz": ndimage.gaussian_filter(gx * gz, sigma=sigma_t),
        "jyz": ndimage.gaussian_filter(gy * gz, sigma=sigma_t),
    }


def tensor_attributes_at(fields: Dict[str, np.ndarray], iz: np.ndarray, iy: np.ndarray, ix: np.ndarray):
    n = len(iz)
    T = np.empty((n, 3, 3), dtype=np.float32)
    T[:, 0, 0] = fields["jxx"][iz, iy, ix]
    T[:, 1, 1] = fields["jyy"][iz, iy, ix]
    T[:, 2, 2] = fields["jzz"][iz, iy, ix]
    T[:, 0, 1] = T[:, 1, 0] = fields["jxy"][iz, iy, ix]
    T[:, 0, 2] = T[:, 2, 0] = fields["jxz"][iz, iy, ix]
    T[:, 1, 2] = T[:, 2, 1] = fields["jyz"][iz, iy, ix]

    evals, evecs = np.linalg.eigh(T)
    evals = np.maximum(evals, 1e-8)
    mu1, mu2, mu3 = evals[:, 2], evals[:, 1], evals[:, 0]
    R = evecs[:, :, ::-1]

    denom = mu1 + 1e-7
    planarity = np.clip((mu1 - mu2) / denom, 0.0, 1.0).astype(np.float32)
    linearity = np.clip((mu2 - mu3) / denom, 0.0, 1.0).astype(np.float32)
    sphericity = np.clip(mu3 / denom, 0.0, 1.0).astype(np.float32)

    # Keep non-membrane splats softly isotropic (prevents rice-grain noise needles!), allow planar membranes to flatten
    aniso_damp = 0.35 - 0.25 * planarity[:, None]
    inv_sqrt = 1.0 / np.sqrt(np.stack([mu1, mu2, mu3], axis=1) + aniso_damp * mu1[:, None])
    gmean = np.cbrt(inv_sqrt[:, 0] * inv_sqrt[:, 1] * inv_sqrt[:, 2])[:, None]
    scales = np.clip(1.08 * (inv_sqrt / (gmean + 1e-8)), 0.52, 2.35).astype(np.float32)
    quats = rotmat_to_quat_xyzw(R)
    return scales, quats, planarity, linearity, sphericity


def initialize_structure_tensor_gaussians(
    norm_vol: np.ndarray,
    fields: Dict[str, np.ndarray],
    num_splats: int,
    density_threshold: float,
    mem_sub: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    t0 = time.time()
    mask = norm_vol >= density_threshold
    cand_z, cand_y, cand_x = np.nonzero(mask)
    cand_val = norm_vol[cand_z, cand_y, cand_x]
    n_cand = len(cand_val)
    print(f"  [init] {n_cand:,} clean foreground voxels above {density_threshold:.3f}")

    rng = np.random.default_rng(seed)
    n_pick = min(num_splats, n_cand)

    cand_g = fields["gmag_norm"][cand_z, cand_y, cand_x]
    weights = np.power(cand_val, 1.8) * (0.40 + 0.90 * cand_g)
    if mem_sub is not None:
        is_mem = (mem_sub[cand_z, cand_y, cand_x] > 0).astype(np.float32)
        weights = weights * (1.0 + 1.6 * is_mem)
    weights = weights.astype(np.float64)
    weights /= weights.sum()
    chosen = rng.choice(n_cand, size=n_pick, replace=False, p=weights)

    iz, iy, ix = cand_z[chosen], cand_y[chosen], cand_x[chosen]
    scales, quats, planarity, linearity, sphericity = tensor_attributes_at(fields, iz, iy, ix)
    pos_vox = np.stack([ix, iy, iz], axis=1).astype(np.float32) + rng.uniform(-0.25, 0.25, size=(n_pick, 3)).astype(np.float32)

    print(f"  [init] Built {n_pick:,} noise-regularized Gaussians in {time.time() - t0:.2f}s")
    return {
        "pos_vox": pos_vox,
        "scales_vox": scales,
        "quats_xyzw": quats,
        "amp": cand_val[chosen].astype(np.float32),
        "planarity": planarity,
        "linearity": linearity,
        "sphericity": sphericity,
    }


def quat_xyzw_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-8)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def optimize_volumetric_gaussians_v4(
    norm_vol: np.ndarray,
    fields: Dict[str, np.ndarray],
    init: Dict[str, np.ndarray],
    steps: int = 100,
    lr: float = 0.032,
    kernel_radius: int = 2,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    VEG + DenZa-Gaussian inspired volumetric optimization:
      - Weighted foreground + MSE reconstruction loss
      - Z-weighted 3D Total Variation (TV) missing-wedge streak regularizer
      - Non-membrane anisotropy needle regularizer
      - Residual-guided adaptive prune & respawn at steps 30 and 60!
    """
    device = pick_device()
    Z, Y, X = norm_vol.shape
    N = init["pos_vox"].shape[0]
    print(f"  [opt-v4] Optimizing {N:,} 3D Gaussians on {device} for {steps} steps (VEG adaptive prune/respawn + TV + aniso reg)...")

    target = torch.from_numpy(norm_vol).to(device)
    target_flat = target.reshape(-1)
    fg_mask = target_flat > 0.10

    pos = torch.nn.Parameter(torch.from_numpy(init["pos_vox"]).to(device))
    log_scale = torch.nn.Parameter(torch.log(torch.from_numpy(init["scales_vox"]).to(device)))
    quat = torch.nn.Parameter(torch.from_numpy(init["quats_xyzw"]).to(device))
    raw_amp = torch.nn.Parameter(torch.logit(torch.clamp(torch.from_numpy(init["amp"] * 0.42), 1e-3, 0.999)).to(device))
    planarity_t = torch.from_numpy(init["planarity"]).to(device)

    offs_1d = torch.arange(-kernel_radius, kernel_radius + 1, device=device, dtype=torch.long)
    oz, oy, ox = torch.meshgrid(offs_1d, offs_1d, offs_1d, indexing="ij")
    offsets = torch.stack([ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)], dim=-1)

    def make_optimizer():
        return torch.optim.Adam(
            [
                {"params": [pos], "lr": lr * 0.60},
                {"params": [log_scale], "lr": lr * 0.80},
                {"params": [quat], "lr": lr * 0.45},
                {"params": [raw_amp], "lr": lr * 2.2},
            ]
        )

    opt = make_optimizer()
    rng = np.random.default_rng(123)

    def render_volume() -> torch.Tensor:
        p_clamped = torch.stack(
            [pos[:, 0].clamp(0.5, X - 1.5), pos[:, 1].clamp(0.5, Y - 1.5), pos[:, 2].clamp(0.5, Z - 1.5)],
            dim=-1,
        )
        scales = torch.exp(log_scale).clamp(0.48, 2.45)
        amp = torch.sigmoid(raw_amp) * 1.35
        R = quat_xyzw_to_rotmat_torch(quat)

        pred_flat = torch.zeros(Z * Y * X, device=device, dtype=torch.float32)
        chunk = 16384
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            pc, sc, ac, Rc = p_clamped[s:e], scales[s:e], amp[s:e], R[s:e]
            base = torch.round(pc).long()
            coords = base[:, None, :] + offsets[None, :, :]
            valid = (
                (coords[:, :, 0] >= 0) & (coords[:, :, 0] < X) &
                (coords[:, :, 1] >= 0) & (coords[:, :, 1] < Y) &
                (coords[:, :, 2] >= 0) & (coords[:, :, 2] < Z)
            )
            cx = coords[:, :, 0].clamp(0, X - 1)
            cy = coords[:, :, 1].clamp(0, Y - 1)
            cz = coords[:, :, 2].clamp(0, Z - 1)
            flat_idx = (cz * (Y * X) + cy * X + cx).reshape(-1)
            delta = coords.float() - pc[:, None, :]
            d_local = torch.einsum("cji,ckj->cki", Rc, delta)
            maha = ((d_local / sc[:, None, :]) ** 2).sum(dim=-1)
            vals = (ac[:, None] * torch.exp(-0.5 * maha) * valid.float()).reshape(-1)
            pred_flat.index_add_(0, flat_idx, vals)
        return pred_flat

    t0 = time.time()
    with torch.no_grad():
        init_pred = render_volume()
        init_mse = float(torch.mean((init_pred - target_flat) ** 2).item())
        init_psnr = -10.0 * math.log10(max(init_mse, 1e-10))

    densify_steps = {30, 60}
    total_respawned = 0

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        pred_flat = render_volume()
        diff = pred_flat - target_flat
        loss_mse = torch.mean(diff * diff)
        loss_fg = torch.mean((diff[fg_mask]) ** 2) if fg_mask.any() else loss_mse

        # VEG Anisotropy Regularizer: stop non-membrane splats from becoming spiky rice-grain needles!
        sc_cur = torch.exp(log_scale).clamp(0.48, 2.45)
        s_max = sc_cur.max(dim=-1).values
        s_min = sc_cur.min(dim=-1).values
        ratio = s_max / (s_min + 1e-5)
        loss_aniso = torch.mean((1.0 - planarity_t) * torch.relu(ratio - 2.1) ** 2)

        # DenZa/TomoGS Z-weighted 3D Total Variation smoothness loss (damps missing-wedge Z-streaks!)
        pred_3d = pred_flat.reshape(Z, Y, X)
        tv_x = torch.mean(torch.abs(pred_3d[:, :, 1:] - pred_3d[:, :, :-1]))
        tv_y = torch.mean(torch.abs(pred_3d[:, 1:, :] - pred_3d[:, :-1, :]))
        tv_z = torch.mean(torch.abs(pred_3d[1:, :, :] - pred_3d[:-1, :, :]))
        loss_tv = (tv_x + tv_y + 1.35 * tv_z) / 3.35

        loss = 0.58 * loss_mse + 0.42 * loss_fg + 0.0008 * loss_aniso + 0.0025 * loss_tv
        loss.backward()
        opt.step()

        # VEG Residual-Guided Adaptive Prune & Respawn!
        if step in densify_steps:
            with torch.no_grad():
                amp_cur = torch.sigmoid(raw_amp) * 1.35
                # Identify weakest ~14% splats (mostly redundant or empty-ice noise splats)
                k_prune = max(500, int(N * 0.14))
                prune_idx = torch.topk(amp_cur, k=k_prune, largest=False).indices.cpu().numpy()

                # Compute positive 3D under-reconstruction residual: where real bio signal is missing!
                resid = torch.clamp(target_flat - pred_flat, min=0.0).reshape(Z, Y, X).cpu().numpy()
                r_mask = resid > 0.06
                rz, ry, rx = np.nonzero(r_mask)
                if len(rz) >= k_prune:
                    r_w = np.power(resid[rz, ry, rx], 2.0).astype(np.float64)
                    r_w /= r_w.sum()
                    pick = rng.choice(len(rz), size=k_prune, replace=False, p=r_w)
                    niz, niy, nix = rz[pick], ry[pick], rx[pick]
                    n_scales, n_quats, n_plan, _, _ = tensor_attributes_at(fields, niz, niy, nix)
                    n_pos = np.stack([nix, niy, niz], axis=1).astype(np.float32) + rng.uniform(-0.2, 0.2, size=(k_prune, 3)).astype(np.float32)
                    n_amp = np.clip(resid[niz, niy, nix] * 0.65, 0.08, 0.85).astype(np.float32)

                    idx_t = torch.from_numpy(prune_idx).to(device)
                    pos.data[idx_t] = torch.from_numpy(n_pos).to(device)
                    log_scale.data[idx_t] = torch.log(torch.from_numpy(n_scales * 0.90).to(device))
                    quat.data[idx_t] = torch.from_numpy(n_quats).to(device)
                    raw_amp.data[idx_t] = torch.logit(torch.clamp(torch.from_numpy(n_amp / 1.35), 1e-3, 0.999)).to(device)
                    planarity_t[idx_t] = torch.from_numpy(n_plan).to(device)

                    # Fresh optimizer state after structural densification
                    opt = make_optimizer()
                    total_respawned += k_prune
                    print(f"    [VEG densify @ step {step}] Pruned & respawned {k_prune:,} splats onto peak 3D residual surfaces!")

        if step == 1 or step % 25 == 0 or step == steps:
            mse_val = float(loss_mse.item())
            psnr_val = -10.0 * math.log10(max(mse_val, 1e-10))
            print(f"    step {step:3d}/{steps} | MSE={mse_val:.5f} | PSNR={psnr_val:.2f} dB | {time.time() - t0:.1f}s")

    with torch.no_grad():
        final_pred = render_volume()
        final_mse = float(torch.mean((final_pred - target_flat) ** 2).item())
        final_psnr = -10.0 * math.log10(max(final_mse, 1e-10))
        vx = final_pred - final_pred.mean()
        vy = target_flat - target_flat.mean()
        corr = float((torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx * vx) * torch.sum(vy * vy)) + 1e-8)).item())

        final_pos = torch.stack(
            [pos[:, 0].clamp(0.5, X - 1.5), pos[:, 1].clamp(0.5, Y - 1.5), pos[:, 2].clamp(0.5, Z - 1.5)],
            dim=-1,
        ).cpu().numpy().astype(np.float32)
        final_scales = torch.exp(log_scale).clamp(0.48, 2.45).cpu().numpy().astype(np.float32)
        final_quats = (quat / (torch.linalg.norm(quat, dim=-1, keepdim=True) + 1e-8)).cpu().numpy().astype(np.float32)
        final_amp = (torch.sigmoid(raw_amp) * 1.35).cpu().numpy().astype(np.float32)

    # Sample volumetric AO, structural coherence, and curvature so we can prune isolated background confetti!
    ao_fields = compute_volumetric_ao_and_coherence(norm_vol, fields)
    ix_all = np.clip(np.round(final_pos[:, 0]).astype(int), 0, X - 1)
    iy_all = np.clip(np.round(final_pos[:, 1]).astype(int), 0, Y - 1)
    iz_all = np.clip(np.round(final_pos[:, 2]).astype(int), 0, Z - 1)
    coh_all = ao_fields["coherence_vol"][iz_all, iy_all, ix_all].astype(np.float32)

    # Prune dead/weak or isolated low-coherence vitreous-ice confetti splats
    keep = (final_amp >= 0.070) & ((coh_all >= 0.28) | (final_amp >= 0.34))
    n_kept = int(keep.sum())
    print(f"  [opt-v4] Done in {time.time() - t0:.1f}s | Kept {n_kept:,}/{N:,} coherent splats | PSNR {init_psnr:.2f} -> {final_psnr:.2f} dB | r={corr:.4f}")

    # Re-sample fresh morphology, density, 3D gradient normals, AO, coherence & curvature at exact converged positions!
    ix = ix_all[keep]
    iy = iy_all[keep]
    iz = iz_all[keep]
    _, _, final_plan, final_lin, final_sph = tensor_attributes_at(fields, iz, iy, ix)
    scalar_density = norm_vol[iz, iy, ix].astype(np.float32)
    normals = np.stack([fields["nx_vol"][iz, iy, ix], fields["ny_vol"][iz, iy, ix], fields["nz_vol"][iz, iy, ix]], axis=1).astype(np.float32)
    grad_mag = fields["gmag_norm"][iz, iy, ix].astype(np.float32)
    ao_vals = ao_fields["ao_vol"][iz, iy, ix].astype(np.float32)
    coherence_vals = coh_all[keep]
    curvature_vals = ao_fields["curvature_vol"][iz, iy, ix].astype(np.float32)

    out = {
        "pos_vox": final_pos[keep],
        "scales_vox": final_scales[keep],
        "quats_xyzw": final_quats[keep],
        "amp": np.clip(final_amp[keep], 0.0, 1.0),
        "scalar_density": scalar_density,
        "planarity": final_plan,
        "linearity": final_lin,
        "sphericity": final_sph,
        "normals": normals,
        "grad_mag": grad_mag,
        "ao": ao_vals,
        "coherence": coherence_vals,
        "curvature": curvature_vals,
    }
    metrics = {
        "init_psnr_db": round(init_psnr, 3),
        "final_psnr_db": round(final_psnr, 3),
        "final_mse": round(final_mse, 6),
        "pearson_r": round(corr, 4),
        "num_splats": n_kept,
        "respawned_splats": total_respawned,
        "device": str(device),
    }
    return out, metrics


def assign_classes(pos_vox, crop_picks, voxel_spacing_a, mem_sub=None):
    N = pos_vox.shape[0]
    class_ids = np.zeros(N, dtype=np.int32)
    class_table: List[Dict[str, object]] = [
        {"id": 0, "name": "unassigned", "color": CLASS_COLORS["unassigned"], "radius_nm": 0.0}
    ]
    mem_class_id = 0
    if mem_sub is not None and np.any(mem_sub > 0):
        Z, Y, X = mem_sub.shape
        ix = np.clip(np.round(pos_vox[:, 0]).astype(int), 0, X - 1)
        iy = np.clip(np.round(pos_vox[:, 1]).astype(int), 0, Y - 1)
        iz = np.clip(np.round(pos_vox[:, 2]).astype(int), 0, Z - 1)
        mem_class_id = 7
        class_ids[mem_sub[iz, iy, ix] > 0] = mem_class_id

    radii_nm = {
        "ribosome": 15.0, "cytosolic_ribosome": 15.0, "atp_synthase": 12.0,
        "virus-like-particle": 16.0, "virus-like_capsid": 16.0,
        "thyroglobulin": 12.0, "beta-galactosidase": 9.0, "beta-amylase": 6.5,
        "apo-ferritin": 6.5, "apoferritin": 6.5, "ferritin_complex": 6.5,
    }
    nm_per_vox = voxel_spacing_a * 0.1
    best_dist = np.full(N, 1e9, dtype=np.float32)

    for cid, (cname, (pts, _)) in enumerate(crop_picks.items(), start=1):
        key = cname.lower().replace(" ", "_")
        col = CLASS_COLORS.get(key, [0.95, 0.80, 0.30])
        r_nm = radii_nm.get(key, 10.0)
        r_vox = r_nm / nm_per_vox
        class_table.append({"id": cid, "name": cname, "color": col, "radius_nm": r_nm})
        for px, py, pz in pts:
            d2 = (pos_vox[:, 0] - px) ** 2 + (pos_vox[:, 1] - py) ** 2 + (pos_vox[:, 2] - pz) ** 2
            hit = (d2 <= r_vox * r_vox) & (d2 < best_dist)
            class_ids[hit] = cid
            best_dist[hit] = d2[hit]

    if mem_class_id > 0:
        class_table.append({"id": mem_class_id, "name": "lipid_membrane", "color": CLASS_COLORS["lipid_membrane"], "radius_nm": 5.0})
    return class_ids, class_table


def export_scientific_binary_v2(
    dest,
    pos_unity,
    scales_unity,
    quats_xyzw,
    amp,
    scalar_density,
    planarity,
    linearity,
    sphericity,
    class_ids,
    normals,
    grad_mag,
    ao=None,
    coherence=None,
    curvature=None,
):
    N = pos_unity.shape[0]
    buf = np.zeros((N, 24), dtype=np.float32)
    buf[:, 0:3] = pos_unity
    buf[:, 3] = amp
    buf[:, 4:7] = scales_unity
    buf[:, 7] = scalar_density
    buf[:, 8:12] = quats_xyzw
    buf[:, 12] = planarity
    buf[:, 13] = linearity
    buf[:, 14] = sphericity
    buf[:, 15] = class_ids.astype(np.float32)
    buf[:, 16:19] = normals
    buf[:, 19] = grad_mag
    buf[:, 20] = np.ones(N, dtype=np.float32) if ao is None else ao
    buf[:, 21] = np.ones(N, dtype=np.float32) if coherence is None else coherence
    buf[:, 22] = np.zeros(N, dtype=np.float32) if curvature is None else curvature
    buf[:, 23] = 0.0
    with open(dest, "wb") as f:
        f.write(buf.tobytes())
    print(f"  [export] Scientific v0.7 Splat Buffer (96B/splat, AO+Coherence) -> {dest.name} ({dest.stat().st_size / 1e6:.2f} MB, {N:,} splats)")


def export_standard_ply(dest, pos_unity, scales_unity, quats_xyzw, density, planarity, linearity, sphericity):
    N = pos_unity.shape[0]
    C0 = 0.28209479177387814
    r = np.clip(0.18 * planarity + 0.98 * linearity + 0.95 * sphericity, 0.05, 1.0)
    g = np.clip(0.88 * planarity + 0.78 * linearity + 0.32 * sphericity, 0.05, 1.0)
    b = np.clip(0.98 * planarity + 0.22 * linearity + 0.65 * sphericity, 0.05, 1.0)
    bright = 0.35 + 0.65 * density
    rgb = np.stack([r * bright, g * bright, b * bright], axis=1)
    f_dc = (rgb - 0.5) / C0
    opac = np.clip(density * 0.75 + 0.05, 0.01, 0.99)
    logit_opac = np.log(opac / (1.0 - opac))
    log_scales = np.log(np.maximum(scales_unity, 1e-4))
    rot_wxyz = np.stack([quats_xyzw[:, 3], quats_xyzw[:, 0], quats_xyzw[:, 1], quats_xyzw[:, 2]], axis=1)

    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    data = np.zeros((N, 17), dtype=np.float32)
    data[:, 0:3] = pos_unity
    data[:, 6:9] = f_dc
    data[:, 9] = logit_opac
    data[:, 10:13] = log_scales
    data[:, 13:17] = rot_wxyz
    with open(dest, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="CryoSplat v0.4 Paper-Backed Volumetric 3DGS")
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "source_manifest.json")
    parser.add_argument("--prefix", type=str, default="tomogram")
    parser.add_argument("--splats", type=int, default=65000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.14)
    parser.add_argument("--crop", type=int, nargs=3, default=[144, 224, 224], metavar=("Z", "Y", "X"))
    parser.add_argument("--invert", type=str, default="auto", choices=["auto", "yes", "no"])
    args = parser.parse_args()

    source_meta = json.loads(args.manifest.read_text(encoding="utf-8"))
    mrc_path = Path(str(source_meta["local_mrc"]))
    print(f"=== CryoSplat v0.4 vol2splat [{args.prefix}]: {mrc_path.name} ===")

    with mrcfile.open(mrc_path, permissive=True) as mrc:
        vol = np.array(mrc.data, dtype=np.float32)
        hdr_voxel = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 0.0

    mem_mask = None
    mem_path_str = str(source_meta.get("membrane_mask_mrc", ""))
    if mem_path_str and Path(mem_path_str).exists():
        with mrcfile.open(mem_path_str, permissive=True) as mm:
            mem_mask = np.array(mm.data)
        if mem_mask.shape != vol.shape:
            mem_mask = None

    voxel_spacing_a = float(source_meta.get("voxel_spacing_angstrom") or hdr_voxel or 10.0)
    nm_per_vox = voxel_spacing_a * 0.1
    Z, Y, X = vol.shape

    raw_picks = source_meta.get("picks_by_class", {})
    picks_vox, _ = picks_to_voxels(raw_picks, vol.shape, voxel_spacing_a)

    z0, z1, y0, y1, x0, x1 = select_richest_crop(vol.shape, picks_vox, tuple(args.crop), mem_mask=mem_mask)
    subvol = vol[z0:z1, y0:y1, x0:x1]
    mem_sub = mem_mask[z0:z1, y0:y1, x0:x1] if mem_mask is not None else None
    sZ, sY, sX = subvol.shape
    print(f"  [crop] Z[{z0}:{z1}] Y[{y0}:{y1}] X[{x0}:{x1}] -> {subvol.shape} ({sX*nm_per_vox:.0f}x{sY*nm_per_vox:.0f}x{sZ*nm_per_vox:.0f} nm)")

    crop_picks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cname, (pts, quats) in picks_vox.items():
        m = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1) & (pts[:, 2] >= z0) & (pts[:, 2] < z1)
        if m.any():
            local = pts[m].copy()
            local[:, 0] -= x0; local[:, 1] -= y0; local[:, 2] -= z0
            crop_picks[cname] = (local, quats[m].copy())

    force_inv = None if args.invert == "auto" else (args.invert == "yes")
    norm_vol, inverted = detect_polarity_and_normalize(subvol, crop_picks, mem_sub=mem_sub, force_invert=force_inv)

    raw_u8_path = EXPORT_DIR / f"{args.prefix}_vol.raw"
    np.clip(norm_vol * 255.0, 0, 255).astype(np.uint8).tofile(raw_u8_path)
    Image.fromarray(np.clip(norm_vol[sZ // 2] * 255, 0, 255).astype(np.uint8), mode="L").save(EXPORT_DIR / f"{args.prefix}_slice_xy.png")

    fields = compute_structure_tensor_fields(norm_vol)
    init = initialize_structure_tensor_gaussians(norm_vol, fields, num_splats=args.splats, density_threshold=args.threshold, mem_sub=mem_sub)
    fitted, metrics = optimize_volumetric_gaussians_v4(norm_vol, fields, init, steps=args.steps)
    class_ids, class_table = assign_classes(fitted["pos_vox"], crop_picks, voxel_spacing_a, mem_sub=mem_sub)

    center_vox = np.array([sX * 0.5, sY * 0.5, sZ * 0.5], dtype=np.float32)
    unity_per_vox = nm_per_vox * UNITY_UNITS_PER_NM
    pos_unity = (fitted["pos_vox"] - center_vox[None, :]) * unity_per_vox
    scales_unity = fitted["scales_vox"] * unity_per_vox

    export_standard_ply(EXPORT_DIR / f"{args.prefix}_3dgs.ply", pos_unity, scales_unity, fitted["quats_xyzw"], fitted["scalar_density"], fitted["planarity"], fitted["linearity"], fitted["sphericity"])
    export_scientific_binary_v2(
        EXPORT_DIR / f"{args.prefix}_splats.bin", pos_unity, scales_unity, fitted["quats_xyzw"],
        fitted["amp"], fitted["scalar_density"], fitted["planarity"], fitted["linearity"], fitted["sphericity"],
        class_ids, fitted["normals"], fitted["grad_mag"],
        ao=fitted["ao"], coherence=fitted["coherence"], curvature=fitted["curvature"],
    )

    gt_picks_json = []
    for cid_entry in class_table[1:]:
        cname = str(cid_entry["name"])
        cid = int(cid_entry["id"])
        if cname not in crop_picks:
            continue
        pts, quats = crop_picks[cname]
        for p, q in zip(pts, quats):
            u = (p - center_vox) * unity_per_vox
            orig_vox = [float(p[0] + x0), float(p[1] + y0), float(p[2] + z0)]
            gt_picks_json.append(
                {
                    "class_id": cid, "class_name": cname,
                    "unity_pos": [round(float(u[0]), 4), round(float(u[1]), 4), round(float(u[2]), 4)],
                    "unity_rot": [round(float(q[0]), 4), round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4)],
                    "subvol_vox": [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)],
                    "orig_vox": [round(orig_vox[0], 2), round(orig_vox[1], 2), round(orig_vox[2], 2)],
                    "orig_angstrom": [round(v * voxel_spacing_a, 2) for v in orig_vox],
                }
            )

    out_manifest = {
        "schema": "cryosplat-v0.7",
        "splat_stride_floats": 24,
        "prefix": args.prefix,
        "source_dataset_id": source_meta.get("dataset_id"),
        "source_dataset_title": source_meta.get("dataset_title"),
        "run_name": source_meta.get("run_name"),
        "tomogram_name": source_meta.get("tomogram_name"),
        "mrc_file": mrc_path.name,
        "full_shape_zyx": [Z, Y, X],
        "crop_origin_zyx": [z0, y0, x0],
        "subvol_shape_zyx": [sZ, sY, sX],
        "voxel_spacing_angstrom": voxel_spacing_a,
        "nm_per_voxel": nm_per_vox,
        "unity_units_per_nm": UNITY_UNITS_PER_NM,
        "unity_bounds_xyz": [round(sX * unity_per_vox, 4), round(sY * unity_per_vox, 4), round(sZ * unity_per_vox, 4)],
        "inverted_contrast": inverted,
        "has_membrane_mask": mem_sub is not None,
        "metrics": metrics,
        "classes": class_table,
        "ground_truth_picks": gt_picks_json,
        "files": {
            "splat_bin": f"{args.prefix}_splats.bin",
            "splat_ply": f"{args.prefix}_3dgs.ply",
            "volume_raw_u8": f"{args.prefix}_vol.raw",
        },
    }
    manifest_out = EXPORT_DIR / f"{args.prefix}_manifest.json"
    manifest_out.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    print(f"  [export] Manifest -> {manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
