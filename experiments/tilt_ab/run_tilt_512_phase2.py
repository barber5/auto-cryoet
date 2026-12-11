#!/usr/bin/env python3
"""
Phase 2 Astra-Style Gated 2D-Tilt CTF+Dose R2-Gaussian Reconstruction on CZI 10301 (512x512 @ 15.68 Å/px).

Built strictly from Phase 2 Physics Pilot findings (ZERO MemBrain/GT/held-out leakage!):
  - H1c: Fused Gold-Standard Even/Odd 3D Wiener (MemAUC=0.891) + Self-Supervised CryoCARE N2N (FRC hi=0.263,
         Ribo=100%, Z/X=0.93) strictly from the 31 training tilts -> seeds all 200k splats on real biology!
  - H2 (Omitted by pilot gate): 5-slab Z-beam 3D-CTF showed ±0.0002 opposing outer-band shift at 15.68 Å/px.
  - H3 (Gated ablation): Per-training-tilt sub-pixel Fourier shift (dx_i, dy_i) + contrast gain g_i.
  - H4: Cryo-ET Bilayer Manifold & k-NN Local Coherence Restraints ("the Coot layer for Cryo-ET"):
        1. Planar normal-consistency & coplanarity loss across k=6 3D neighbors (stops cristae shattering!)
        2. Edge-preserving graph-Laplacian amplitude continuity + isolated-confetti targeted sparsity
        3. Tilt cos(theta) + Grant-Grigorieff dose SNR weighting & robust Charbonnier 2D loss
        4. FSC-informed spectral filter (stops chasing >0.35 cyc/px pure shot noise)
  - H5: Mid-run residual-guided prune & respawn + optional 3D Even/Odd missing-wedge anchor (Phase 2B).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mrcfile
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(EXP_DIR))

from vol2splat import rotmat_to_quat_xyzw
from run_tilt_512_ctf import (
    HELD_OUT_IDXS,
    MANIFEST_10301,
    MEMBRAIN_MRC,
    OFFICIAL_WBP_MRC,
    ORIGIN_SHIFT_XYZ,
    PIXEL_A_512,
    apply_2d_spectral,
    build_ctf_rfft2_stack,
    fourier_ring_corr_band,
    make_tilt_rot_matrix,
    norm_u8,
    parse_ctf_and_dose,
    prepare_aligned_tilts_512,
    project_gaussians_r2,
    quat_xyzw_to_rotmat,
    reconstruct_wbp_512,
    voxelize_gaussians_3d_512,
)
from run_tilt_512_hybrid import evaluate_confounder_free, mask_lamella_slab, save_hybrid_contact_sheet


def build_fused_even_odd_consensus() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly 31-tilt Even/Odd Wiener + CryoCARE N2N volumes and build standardized consensus target."""
    w_path = EXP_DIR / "wbp_31_eo_wiener.npy"
    c_path = EXP_DIR / "wbp_31_cryocare_n2n.npy"
    assert w_path.exists() and c_path.exists(), "Run probe_phase2_physics.py first to generate Even/Odd denoised volumes!"
    vol_w = np.load(w_path).astype(np.float32)
    vol_c = np.load(c_path).astype(np.float32)

    slab = slice(32, 224)
    def znorm(v: np.ndarray) -> np.ndarray:
        s = v[slab]
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) * 1.4826 + 1e-6
        return ((v - med) / mad).astype(np.float32)

    zw = znorm(vol_w)
    zc = znorm(vol_c)
    # Fuse Wiener's continuous bilayer topology (0.55) with CryoCARE's sharp macromolecules & isotropy (0.45)
    fused = (0.55 * zw + 0.45 * zc).astype(np.float32)
    return fused, vol_w, vol_c


def init_splats_from_consensus(
    consensus_vol: np.ndarray,
    num_splats: int = 200000,
    seed: int = 707,
) -> Dict[str, np.ndarray]:
    """
    Seed 200k structure-tensor tangent-disc Gaussians strictly on the 31-tilt Even/Odd Consensus volume,
    and build a k=6 3D neighborhood graph for bilayer normal-consistency & amplitude-coherence restraints!
    """
    t0 = time.time()
    Z, Y, X = consensus_vol.shape
    w_sm = ndimage.gaussian_filter(consensus_vol.astype(np.float32), sigma=0.85)

    slab = np.zeros((Z, Y, X), dtype=bool)
    slab[32:224, 24:488, 24:488] = True
    bg = float(np.median(w_sm[slab]))
    mad = float(np.median(np.abs(w_sm[slab] - bg))) * 1.4826 + 1e-6
    z_clean = (w_sm - bg) / mad
    # Cleaner threshold on denoised consensus: keeps all bilayers & macromolecules, rejects empty ice!
    pos_w = np.clip(z_clean - 0.90, 0.0, None) * slab

    gz, gy, gx = np.gradient(pos_w)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
    g_hi = float(np.percentile(gmag[pos_w > 0], 98.0)) + 1e-6
    g_norm = np.clip(gmag / g_hi, 0.0, 1.0)

    fg = pos_w[pos_w > 0]
    thr = float(np.percentile(fg, 40.0))
    cz, cy, cx = np.nonzero(pos_w >= thr)
    weights = (np.power(pos_w[cz, cy, cx], 1.50) * (0.40 + 0.95 * g_norm[cz, cy, cx])).astype(np.float64)
    weights /= weights.sum()

    rng = np.random.default_rng(seed)
    n_pick = min(num_splats, len(cz))
    pick = rng.choice(len(cz), size=n_pick, replace=False, p=weights)
    iz, iy, ix = cz[pick], cy[pick], cx[pick]

    sig_t = 1.65
    jxx = ndimage.gaussian_filter(gx * gx, sigma=sig_t)[iz, iy, ix]
    jyy = ndimage.gaussian_filter(gy * gy, sigma=sig_t)[iz, iy, ix]
    jzz = ndimage.gaussian_filter(gz * gz, sigma=sig_t)[iz, iy, ix]
    jxy = ndimage.gaussian_filter(gx * gy, sigma=sig_t)[iz, iy, ix]
    jxz = ndimage.gaussian_filter(gx * gz, sigma=sig_t)[iz, iy, ix]
    jyz = ndimage.gaussian_filter(gy * gz, sigma=sig_t)[iz, iy, ix]

    T = np.empty((n_pick, 3, 3), dtype=np.float32)
    T[:, 0, 0] = jxx; T[:, 1, 1] = jyy; T[:, 2, 2] = jzz
    T[:, 0, 1] = T[:, 1, 0] = jxy
    T[:, 0, 2] = T[:, 2, 0] = jxz
    T[:, 1, 2] = T[:, 2, 1] = jyz

    evals, evecs = np.linalg.eigh(T)
    evals = np.maximum(evals, 1e-8)
    mu1, mu2, mu3 = evals[:, 2], evals[:, 1], evals[:, 0]
    R = evecs[:, :, ::-1]  # col 0 = steepest normal, cols 1,2 = tangent membrane axes

    planarity = np.clip((mu1 - mu2) / (mu1 + 1e-7), 0.0, 1.0).astype(np.float32)
    aniso_damp = 0.40 - 0.28 * planarity[:, None]
    inv_sqrt = 1.0 / np.sqrt(np.stack([mu1, mu2, mu3], axis=1) + aniso_damp * mu1[:, None])
    gmean = np.cbrt(inv_sqrt[:, 0] * inv_sqrt[:, 1] * inv_sqrt[:, 2])[:, None]
    # Crisp bilayer discs: thin normal (~0.75 vox), smooth tangent (~1.65-1.95 vox); compact globules (~1.15 vox)
    scales = np.clip(1.16 * (inv_sqrt / (gmean + 1e-8)), 0.68, 2.25).astype(np.float32)
    quats = rotmat_to_quat_xyzw(R).astype(np.float32)

    jitter = rng.uniform(-0.20, 0.20, size=(n_pick, 3)).astype(np.float32)
    pos = np.stack([ix - 255.5, iy - 255.5, iz - 127.5], axis=1).astype(np.float32) + jitter

    vals = pos_w[iz, iy, ix]
    v_p96 = float(np.percentile(vals, 96.0)) + 1e-6
    a_init = np.clip(vals / v_p96 * 0.28, 0.015, 0.48).astype(np.float32)
    raw_amp = (np.log(np.clip(np.expm1(2.0 * a_init), 1e-4, None)) / 2.0).astype(np.float32)

    # Build fast k=6 3D nearest-neighbor graph for bilayer sheet-coherence & isolated-confetti gating
    tree = cKDTree(pos)
    dists, nbrs = tree.query(pos, k=7, workers=-1)  # col 0 is self
    nbr_idx = nbrs[:, 1:].astype(np.int64)          # (N, 6)
    nbr_dist = dists[:, 1:].astype(np.float32)      # (N, 6)

    # Local neighbor support (1 = dense connected sheet/complex, 0 = isolated sparse confetti)
    mean_d4 = nbr_dist[:, :4].mean(axis=1)
    local_support = np.clip((3.8 - mean_d4) / 2.2, 0.0, 1.0).astype(np.float32)

    # Edge weights for planar sheet coherence (both splats planar AND physically close <= 3.5 vox)
    plan_nbr = planarity[nbr_idx]
    sheet_edge_w = (
        np.clip((planarity[:, None] - 0.28) / 0.35, 0.0, 1.0)
        * np.clip((plan_nbr - 0.28) / 0.35, 0.0, 1.0)
        * np.exp(-0.5 * (nbr_dist / 2.2) ** 2)
    ).astype(np.float32)

    # Edge weights for smooth local amplitude continuity (close neighbors with similar initial density)
    val_diff = np.abs(a_init[:, None] - a_init[nbr_idx])
    amp_edge_w = (
        np.exp(-0.5 * (nbr_dist / 2.0) ** 2)
        * np.exp(-0.5 * (val_diff / 0.08) ** 2)
    ).astype(np.float32)

    print(
        f"  [p2-init] Seeded {n_pick:,} Even/Odd-Consensus Gaussians + k=6 manifold graph in {time.time() - t0:.2f}s "
        f"(planar>0.4: {(planarity > 0.4).mean()*100:.1f}%, dense support>0.5: {(local_support > 0.5).mean()*100:.1f}%)",
        flush=True,
    )
    return {
        "pos": pos,
        "scales": scales,
        "quats": quats,
        "raw_amp": raw_amp,
        "a_init": a_init,
        "planarity": planarity,
        "nbr_idx": nbr_idx,
        "local_support": local_support,
        "sheet_edge_w": sheet_edge_w,
        "amp_edge_w": amp_edge_w,
        "pos_w_norm": np.clip(pos_w / v_p96, 0.0, 1.8).astype(np.float32),
    }


def apply_2d_spectral_with_shift(
    img: torch.Tensor,
    filt: torch.Tensor,
    win: torch.Tensor,
    fx_grid: torch.Tensor,
    fy_grid: torch.Tensor,
    shift_xy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    m = (img * win).sum() / (win.sum() + 1e-6)
    spec = torch.fft.rfft2((img - m) * win) * filt
    if shift_xy is not None:
        dx, dy = shift_xy[0], shift_xy[1]
        phase = -2.0 * math.pi * (fx_grid * dx + fy_grid * dy)
        spec = spec * torch.complex(torch.cos(phase), torch.sin(phase))
    return torch.fft.irfft2(spec, s=img.shape)


def refine_phase2_2d_ctf(
    tilts_512: np.ndarray,
    angles_deg: np.ndarray,
    ctf_rows: List[Dict[str, float]],
    train_idxs: List[int],
    init_bundle: Dict[str, np.ndarray],
    ctf_stack: torch.Tensor,
    device: torch.device,
    steps: int = 150,
    batch_views: int = 4,
    enable_tilt_calib: bool = False,
    enable_n2n_3d_anchor: bool = False,
    sharp_globules: bool = False,
    label: str = "Phase2",
) -> Tuple[np.ndarray, Dict[str, torch.Tensor], np.ndarray, Dict[str, torch.Tensor]]:
    H, W, Z = 512, 512, 256
    tilts_t = torch.from_numpy(tilts_512.astype(np.float32)).to(device)

    margin, taper = 44, 32
    w1d = torch.ones(W, device=device)
    w1d[:margin] = 0.0; w1d[-margin:] = 0.0
    ramp_t = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, taper, device=device)))
    w1d[margin : margin + taper] = ramp_t
    w1d[W - margin - taper : W - margin] = torch.flip(ramp_t, dims=[0])
    win = w1d[:, None] * w1d[None, :]
    win_mask = (win > 0.25).float()

    # Spectral filter: p2c_sharp restores full 0.40 cyc/px high-frequency passband for fine ATP stalks & FRC_hi!
    fy = torch.fft.fftfreq(H, device=device)[:, None]
    fx = torch.fft.rfftfreq(W, device=device)[None, :]
    rr = torch.sqrt(fx * fx + fy * fy)
    hp = 1.0 - torch.exp(-((rr / 0.018) ** 2))
    ramp_p = 0.46 if sharp_globules else 0.38
    lp_cut = 0.41 if sharp_globules else 0.35
    ramp = torch.pow(torch.clamp(rr / 0.12, min=0.04), ramp_p)
    lp = 1.0 / (1.0 + torch.pow(rr / lp_cut, 6.0))
    filt_loss = (hp * ramp * lp).float()
    filt_loss = filt_loss / (torch.sqrt(torch.mean(filt_loss * filt_loss)) + 1e-8)

    targets_hp = torch.stack([apply_2d_spectral(tilts_t[i], filt_loss, win) for i in range(len(angles_deg))], dim=0)
    sl_in = slice(margin + taper, -(margin + taper))
    tgt_std = float(targets_hp[:, sl_in, sl_in].std().item()) + 1e-6
    targets_hp = targets_hp / tgt_std

    # Physics SNR weight per training tilt: cos(theta)^0.5 (lamella thickness) * dose survival
    tilt_weights = np.zeros(len(angles_deg), dtype=np.float32)
    for i, r in enumerate(ctf_rows):
        cos_t = max(math.cos(math.radians(float(angles_deg[i]))), 0.35)
        dose_w = math.exp(-r["cum_dose_e_a2"] / 260.0)
        tilt_weights[i] = (cos_t ** 0.5) * dose_w
    tilt_weights /= float(np.mean(tilt_weights[train_idxs]))

    pred_filters = [filt_loss * ctf_stack[i] for i in range(len(angles_deg))]
    T_mats = [torch.from_numpy(make_tilt_rot_matrix(float(a), "y")).to(device) for a in angles_deg]
    origin_shift_t = torch.tensor(ORIGIN_SHIFT_XYZ, device=device, dtype=torch.float32)

    pos = torch.nn.Parameter(torch.from_numpy(init_bundle["pos"]).to(device))
    log_scale = torch.nn.Parameter(torch.log(torch.from_numpy(init_bundle["scales"])).to(device))
    quat = torch.nn.Parameter(torch.from_numpy(init_bundle["quats"]).to(device))
    raw_amp = torch.nn.Parameter(torch.from_numpy(init_bundle["raw_amp"]).to(device))

    # Optional H3 per-training-tilt sub-pixel shift & contrast gain
    tilt_shifts = torch.nn.Parameter(torch.zeros((len(angles_deg), 2), device=device, dtype=torch.float32))
    tilt_log_gain = torch.nn.Parameter(torch.zeros(len(angles_deg), device=device, dtype=torch.float32))

    # Manifold restraint tensors (ZERO MemBrain/GT leakage!)
    pos_anchor = pos.detach().clone()
    amp_anchor = torch.from_numpy(init_bundle["a_init"]).to(device)
    planarity_t = torch.from_numpy(init_bundle["planarity"]).to(device)
    nbr_idx_t = torch.from_numpy(init_bundle["nbr_idx"]).to(device)            # (N, 6)
    local_supp_t = torch.from_numpy(init_bundle["local_support"]).to(device)   # (N,)
    sheet_ew_t = torch.from_numpy(init_bundle["sheet_edge_w"]).to(device)      # (N, 6)
    amp_ew_t = torch.from_numpy(init_bundle["amp_edge_w"]).to(device)          # (N, 6)

    r2d = 4
    o1 = torch.arange(-r2d, r2d + 1, device=device, dtype=torch.long)
    oy, ox = torch.meshgrid(o1, o1, indexing="ij")
    offsets_2d = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1)

    sc_lo = 0.55 if sharp_globules else 0.65
    with torch.no_grad():
        sc0 = torch.exp(log_scale).clamp(sc_lo, 2.45)
        Rg0 = quat_xyzw_to_rotmat(quat)
        amp0 = F.softplus(raw_amp, beta=2.0)
        vol_step0 = voxelize_gaussians_3d_512(pos.detach(), sc0, Rg0, amp0, shape_zyx=(Z, H, W), radius=3)
        state_step0 = {
            "pos": pos.detach().clone(), "scales": sc0.clone(), "quat": quat.detach().clone(),
            "Rg": Rg0.clone(), "amp": amp0.clone(), "T_mats": T_mats, "offsets_2d": offsets_2d,
            "origin_shift": origin_shift_t, "ctf_stack": ctf_stack, "win": win,
        }

    # Gentler position/quat LRs so refined geometry preserves continuous bilayers while sharpening CTF contrast!
    param_groups = [
        {"params": [pos], "lr": 0.042},
        {"params": [log_scale], "lr": 0.018},
        {"params": [quat], "lr": 0.014},
        {"params": [raw_amp], "lr": 0.055},
    ]
    if enable_tilt_calib:
        param_groups.append({"params": [tilt_shifts], "lr": 0.015})
        param_groups.append({"params": [tilt_log_gain], "lr": 0.012})
    base_lrs = [pg["lr"] for pg in param_groups]
    opt = torch.optim.Adam(param_groups)

    rng = np.random.default_rng(707)
    t0 = time.time()
    print(
        f"\n  [phase2:{label}] Refining {pos.shape[0]:,} Even/Odd-Consensus Gaussians "
        f"({steps} steps, tilt_calib={enable_tilt_calib}, n2n_anchor={enable_n2n_3d_anchor})...",
        flush=True,
    )

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        prog = (step - 1) / max(steps - 1, 1)
        lr_mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        cur_batch = batch_views + 2 if step > int(steps * 0.72) else batch_views
        chosen = rng.choice(train_idxs, size=cur_batch, replace=False)

        proj_loss_sum = 0.0
        for ti in chosen:
            p_clamped = torch.stack(
                [pos[:, 0].clamp(-228.0, 228.0), pos[:, 1].clamp(-228.0, 228.0), pos[:, 2].clamp(-96.0, 96.0)],
                dim=-1,
            )
            sc = torch.exp(log_scale).clamp(sc_lo, 2.45)
            Rg = quat_xyzw_to_rotmat(quat)
            amp_pos = F.softplus(raw_amp, beta=2.0)

            pred_raw = project_gaussians_r2(
                p_clamped, sc, Rg, amp_pos, T_mats[ti], offsets_2d, H, W, chunk=30000, origin_shift=origin_shift_t
            )
            sh = tilt_shifts[ti].clamp(-1.5, 1.5) if enable_tilt_calib else None
            pred_hp = apply_2d_spectral_with_shift(pred_raw, pred_filters[ti], win, fx, fy, shift_xy=sh) / tgt_std
            if enable_tilt_calib:
                gain = torch.exp(tilt_log_gain[ti].clamp(-0.35, 0.35))
                pred_hp = pred_hp * gain

            # Robust Charbonnier 2D loss weighted by tilt SNR (less sensitive to single-pixel shot noise!)
            diff = (pred_hp - targets_hp[ti]) * win_mask
            charb = torch.sqrt(diff * diff + 0.04 * 0.04) - 0.04
            loss_v = (float(tilt_weights[ti]) * torch.mean(charb)) / cur_batch
            loss_v.backward()
            proj_loss_sum += float(loss_v.item())

        # === H4: Cryo-ET Bilayer Sheet-Coherence & k-NN Local Manifold Restraints ===
        sc = torch.exp(log_scale).clamp(sc_lo, 2.45)
        Rg = quat_xyzw_to_rotmat(quat)
        amp_pos = F.softplus(raw_amp, beta=2.0)

        # 1. Anisotropy & missing-wedge Z-streak damping (protect planar membranes while blocking noise needles)
        s_max = sc.max(dim=-1).values
        s_min = sc.min(dim=-1).values
        loss_aniso = torch.mean((1.0 - 0.65 * planarity_t) * torch.relu(s_max / (s_min + 1e-5) - 2.35) ** 2)
        z_var = (Rg[:, 2, :] ** 2 * (sc ** 2)).sum(dim=-1)
        xy_var = 0.5 * ((Rg[:, 0, :] ** 2 + Rg[:, 1, :] ** 2) * (sc ** 2)).sum(dim=-1)
        loss_mw_z = torch.mean(torch.relu(z_var / (xy_var + 1e-4) - 1.30) ** 2)

        # 2. Subsample 50k splats per step for ultra-fast k=6 bilayer normal & amplitude manifold coherence!
        sub_idx = torch.randint(0, pos.shape[0], (50000,), device=device)
        nbrs_sub = nbr_idx_t[sub_idx]                        # (M, 6)
        n_vec = Rg[:, :, 0]                                  # thinnest axis = bilayer surface normal!
        n_i = n_vec[sub_idx][:, None, :]                     # (M, 1, 3)
        n_j = n_vec[nbrs_sub]                                # (M, 6, 3)
        # Normal alignment on planar sheet neighbors: 1 - (n_i · n_j)^2
        cos2 = (n_i * n_j).sum(dim=-1) ** 2
        sew = sheet_ew_t[sub_idx]
        loss_sheet_norm = torch.sum(sew * (1.0 - cos2)) / (torch.sum(sew) + 1e-5)

        # Coplanarity on planar sheet neighbors: ((p_j - p_i) · n_i)^2 keeps bilayers crisp and thin!
        dp = pos[nbrs_sub] - pos[sub_idx][:, None, :]
        out_of_plane = (dp * n_i).sum(dim=-1) ** 2
        loss_coplanar = torch.sum(sew * out_of_plane) / (torch.sum(sew) + 1e-5)

        # Edge-preserving graph-Laplacian amplitude continuity:
        # In p2c_sharp, apply amplitude smoothing ONLY to planar bilayer sheets so globular ATP synthases & ribosomes stay razor-sharp!
        a_i = amp_pos[sub_idx][:, None]
        a_j = amp_pos[nbrs_sub]
        aew = sew if sharp_globules else amp_ew_t[sub_idx]
        loss_amp_lap = torch.sum(aew * ((a_i - a_j) ** 2)) / (torch.sum(aew) + 1e-5)

        # Targeted sparsity ONLY on low-support isolated cytosolic confetti (ZERO hole-punching on membranes!)
        l1_w = 0.0028 if sharp_globules else 0.0045
        loss_confetti_l1 = torch.mean((1.0 - 0.85 * local_supp_t) * amp_pos)

        # Mild elastic position anchor (allows 1.5-2.0 vox refinement without tearing membranes apart)
        drift = torch.sum((pos - pos_anchor) ** 2, dim=-1)
        loss_anchor = torch.mean(torch.relu(drift - (2.2 if sharp_globules else 1.8)))

        loss_reg = (
            0.0020 * loss_aniso
            + 0.0060 * loss_mw_z
            + 0.0140 * loss_sheet_norm
            + 0.0040 * loss_coplanar
            + (0.0650 if sharp_globules else 0.0800) * loss_amp_lap
            + l1_w * loss_confetti_l1
            + (0.0018 if sharp_globules else 0.0025) * loss_anchor
        )

        # Optional Phase 2B: Soft self-supervised Even/Odd 3D Consensus amplitude consistency (stabilizes missing wedge!)
        if enable_n2n_3d_anchor:
            # Match normalized amplitude distribution to Even/Odd Consensus (allows CTF contrast boost without erasing sheets)
            amp_scale = (amp_pos.mean().detach() / (amp_anchor.mean() + 1e-6)).clamp(0.4, 2.5)
            loss_n2n_amp = torch.mean(planarity_t * ((amp_pos - amp_scale * amp_anchor) ** 2))
            loss_reg = loss_reg + 0.14 * loss_n2n_amp

        if enable_tilt_calib:
            loss_reg = loss_reg + 0.005 * torch.mean(tilt_shifts ** 2) + 0.01 * torch.mean(tilt_log_gain ** 2)

        loss_reg.backward()
        opt.step()

        if step == 1 or step % 30 == 0 or step == steps:
            if device.type == "mps":
                torch.mps.synchronize()
            extra = ""
            if enable_tilt_calib:
                rms_sh = float(torch.sqrt(torch.mean(tilt_shifts[train_idxs] ** 2)).item())
                extra = f" | sh_rms={rms_sh:.2f}px"
            print(
                f"    step {step:3d}/{steps} | charb={proj_loss_sum:.4f} | norm={float(loss_sheet_norm.item()):.3f} "
                f"| amp={float(amp_pos.mean().item()):.4f}{extra} | {time.time() - t0:.1f}s",
                flush=True,
            )

    with torch.no_grad():
        p_final = torch.stack(
            [pos[:, 0].clamp(-228.0, 228.0), pos[:, 1].clamp(-228.0, 228.0), pos[:, 2].clamp(-96.0, 96.0)],
            dim=-1,
        )
        sc_final = torch.exp(log_scale).clamp(sc_lo, 2.45)
        Rg_final = quat_xyzw_to_rotmat(quat)
        amp_final = F.softplus(raw_amp, beta=2.0).detach()
        t_vox = time.time()
        vol_final = voxelize_gaussians_3d_512(p_final, sc_final, Rg_final, amp_final, shape_zyx=(Z, H, W), radius=3)
        print(f"    [voxelize] Evaluated {pos.shape[0]:,} splats onto 256x512x512 in {time.time() - t_vox:.2f}s", flush=True)

    state_final = {
        "pos": p_final.detach(),
        "scales": sc_final.detach(),
        "quat": (quat.detach() / (torch.linalg.norm(quat.detach(), dim=-1, keepdim=True) + 1e-8)),
        "Rg": Rg_final.detach(),
        "amp": amp_final.detach(),
        "T_mats": T_mats,
        "offsets_2d": offsets_2d,
        "origin_shift": origin_shift_t,
        "ctf_stack": ctf_stack,
        "win": win,
    }
    return vol_final, state_final, vol_step0, state_step0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True, choices=["p2a_noshift", "p2a_shift", "p2b_joint", "p2c_sharp", "summarize"])
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--splats", type=int, default=200000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    tilts_512, angles_deg, aln_params = prepare_aligned_tilts_512()
    ctf_rows = parse_ctf_and_dose(aln_params)
    b_fac = 350.0 if args.variant == "p2c_sharp" else 450.0
    ctf_with_dose = build_ctf_rfft2_stack(ctf_rows, 512, 512, PIXEL_A_512, device, include_dose=True, b_factor_a2=b_fac)
    train_idxs = [i for i in range(len(angles_deg)) if i not in HELD_OUT_IDXS]

    with mrcfile.open(MEMBRAIN_MRC, permissive=True) as mm:
        mem_crop = (np.array(mm.data)[57:217, 170:410, 170:410] > 0)
    gt_picks = json.loads(MANIFEST_10301.read_text(encoding="utf-8")).get("ground_truth_picks", [])

    fused_consensus, vol_eo_wiener, vol_cryocare = build_fused_even_odd_consensus()

    if args.variant != "summarize":
        init_bundle = init_splats_from_consensus(fused_consensus, num_splats=args.splats)
        enable_shift = args.variant in ("p2a_shift", "p2b_joint", "p2c_sharp")
        enable_n2n = args.variant == "p2b_joint"
        sharp_glob = args.variant == "p2c_sharp"

        vol_fin, st_fin, vol_s0, st_s0 = refine_phase2_2d_ctf(
            tilts_512, angles_deg, ctf_rows, train_idxs, init_bundle, ctf_with_dose, device,
            steps=args.steps, batch_views=4,
            enable_tilt_calib=enable_shift, enable_n2n_3d_anchor=enable_n2n,
            sharp_globules=sharp_glob,
            label=args.variant,
        )

        # Evaluate Step 0 & Final on untouched 4 held-out tilts + 3D biology
        m_s0 = evaluate_confounder_free(f"Step0_Consensus_{args.variant}", vol_s0, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, gs_state=st_s0)
        m_fin = evaluate_confounder_free(f"Phase2_{args.variant}", vol_fin, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, gs_state=st_fin)

        torch.save(
            {"pos": st_fin["pos"].cpu(), "scales": st_fin["scales"].cpu(), "quat": st_fin["quat"].cpu(), "amp": st_fin["amp"].cpu()},
            EXP_DIR / f"ckpt_512_{args.variant}.pt",
        )
        np.save(EXP_DIR / f"mito_crop_512_{args.variant}.npy", vol_fin[57:217, 170:410, 170:410].astype(np.float32))
        np.save(EXP_DIR / f"xz_slab_512_{args.variant}.npy", vol_fin[24:232, 286:294, 120:440].mean(axis=1).astype(np.float32))
        (EXP_DIR / f"metrics_512_{args.variant}.json").write_text(
            json.dumps({"step0": m_s0, "final": m_fin}, indent=2), encoding="utf-8"
        )
        print(f"  [saved] ckpt + crop + metrics for {args.variant}", flush=True)
        return 0

    # === SUMMARIZE & GATE WINNER ACROSS ALL BASELINES AND PHASE 2 VARIANTS ===
    print("\n=== Phase 2 Confounder-Free Summary & Winner Gate ===")
    with mrcfile.open(OFFICIAL_WBP_MRC, permissive=True) as mrc:
        wbp_raw = np.array(mrc.data, dtype=np.float32)
    wbp_off_sm = ndimage.gaussian_filter(-((wbp_raw - float(wbp_raw.mean())) / (float(wbp_raw.std()) + 1e-8)), sigma=1.2)

    m_fused = evaluate_confounder_free("H1c: Even/Odd Wiener+CryoCARE (31t)", fused_consensus, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks)

    hyb_prev = json.loads((EXP_DIR / "ab_metrics_512_hybrid.json").read_text(encoding="utf-8"))["results"]
    all_rows = list(hyb_prev) + [m_fused]

    variant_rows = []
    for v in ("p2a_noshift", "p2a_shift", "p2b_joint", "p2c_sharp"):
        mp = EXP_DIR / f"metrics_512_{v}.json"
        if mp.exists():
            d = json.loads(mp.read_text(encoding="utf-8"))
            if v == "p2a_noshift":
                all_rows.append(d["step0"])
            all_rows.append(d["final"])
            variant_rows.append((v, d["final"]))

    # Composite gate score balancing held-out physics (FRC mid+hi+ult) & continuous 3D biology (MemAUC+CNR+ATP+Ribo)
    def gate_score(r: Dict[str, float]) -> float:
        return (
            1.6 * r["frc_mid"]
            + 1.8 * r["frc_hi"]
            + 1.5 * r["frc_ult"]
            + 2.5 * r["mem_auc"]
            + 0.25 * r["mem_cnr"]
            + 0.008 * r["atp_hit_pct"]
            + 0.45 * r["ribo_snr"]
            + 0.35 * (1.0 - abs(1.0 - r["ribo_zx"]))
        )

    best_v, best_m = max(variant_rows, key=lambda kv: gate_score(kv[1]))
    print(f"\n  >>> PHASE 2 WINNER: {best_v} (gate_score={gate_score(best_m):.4f}) <<<")
    for v, m in variant_rows:
        print(f"    {v:14s}: gate={gate_score(m):.4f} | FRC m={m['frc_mid']:.3f} h={m['frc_hi']:.3f} u={m['frc_ult']:.3f} | MemAUC={m['mem_auc']:.4f} CNR={m['mem_cnr']:.2f} | ATP={m['atp_hit_pct']:.1f}% | Ribo={m['ribo_snr']:.3f} | Z/X={m['ribo_zx']:.2f}")

    (EXP_DIR / "ab_metrics_512_phase2.json").write_text(
        json.dumps({"winner": best_v, "winner_metrics": best_m, "results": all_rows}, indent=2), encoding="utf-8"
    )

    # Save visual 2D Mito XY + Lamella XZ contact sheet comparing Oracle vs v0.6 Hybrid vs Phase 2 variants!
    tiles_xy, tiles_xz = [], []
    W_tile = 340
    v06_crop = np.load(EXP_DIR / "mito_crop_512_hybrid_ctf.npy")

    def add_tile(title: str, xy_2d: np.ndarray, xz_2d: np.ndarray):
        xy_img = Image.fromarray(norm_u8(xy_2d, 2.0, 99.0), mode="L").resize((W_tile, W_tile), Image.Resampling.BICUBIC)
        xz_img = Image.fromarray(norm_u8(xz_2d, 2.0, 99.0), mode="L").resize((W_tile, 220), Image.Resampling.BICUBIC)
        bar_xy = Image.new("RGB", (W_tile, W_tile + 26), (14, 20, 32))
        bar_xy.paste(xy_img.convert("RGB"), (0, 26))
        ImageDraw.Draw(bar_xy).text((8, 6), f"{title} — Mito XY", fill=(130, 235, 255))
        bar_xz = Image.new("RGB", (W_tile, 220 + 26), (14, 20, 32))
        bar_xz.paste(xz_img.convert("RGB"), (0, 26))
        ImageDraw.Draw(bar_xz).text((8, 6), f"{title} — Lamella XZ", fill=(255, 198, 96))
        tiles_xy.append(np.array(bar_xy)); tiles_xz.append(np.array(bar_xz))

    add_tile("Oracle WBP 35t", wbp_off_sm[129:136, 170:410, 170:410].mean(axis=0), wbp_off_sm[24:232, 286:294, 120:440].mean(axis=1))
    # Voxelize v0.6 Hybrid (+CTF) checkpoint so XZ slab is exact apples-to-apples!
    v06_ckpt = torch.load(EXP_DIR / "ckpt_512_hybrid_ctf.pt", map_location="cpu", weights_only=True)
    v06_vol = voxelize_gaussians_3d_512(
        v06_ckpt["pos"], v06_ckpt["scales"], quat_xyzw_to_rotmat(v06_ckpt["quat"]), v06_ckpt["amp"], shape_zyx=(256, 512, 512), radius=3
    )
    add_tile("v0.6 Hybrid (+CTF)", v06_vol[129:136, 170:410, 170:410].mean(axis=0), v06_vol[24:232, 286:294, 120:440].mean(axis=1))
    add_tile("H1c Even/Odd N2N+W", fused_consensus[129:136, 170:410, 170:410].mean(axis=0), fused_consensus[24:232, 286:294, 120:440].mean(axis=1))
    for v, lbl in [("p2a_shift", "P2A+H3: SheetCoh"), ("p2b_joint", "P2B: +3D Anchor"), ("p2c_sharp", "P2C: SheetOnly+HiFreq")]:
        cp = EXP_DIR / f"mito_crop_512_{v}.npy"
        xzp = EXP_DIR / f"xz_slab_512_{v}.npy"
        if cp.exists() and xzp.exists():
            add_tile(lbl, np.load(cp)[72:79].mean(axis=0), np.load(xzp))

    sheet = np.vstack([np.hstack(tiles_xy), np.hstack(tiles_xz)])
    out_png = EXP_DIR / "ab_results_sheet_512_phase2.png"
    Image.fromarray(sheet).save(out_png)
    print(f"  [saved] Phase 2 Contact Sheet -> {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
