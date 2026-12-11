#!/usr/bin/env python3
"""
Strict Confounder-Free Benchmark: WBP-Initialized -> Direct 2D-Tilt CTF+Dose R2-Gaussian Refinement
at Full 512x512 Resolution (15.68 Å/voxel) on CZI Dataset 10301.

Eliminates EVERY confounder identified in our earlier audit:
  1. Zero leakage: 31-tilt WBP initialization uses ONLY the 31 training tilts (4 held-out tilts untouched!).
  2. Fair WBP baselines: evaluates BOTH raw 31-tilt WBP, Gauss(1.2/1.5)-smoothed 31-tilt WBP, and
     3D Wiener CTF-deconvolved 31-tilt WBP, ALL with the exact same lamella Z-slab mask (z in [32, 224])
     when forward-projecting onto held-out tilts so out-of-lamella boundary streaks don't bias FRC.
  3. Scale- & brightness-invariant 3D metrics: MemBrain ROC-AUC, ATP Synthase hit%, 80S Ribosome hit%,
     in-lamella Ribosome Z/X isotropy, plus bandwidth-matched CNR/SNR.
  4. Structure-tensor anisotropic initialization: seeds 200,000 Gaussians on positive 31-tilt WBP
     peaks with 3D structure-tensor tangent-disc orientations (ZERO MemBrain or GT pick leakage!).
  5. Evaluates BOTH Step 0 (WBP-Init 3DGS before 2D refinement) and Step 220 (after 2D-tilt per-tilt
     CTFFIND4 CTF + Grant-Grigorieff radiation-dose R2-Gaussian refinement) so we isolate the EXACT
     delta contributed by 2D-tilt CTF refinement!
"""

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
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "experiments" / "tilt_ab"))

from vol2splat import rotmat_to_quat_xyzw
from run_tilt_512_ctf import (
    EXP_DIR,
    HELD_OUT_IDXS,
    MANIFEST_10301,
    MEMBRAIN_MRC,
    OFFICIAL_WBP_MRC,
    ORIGIN_SHIFT_XYZ,
    PIXEL_A_512,
    apply_2d_spectral,
    build_ctf_rfft2_stack,
    forward_project_vol_512,
    fourier_ring_corr_band,
    make_2d_filter_512,
    make_tilt_rot_matrix,
    norm_u8,
    parse_ctf_and_dose,
    pick_device,
    prepare_aligned_tilts_512,
    project_gaussians_r2,
    quat_xyzw_to_rotmat,
    reconstruct_wbp_512,
    voxelize_gaussians_3d_512,
)


def wiener_deconv_3d(vol: np.ndarray, pixel_a: float = PIXEL_A_512, df_a: float = 34000.0) -> np.ndarray:
    """Standard Cryo-ET 3D Wiener CTF deconvolution baseline (comparable to tom_deconv/IsoNet)."""
    Z, Y, X = vol.shape
    fz = np.fft.fftfreq(Z, d=pixel_a)[:, None, None]
    fy = np.fft.fftfreq(Y, d=pixel_a)[None, :, None]
    fx = np.fft.rfftfreq(X, d=pixel_a)[None, None, :]
    k2 = fx * fx + fy * fy + fz * fz
    k = np.sqrt(k2)
    lam = 0.019687
    chi = math.pi * lam * df_a * k2
    ctf = 0.9975 * np.sin(chi) + 0.07 * np.cos(chi)
    lp = np.exp(-2.0 * (math.pi ** 2) * (1.15 ** 2) * (k2 * pixel_a * pixel_a))
    wiener = (ctf / (ctf * ctf + 0.08 * np.exp(k * 40.0))) * lp
    return np.fft.irfftn(np.fft.rfftn(vol) * wiener, s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def mask_lamella_slab(vol: np.ndarray, z_lo: int = 32, z_hi: int = 224) -> np.ndarray:
    """Apply identical smooth lamella Z-slab support mask (z in [32, 224]) for strictly fair FRC projection."""
    out = np.zeros_like(vol, dtype=np.float32)
    out[z_lo:z_hi] = vol[z_lo:z_hi]
    return out


def init_structure_tensor_splats_from_wbp(
    wbp_31: np.ndarray,
    num_splats: int = 200000,
    seed: int = 505,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Initialize 200,000 anisotropic 3D Gaussians strictly from 31-tilt WBP (ZERO MemBrain/GT leakage!):
      - Smooth slightly (sigma=1.05) to suppress raw shot noise while preserving 3-px double leaflets.
      - Sample proportional to positive density^1.5 * (0.45 + 0.85 * |grad|) inside lamella slab.
      - Align each Gaussian's 3D covariance axes to the local 3D structure tensor so membrane bilayers
        start as crisp tangent sheets and macromolecules start as compact globules!
    """
    t0 = time.time()
    Z, Y, X = wbp_31.shape
    w_sm = ndimage.gaussian_filter(wbp_31.astype(np.float32), sigma=1.05)

    # Interior lamella slab (identical z bounds to our 3DGS domain)
    slab = np.zeros((Z, Y, X), dtype=bool)
    slab[32:224, 24:488, 24:488] = True
    bg = float(np.median(w_sm[slab]))
    mad = float(np.median(np.abs(w_sm[slab] - bg))) * 1.4826 + 1e-6
    z_clean = (w_sm - bg) / mad
    pos_w = np.clip(z_clean - 0.55, 0.0, None) * slab

    # 3D gradient & structure tensor on clean smoothed WBP
    gz, gy, gx = np.gradient(pos_w)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
    g_norm = np.clip(gmag / (float(np.percentile(gmag[pos_w > 0], 98.0)) + 1e-6), 0.0, 1.0)

    fg = pos_w[pos_w > 0]
    thr = float(np.percentile(fg, 48.0))
    cz, cy, cx = np.nonzero(pos_w >= thr)
    weights = (np.power(pos_w[cz, cy, cx], 1.55) * (0.45 + 0.85 * g_norm[cz, cy, cx])).astype(np.float64)
    weights /= weights.sum()

    rng = np.random.default_rng(seed)
    n_pick = min(num_splats, len(cz))
    pick = rng.choice(len(cz), size=n_pick, replace=False, p=weights)
    iz, iy, ix = cz[pick], cy[pick], cx[pick]

    # Compute local 3D structure tensor ONLY at the picked splats' blurred gradient outer products
    sig_t = 1.6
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
    R = evecs[:, :, ::-1]  # col 0 = steepest normal, cols 1,2 = tangent sheet directions

    planarity = np.clip((mu1 - mu2) / (mu1 + 1e-7), 0.0, 1.0).astype(np.float32)
    # Tight crisp scales: planar membranes flatten to ~0.85 normal x ~1.75 tangent; globules stay ~1.25 isotropic
    aniso_damp = 0.42 - 0.28 * planarity[:, None]
    inv_sqrt = 1.0 / np.sqrt(np.stack([mu1, mu2, mu3], axis=1) + aniso_damp * mu1[:, None])
    gmean = np.cbrt(inv_sqrt[:, 0] * inv_sqrt[:, 1] * inv_sqrt[:, 2])[:, None]
    scales = np.clip(1.22 * (inv_sqrt / (gmean + 1e-8)), 0.78, 2.25).astype(np.float32)
    quats = rotmat_to_quat_xyzw(R).astype(np.float32)

    # Centered coordinates matching 256x512x512 projector frame
    jitter = rng.uniform(-0.25, 0.25, size=(n_pick, 3)).astype(np.float32)
    pos = np.stack([ix - 255.5, iy - 255.5, iz - 127.5], axis=1).astype(np.float32) + jitter

    vals = pos_w[iz, iy, ix]
    a_init = np.clip(vals / (float(np.percentile(vals, 96.0)) + 1e-6) * 0.28, 0.015, 0.45).astype(np.float32)
    raw_amp = (np.log(np.clip(np.expm1(2.0 * a_init), 1e-4, None)) / 2.0).astype(np.float32)

    print(
        f"  [hybrid-init] Seeded {n_pick:,} structure-tensor 3D Gaussians from 31-tilt WBP in {time.time() - t0:.2f}s "
        f"(median scale={np.median(scales):.2f} vox, planar>0.5: {(planarity > 0.5).mean()*100:.1f}%)"
    )
    return pos, scales, quats, raw_amp


def refine_hybrid_2d_ctf_mps(
    tilts_512: np.ndarray,
    angles_deg: np.ndarray,
    train_idxs: List[int],
    wbp_31: np.ndarray,
    ctf_stack: torch.Tensor,
    device: torch.device,
    num_splats: int = 200000,
    steps: int = 220,
    batch_views: int = 4,
    use_ctf: bool = True,
    label: str = "Hybrid_200k_CTF",
) -> Tuple[np.ndarray, Dict[str, torch.Tensor], np.ndarray, Dict[str, torch.Tensor]]:
    """
    Returns BOTH:
      - (vol_step0, state_step0): exact WBP-initialized 3DGS BEFORE any 2D-tilt optimization
      - (vol_final, state_final): AFTER 2D-tilt CTF+Dose R2-Gaussian refinement!
    """
    H, W, Z = 512, 512, 256
    tilts_t = torch.from_numpy(tilts_512.astype(np.float32)).to(device)

    margin, taper = 44, 32
    w1d = torch.ones(W, device=device)
    w1d[:margin] = 0.0
    w1d[-margin:] = 0.0
    ramp_t = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, taper, device=device)))
    w1d[margin : margin + taper] = ramp_t
    w1d[W - margin - taper : W - margin] = torch.flip(ramp_t, dims=[0])
    win = w1d[:, None] * w1d[None, :]
    win_mask = (win > 0.25).float()

    # Keep ultra-high structural frequencies up to 0.40 cyc/px (~39 Å!) so we preserve WBP's crisp 3-px membranes!
    fy = torch.fft.fftfreq(H, device=device)[:, None]
    fx = torch.fft.rfftfreq(W, device=device)[None, :]
    rr = torch.sqrt(fx * fx + fy * fy)
    hp = 1.0 - torch.exp(-((rr / 0.018) ** 2))
    ramp = torch.pow(torch.clamp(rr / 0.12, min=0.04), 0.45)
    lp = 1.0 / (1.0 + torch.pow(rr / 0.40, 6.0))
    filt_loss = (hp * ramp * lp).float()
    filt_loss = filt_loss / (torch.sqrt(torch.mean(filt_loss * filt_loss)) + 1e-8)

    targets_hp = torch.stack([apply_2d_spectral(tilts_t[i], filt_loss, win) for i in range(len(angles_deg))], dim=0)
    sl_in = slice(margin + taper, -(margin + taper))
    tgt_std = float(targets_hp[:, sl_in, sl_in].std().item()) + 1e-6
    targets_hp = targets_hp / tgt_std

    pred_filters = [filt_loss * ctf_stack[i] for i in range(len(angles_deg))] if use_ctf else [filt_loss for _ in range(len(angles_deg))]
    T_mats = [torch.from_numpy(make_tilt_rot_matrix(float(a), "y")).to(device) for a in angles_deg]
    origin_shift_t = torch.tensor(ORIGIN_SHIFT_XYZ, device=device, dtype=torch.float32)

    init_pos, init_scales, init_quat, init_raw_amp = init_structure_tensor_splats_from_wbp(wbp_31, num_splats=num_splats)

    pos = torch.nn.Parameter(torch.from_numpy(init_pos).to(device))
    log_scale = torch.nn.Parameter(torch.log(torch.from_numpy(init_scales)).to(device))
    quat = torch.nn.Parameter(torch.from_numpy(init_quat).to(device))
    raw_amp = torch.nn.Parameter(torch.from_numpy(init_raw_amp).to(device))

    r2d = 4
    o1 = torch.arange(-r2d, r2d + 1, device=device, dtype=torch.long)
    oy, ox = torch.meshgrid(o1, o1, indexing="ij")
    offsets_2d = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1)

    # Snapshot Step 0 (exact WBP-seeded 3DGS BEFORE any 2D-tilt refinement!)
    with torch.no_grad():
        sc0 = torch.exp(log_scale).clamp(0.72, 2.60)
        Rg0 = quat_xyzw_to_rotmat(quat)
        amp0 = F.softplus(raw_amp, beta=2.0)
        vol_step0 = voxelize_gaussians_3d_512(pos.detach(), sc0, Rg0, amp0, shape_zyx=(Z, H, W), radius=3)
        state_step0 = {
            "pos": pos.detach().clone(), "scales": sc0.clone(), "quat": quat.detach().clone(),
            "Rg": Rg0.clone(), "amp": amp0.clone(), "T_mats": T_mats, "offsets_2d": offsets_2d,
            "origin_shift": origin_shift_t, "ctf_stack": ctf_stack if use_ctf else None, "win": win,
        }

    # Preserve crisp WBP-initialized geometry: gentle position LR + smooth cosine decay + anchor proximity reg!
    pos_anchor = pos.detach().clone()
    base_lrs = [0.065, 0.024, 0.020, 0.065]
    opt = torch.optim.Adam(
        [
            {"params": [pos], "lr": base_lrs[0]},
            {"params": [log_scale], "lr": base_lrs[1]},
            {"params": [quat], "lr": base_lrs[2]},
            {"params": [raw_amp], "lr": base_lrs[3]},
        ]
    )

    rng = np.random.default_rng(707)
    t0 = time.time()
    print(f"\n  [hybrid-mps:{label}] Refining {len(init_pos):,} WBP-init Gaussians on 31 raw 2D tilts ({steps} steps, CTF={use_ctf})...")

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # Smooth cosine LR schedule across the full refinement
        prog = (step - 1) / max(steps - 1, 1)
        lr_mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        cur_batch = batch_views + 2 if step > int(steps * 0.72) else batch_views
        chosen = rng.choice(train_idxs, size=cur_batch, replace=False)

        proj_mse_sum = 0.0
        for ti in chosen:
            p_clamped = torch.stack(
                [pos[:, 0].clamp(-228.0, 228.0), pos[:, 1].clamp(-228.0, 228.0), pos[:, 2].clamp(-96.0, 96.0)],
                dim=-1,
            )
            sc = torch.exp(log_scale).clamp(0.72, 2.60)
            Rg = quat_xyzw_to_rotmat(quat)
            amp_pos = F.softplus(raw_amp, beta=2.0)

            pred_raw = project_gaussians_r2(
                p_clamped, sc, Rg, amp_pos, T_mats[ti], offsets_2d, H, W, chunk=25000, origin_shift=origin_shift_t
            )
            pred_hp = apply_2d_spectral(pred_raw, pred_filters[ti], win) / tgt_std
            diff = (pred_hp - targets_hp[ti]) * win_mask
            loss_v = torch.mean(diff * diff) / cur_batch
            loss_v.backward()
            proj_mse_sum += float(loss_v.item())

        # Physical regularizers: prevent needle collapse, missing-wedge Z-stretching, and noisy background drift
        sc = torch.exp(log_scale).clamp(0.72, 2.60)
        Rg = quat_xyzw_to_rotmat(quat)
        amp_pos = F.softplus(raw_amp, beta=2.0)
        s_max = sc.max(dim=-1).values
        s_min = sc.min(dim=-1).values
        loss_aniso = torch.mean(torch.relu(s_max / (s_min + 1e-5) - 2.6) ** 2)
        z_var = (Rg[:, 2, :] ** 2 * (sc ** 2)).sum(dim=-1)
        xy_var = 0.5 * ((Rg[:, 0, :] ** 2 + Rg[:, 1, :] ** 2) * (sc ** 2)).sum(dim=-1)
        loss_mw_z = torch.mean(torch.relu(z_var / (xy_var + 1e-4) - 1.35) ** 2)
        loss_l1 = torch.mean(amp_pos)
        # Mild elastic anchor so splats refine smoothly up to ~2.5 voxels without tearing continuous bilayers into noise clumps!
        drift = torch.sum((pos - pos_anchor) ** 2, dim=-1)
        loss_anchor = torch.mean(torch.relu(drift - 2.25))
        loss_reg = 0.002 * loss_aniso + 0.005 * loss_mw_z + 0.006 * loss_l1 + 0.0015 * loss_anchor
        loss_reg.backward()
        opt.step()

        if step == 1 or step % 40 == 0 or step == steps:
            if device.type == "mps":
                torch.mps.synchronize()
            print(f"    step {step:3d}/{steps} | hp_mse={proj_mse_sum:.4f} | mean_amp={float(amp_pos.mean().item()):.4f} | {time.time() - t0:.1f}s")

    with torch.no_grad():
        p_final = torch.stack(
            [pos[:, 0].clamp(-228.0, 228.0), pos[:, 1].clamp(-228.0, 228.0), pos[:, 2].clamp(-96.0, 96.0)],
            dim=-1,
        )
        sc_final = torch.exp(log_scale).clamp(0.72, 2.60)
        Rg_final = quat_xyzw_to_rotmat(quat)
        amp_final = F.softplus(raw_amp, beta=2.0).detach()
        t_vox = time.time()
        vol_final = voxelize_gaussians_3d_512(p_final, sc_final, Rg_final, amp_final, shape_zyx=(Z, H, W), radius=3)
        print(f"    [voxelize] Evaluated {len(init_pos):,} splats onto 256x512x512 in {time.time() - t_vox:.2f}s")

    state_final = {
        "pos": p_final.detach(),
        "scales": sc_final.detach(),
        "quat": (quat.detach() / (torch.linalg.norm(quat.detach(), dim=-1, keepdim=True) + 1e-8)),
        "Rg": Rg_final.detach(),
        "amp": amp_final.detach(),
        "T_mats": T_mats,
        "offsets_2d": offsets_2d,
        "origin_shift": origin_shift_t,
        "ctf_stack": ctf_stack if use_ctf else None,
        "win": win,
    }
    return vol_final, state_final, vol_step0, state_step0


def evaluate_confounder_free(
    name: str,
    vol_full: np.ndarray,
    tilts_512: np.ndarray,
    angles_deg: np.ndarray,
    held_out: List[int],
    mem_crop: np.ndarray,
    gt_picks: List[dict],
    gs_state: Optional[Dict] = None,
    ctf_stack_for_vol: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Strictly confounder-free evaluator:
      - Held-out FRC uses identical lamella Z-slab support (z in [32, 224]) for ALL volume baselines!
      - 3D biology uses scale-invariant MemBrain ROC-AUC, ATP hit%, Ribosome hit%, and in-lamella Z/X!
    """
    H, W = 512, 512
    margin = 56
    sl = slice(margin, -margin)

    # Apply exact same lamella Z-slab mask to volume baselines before forward-projecting!
    vol_slab = mask_lamella_slab(vol_full, 32, 224) if gs_state is None else vol_full

    frc_mid, frc_hi, frc_ult = [], [], []
    for ti in held_out:
        tgt = tilts_512[ti]
        if gs_state is not None:
            with torch.no_grad():
                pred_t = project_gaussians_r2(
                    gs_state["pos"], gs_state["scales"], gs_state["Rg"], gs_state["amp"],
                    gs_state["T_mats"][ti], gs_state["offsets_2d"], H, W, chunk=25000,
                    origin_shift=gs_state.get("origin_shift"),
                )
                if gs_state.get("ctf_stack") is not None:
                    pred_t = apply_2d_spectral(pred_t, gs_state["ctf_stack"][ti], gs_state["win"])
                pred = pred_t.cpu().numpy()
        else:
            pred = forward_project_vol_512(vol_slab, float(angles_deg[ti]), axis="y", rot_sign=-1.0, apply_origin_shift=True)
            if ctf_stack_for_vol is not None:
                win = np.outer(np.hanning(H), np.hanning(W))
                pred = np.fft.irfft2(np.fft.rfft2((pred - pred.mean()) * win) * ctf_stack_for_vol[ti], s=(H, W)).astype(np.float32)

        frc_mid.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.02, 0.14))
        frc_hi.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.14, 0.30))
        frc_ult.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.30, 0.44))

    # 3D mitochondrion crop metrics (exact 160x240x240 cell_10301 crop)
    crop = vol_full[57:217, 170:410, 170:410]
    ring = ndimage.binary_dilation(mem_crop, iterations=12) & (~ndimage.binary_dilation(mem_crop, iterations=4))
    cnr_mem = float((crop[mem_crop].mean() - crop[ring].mean()) / (crop[ring].std() + 1e-8))

    rng = np.random.default_rng(0)
    vm = rng.choice(crop[mem_crop], size=min(12000, int(mem_crop.sum())), replace=False)
    vb = rng.choice(crop[ring], size=min(12000, int(ring.sum())), replace=False)
    order = np.argsort(np.concatenate([vm, vb]))
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    auc_mem = float((ranks[: len(vm)].mean() - (len(vm) - 1) / 2.0) / len(vb))

    def pick_stats(cname: str, r_in: int, r_out: int) -> Tuple[float, float]:
        sZ, sY, sX = crop.shape
        ins, outs = [], []
        for pk in gt_picks:
            if pk["class_name"] != cname:
                continue
            px, py, pz = [int(round(v)) for v in pk["subvol_vox"]]
            if pz - r_out < 0 or pz + r_out >= sZ or py - r_out < 0 or py + r_out >= sY or px - r_out < 0 or px + r_out >= sX:
                continue
            p = crop[pz - r_out : pz + r_out + 1, py - r_out : py + r_out + 1, px - r_out : px + r_out + 1]
            c = p[r_out - r_in : r_out + r_in + 1, r_out - r_in : r_out + r_in + 1, r_out - r_in : r_out + r_in + 1]
            ins.append(float(c.mean()))
            outs.append(float(p.mean()))
        bg_std = float(np.std(crop)) + 1e-8
        return float((np.mean(ins) - np.mean(outs)) / bg_std), float(np.mean([a > b for a, b in zip(ins, outs)]))

    atp_snr, atp_hit = pick_stats("atp_synthase", 3, 9)
    ribo_snr, ribo_hit = pick_stats("cytosolic_ribosome", 4, 11)

    # In-lamella Ribosome Z/X ratio (true un-clamped missing-wedge test!)
    z_profs, x_profs = [], []
    for pk in gt_picks:
        if pk["class_name"] != "cytosolic_ribosome":
            continue
        px, py, pz = [int(round(v)) for v in pk["subvol_vox"]]
        if 12 <= pz < 148 and 12 <= py < 228 and 12 <= px < 228:
            z_profs.append(crop[pz - 10 : pz + 11, py - 2 : py + 3, px - 2 : px + 3].mean(axis=(1, 2)))
            x_profs.append(crop[pz - 2 : pz + 3, py - 2 : py + 3, px - 10 : px + 11].mean(axis=(0, 1)))
    zp = np.clip(np.mean(z_profs, axis=0) - np.percentile(np.mean(z_profs, axis=0), 20), 0, None)
    xp = np.clip(np.mean(x_profs, axis=0) - np.percentile(np.mean(x_profs, axis=0), 20), 0, None)
    ax = np.arange(-10, 11)
    zx_ratio = math.sqrt(float((zp * ax * ax).sum() / (zp.sum() + 1e-8))) / (math.sqrt(float((xp * ax * ax).sum() / (xp.sum() + 1e-8))) + 1e-6)

    res = {
        "name": name,
        "frc_mid": round(float(np.mean(frc_mid)), 4),
        "frc_hi": round(float(np.mean(frc_hi)), 4),
        "frc_ult": round(float(np.mean(frc_ult)), 4),
        "mem_auc": round(auc_mem, 4),
        "mem_cnr": round(cnr_mem, 3),
        "atp_snr": round(atp_snr, 3),
        "atp_hit_pct": round(atp_hit * 100.0, 1),
        "ribo_snr": round(ribo_snr, 3),
        "ribo_hit_pct": round(ribo_hit * 100.0, 1),
        "ribo_zx": round(zx_ratio, 2),
    }
    print(
        f"  [{name:32s}] FRC m={res['frc_mid']:+.3f} h={res['frc_hi']:+.3f} u={res['frc_ult']:+.3f} "
        f"| MemAUC={res['mem_auc']:.3f} CNR={res['mem_cnr']:+.2f} "
        f"| ATP={res['atp_snr']:+.3f}({res['atp_hit_pct']:4.1f}%) "
        f"| Ribo={res['ribo_snr']:+.3f}({res['ribo_hit_pct']:5.1f}%) | Z/X={res['ribo_zx']:.2f}"
    )
    return res


def save_hybrid_contact_sheet(vols: List[Tuple[str, np.ndarray]], dest: Path):
    tiles_xy, tiles_xz = [], []
    W_tile = 340
    for title, v in vols:
        xy = v[129:136, 170:410, 170:410].mean(axis=0)
        # Zoom XZ into the lamella region (z in [24, 232], x in [120, 440]) so membrane sharpness is unmistakable!
        xz = v[24:232, 286:294, 120:440].mean(axis=1)

        xy_img = Image.fromarray(norm_u8(xy, 2.0, 99.0), mode="L").resize((W_tile, W_tile), Image.Resampling.BICUBIC)
        xz_img = Image.fromarray(norm_u8(xz, 2.0, 99.0), mode="L").resize((W_tile, 220), Image.Resampling.BICUBIC)

        bar_xy = Image.new("RGB", (W_tile, W_tile + 26), (14, 20, 32))
        bar_xy.paste(xy_img.convert("RGB"), (0, 26))
        ImageDraw.Draw(bar_xy).text((8, 6), f"{title} — Mito XY", fill=(130, 235, 255))

        bar_xz = Image.new("RGB", (W_tile, 220 + 26), (14, 20, 32))
        bar_xz.paste(xz_img.convert("RGB"), (0, 26))
        ImageDraw.Draw(bar_xz).text((8, 6), f"{title} — Lamella XZ", fill=(255, 198, 96))

        tiles_xy.append(np.array(bar_xy))
        tiles_xz.append(np.array(bar_xz))

    sheet = np.vstack([np.hstack(tiles_xy), np.hstack(tiles_xz)])
    Image.fromarray(sheet).save(dest)
    print(f"  [saved] Confounder-Free Hybrid A/B Sheet -> {dest}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats", type=int, default=200000)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--require-mps", action="store_true")
    args = parser.parse_args()

    device = pick_device(require_mps=args.require_mps)
    print(f"=== Strict Confounder-Free WBP-Init -> 2D-Tilt CTF Refinement (200k splats, device={device}) ===")

    tilts_512, angles_deg, aln_params = prepare_aligned_tilts_512()
    ctf_rows = parse_ctf_and_dose(aln_params)
    ctf_with_dose = build_ctf_rfft2_stack(ctf_rows, 512, 512, PIXEL_A_512, device, include_dose=True, b_factor_a2=400.0)
    ctf_np = ctf_with_dose.cpu().numpy()

    with mrcfile.open(OFFICIAL_WBP_MRC, permissive=True) as mrc:
        wbp_raw = np.array(mrc.data, dtype=np.float32)
    wbp_official = -((wbp_raw - float(wbp_raw.mean())) / (float(wbp_raw.std()) + 1e-8))
    wbp_off_sm = ndimage.gaussian_filter(wbp_official, sigma=1.2)

    with mrcfile.open(MEMBRAIN_MRC, permissive=True) as mm:
        mem_crop = (np.array(mm.data)[57:217, 170:410, 170:410] > 0)
    gt_picks = json.loads(MANIFEST_10301.read_text(encoding="utf-8")).get("ground_truth_picks", [])

    train_idxs = [i for i in range(len(angles_deg)) if i not in HELD_OUT_IDXS]

    # 1. Strictly zero-leakage 31-tilt WBP baselines (raw, Gauss-smoothed, and 3D Wiener CTF-deconvolved!)
    wbp_31 = reconstruct_wbp_512(tilts_512, angles_deg, train_idxs, gs_sign=1.0, device=device)
    wbp_31_sm = ndimage.gaussian_filter(wbp_31, sigma=1.25)
    wbp_31_wiener = wiener_deconv_3d(wbp_31)

    # 2. Hybrid WBP-Init -> 2D-Tilt CTF+Dose R2-Gaussian Refinement (200k splats!)
    vol_hyb_ctf, state_hyb_ctf, vol_step0, state_step0 = refine_hybrid_2d_ctf_mps(
        tilts_512, angles_deg, train_idxs, wbp_31, ctf_with_dose, device,
        num_splats=args.splats, steps=args.steps, use_ctf=True, label="Hybrid_200k_CTF+Dose",
    )

    # 3. Also test Hybrid WBP-Init -> 2D-Tilt WITHOUT CTF (isolates CTF's exact contribution on top of WBP-Init!)
    vol_hyb_noctf, state_hyb_noctf, _, _ = refine_hybrid_2d_ctf_mps(
        tilts_512, angles_deg, train_idxs, wbp_31, ctf_with_dose, device,
        num_splats=args.splats, steps=args.steps, use_ctf=False, label="Hybrid_200k_NoCTF",
    )

    print("\n=== Confounder-Free 512x512 Benchmark Results (Matched Lamella Slab + Scale-Invariant Metrics) ===")
    results = [
        evaluate_confounder_free("Oracle: Official WBP 35t+G(1.2)", wbp_off_sm, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks),
        evaluate_confounder_free("31-Tilt WBP (raw, slab-masked)", wbp_31, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks),
        evaluate_confounder_free("31-Tilt WBP + Gauss(1.25)", wbp_31_sm, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks),
        evaluate_confounder_free("31-Tilt WBP + 3D Wiener CTF", wbp_31_wiener, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, ctf_stack_for_vol=ctf_np),
        evaluate_confounder_free("Step 0: WBP-Init 200k 3DGS", vol_step0, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, gs_state=state_step0),
        evaluate_confounder_free("Hybrid 200k -> 2D-Tilt (No CTF)", vol_hyb_noctf, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, gs_state=state_hyb_noctf),
        evaluate_confounder_free("Hybrid 200k -> 2D-Tilt (+CTF)", vol_hyb_ctf, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks, gs_state=state_hyb_ctf),
    ]

    (EXP_DIR / "ab_metrics_512_hybrid.json").write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    # Save checkpoints & 160x240x240 mito crops for optional CryoSplat v0.6 export
    for tag, st, vol in [("hybrid_ctf", state_hyb_ctf, vol_hyb_ctf), ("hybrid_noctf", state_hyb_noctf, vol_hyb_noctf)]:
        torch.save(
            {"pos": st["pos"].cpu(), "scales": st["scales"].cpu(), "quat": st["quat"].cpu(), "amp": st["amp"].cpu()},
            EXP_DIR / f"ckpt_512_{tag}.pt",
        )
        np.save(EXP_DIR / f"mito_crop_512_{tag}.npy", vol[57:217, 170:410, 170:410].astype(np.float32))

    save_hybrid_contact_sheet(
        [
            ("Oracle WBP 35t+G(1.2)", wbp_off_sm),
            ("31t WBP+G(1.25)", wbp_31_sm),
            ("31t WBP+Wiener CTF", wbp_31_wiener),
            ("Hybrid 200k (NoCTF)", vol_hyb_noctf),
            ("Hybrid 200k (+CTF)", vol_hyb_ctf),
        ],
        EXP_DIR / "ab_results_sheet_512_hybrid.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
