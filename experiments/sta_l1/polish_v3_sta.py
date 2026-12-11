#!/usr/bin/env python3
"""
Lane A v3 — Astra-Style Final High-Res Polish:
  1. cytosolic_ribosome (C1, N=452): Locks in Gate-Final-verified z_sign=+1.0 (3D-CTF) and unlocks
     alignment through the 3rd coherent Thon lobe (16.9 Å) for 2 ultra-fine Mini-M polish rounds.
  2. atp_synthase (C2-Z empirically verified dimer, N=804 -> 1,608 asymmetric units!):
     Applies exact C2-Z symmetrization strictly within each independent Gold-Standard half-set
     (Zero Half-A/Half-B leakage!) + unlocks 2nd Thon lobe (21.9 Å) alignment + tests ThonFit35 vs CTFFIND4.
  3. Fixes Rosenthal-Henderson C_ref post-processing to preserve coherent multi-lobe Thon signal
     while cleanly zeroing past the last real 0.143 crossing (and gentle sculpted B-factor sharpening).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import mrcfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STA_DIR = ROOT / "experiments" / "sta_l1"
sys.path.insert(0, str(STA_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "tilt_ab"))

from run_tilt_512_ctf import make_tilt_rot_matrix
from run_subtilt_sta import PIXEL_A_L1, extract_subtilt_patches
from run_subtilt_sta_v2 import (
    build_spherical_mask,
    compute_chen_solvent_fsc,
    compute_ctf_pack_v2,
    compute_fsc_pair,
    load_fixed_picks,
    load_v2_data,
    m_style_refine_half_set,
    reconstruct_3d_fourier_v2,
)


def symmetrize_c2_z(vol: np.ndarray) -> np.ndarray:
    """Exact C2 symmetry around Z passing through box center index B//2 (zero interpolation blur!)."""
    r180 = np.roll(np.roll(vol[:, ::-1, ::-1], 1, axis=1), 1, axis=2)
    return (0.5 * (vol + r180)).astype(np.float32)


def crossing_first_and_last(freqs: np.ndarray, fsc: np.ndarray, thr: float = 0.143) -> Tuple[float, float]:
    """Return (first_crossing_A, last_coherent_lobe_crossing_A) so Thon-zero dips are reported transparently."""
    # First crossing
    first_a = float(2.0 * PIXEL_A_L1)
    for i in range(len(fsc)):
        if fsc[i] < thr:
            if i == 0:
                first_a = float(1.0 / max(freqs[0], 1e-5))
            else:
                f0, f1 = float(fsc[i - 1]), float(fsc[i])
                t = (f0 - thr) / max(f0 - f1, 1e-6)
                first_a = float(1.0 / max(float(freqs[i - 1]) + t * float(freqs[i] - freqs[i - 1]), 1e-5))
            break
    # Last coherent crossing: highest frequency where >= 2 consecutive shells (or strong lobe >= thr+0.02) sit above thr
    last_idx = 0
    for i in range(len(fsc)):
        if fsc[i] >= thr and (
            (i > 0 and fsc[i - 1] >= thr)
            or (i + 1 < len(fsc) and fsc[i + 1] >= thr)
            or (fsc[i] >= thr + 0.04)
        ):
            last_idx = i
    if last_idx + 1 < len(fsc):
        f0, f1 = float(fsc[last_idx]), float(fsc[last_idx + 1])
        t = (f0 - thr) / max(f0 - f1, 1e-6)
        last_a = float(1.0 / max(float(freqs[last_idx]) + t * float(freqs[last_idx + 1] - freqs[last_idx]), 1e-5))
    else:
        last_a = float(1.0 / max(freqs[last_idx], 1e-5))
    return first_a, min(first_a, last_a)


def postprocess_multilobe_cref(
    half_a: np.ndarray,
    half_b: np.ndarray,
    freqs: np.ndarray,
    fsc: np.ndarray,
    b_sharp: float = -100.0,
    pixel_a: float = PIXEL_A_L1,
    mask_radius_frac: float = 0.36,
) -> np.ndarray:
    """
    Rosenthal-Henderson C_ref FSC-weighted sharpening that preserves genuine coherent higher Thon lobes
    (stopping strictly at the last coherent 0.143 crossing + smooth cosine roll-off -> zero noise amplification!).
    """
    avg = 0.5 * (half_a + half_b)
    B = avg.shape[0]
    fz = np.fft.fftfreq(B, d=pixel_a)[:, None, None]
    fy = np.fft.fftfreq(B, d=pixel_a)[None, :, None]
    fx = np.fft.rfftfreq(B, d=pixel_a)[None, None, :]
    k = np.sqrt(fx * fx + fy * fy + fz * fz)

    _, last_a = crossing_first_and_last(freqs, fsc, 0.143)
    k_cut = 1.0 / max(last_a, 2.05 * pixel_a)

    f_clean = np.clip(fsc, 0.0, 1.0).copy()
    # Smoothly zero past k_cut so outer noise shells are identically zero
    for i, fr in enumerate(freqs):
        if fr > k_cut * 1.08:
            f_clean[i] = 0.0
        elif fr > k_cut * 0.96:
            t = (fr - k_cut * 0.96) / max(k_cut * 0.12, 1e-6)
            f_clean[i] *= 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, t))))

    c_ref_1d = np.sqrt(2.0 * f_clean / (1.0 + f_clean + 1e-8))
    f_arr = np.concatenate([[0.0], freqs, [0.5 / pixel_a]])
    c_arr = np.concatenate([[1.0], c_ref_1d, [0.0]])
    c_ref_3d = np.interp(k, f_arr, c_arr).astype(np.float32)

    sharp = np.minimum(np.exp(-0.25 * b_sharp * (k * k)).astype(np.float32), 5.0)
    out = np.fft.irfftn(np.fft.rfftn(avg) * (c_ref_3d * sharp), s=avg.shape, axes=(0, 1, 2)).astype(np.float32)

    sm = build_spherical_mask(B, mask_radius_frac + 0.03, 0.06)
    bg = float(out[sm < 0.05].mean())
    return ((out - bg) * sm).astype(np.float32)


def polish_target(
    tilts,
    angles_deg,
    ctf_meta,
    ctf_thon,
    manifest,
    class_name: str,
    sym_c2: bool,
    k_align_res_a: float,
    mask_radius_frac: float,
    b_sharp: float,
):
    t0 = time.time()
    box = 112
    print(f"\n{'='*76}", flush=True)
    print(f"=== Lane A v3 Final Polish: {class_name} (sym={'C2-Z' if sym_c2 else 'C1'}, k_align={k_align_res_a:.1f} Å) ===", flush=True)
    print(f"{'='*76}", flush=True)

    pos_2048, _ = load_fixed_picks(manifest, class_name)
    N = pos_2048.shape[0]
    v2_npz = np.load(STA_DIR / f"sta_l1_v2_{class_name}_refined_params.npz")
    cur_rot = torch.from_numpy(v2_npz["rot_mats"])
    cur_shifts = torch.from_numpy(v2_npz["shifts_2d"])
    cur_df_off = torch.from_numpy(v2_npz["df_offsets"])
    cur_pw = torch.from_numpy(v2_npz["particle_weights"])

    patches_np, z_beam_np, valid_np = extract_subtilt_patches(tilts, angles_deg, pos_2048, box=box)
    patches_t = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    T_tilts = torch.from_numpy(np.stack([make_tilt_rot_matrix(float(a), "y") for a in angles_deg], axis=0))
    tilt_w = torch.from_numpy(np.cos(np.radians(angles_deg)).astype(np.float32).clip(0.25, 1.0))

    ha_idx = np.arange(0, N, 2, dtype=np.int64)
    hb_idx = np.arange(1, N, 2, dtype=np.int64)
    sph_mask = build_spherical_mask(box, mask_radius_frac, 0.06)

    def recon_pair(rot_use, sh_use, pw_use, ctf_use, apply_c2: bool):
        ha = reconstruct_3d_fourier_v2(patches_t, valid_t, rot_use, T_tilts, ctf_use, ha_idx, particle_shifts_2d=sh_use, particle_weights=pw_use, tilt_weights=tilt_w)
        hb = reconstruct_3d_fourier_v2(patches_t, valid_t, rot_use, T_tilts, ctf_use, hb_idx, particle_shifts_2d=sh_use, particle_weights=pw_use, tilt_weights=tilt_w)
        if apply_c2:
            ha = symmetrize_c2_z(ha)
            hb = symmetrize_c2_z(hb)
        return ha, hb

    # Gate A: Compare ThonFit35 vs CTFFIND4 (with verified z_sign=+1.0) + C1 vs C2-Z!
    best_cfg = (-1e9, None)
    for cname_ctf, rows in [("ThonFit35", ctf_thon), ("CTFFIND4", ctf_meta)]:
        ctf_p = compute_ctf_pack_v2(rows, z_beam_t, box, z_sign=+1.0, df_particle_offset_a=cur_df_off, dose_scale=1.0)
        ha_c1, hb_c1 = recon_pair(cur_rot, cur_shifts, cur_pw, ctf_p, apply_c2=False)
        fr, fs_c1, r1_c1, _ = compute_fsc_pair(ha_c1, hb_c1, sph_mask)
        f_first_c1, f_last_c1 = crossing_first_and_last(fr, fs_c1, 0.143)
        area_c1 = float(np.mean(fs_c1[:36]))
        print(f"  [Gate A] {cname_ctf:10s} C1  -> first={f_first_c1:5.1f} Å | last_lobe={f_last_c1:5.1f} Å | area36={area_c1:+.4f}", flush=True)
        if not sym_c2:
            if area_c1 > best_cfg[0]:
                best_cfg = (area_c1, (cname_ctf, rows, False, ha_c1, hb_c1, fr, fs_c1, f_first_c1, f_last_c1))
        else:
            ha_c2, hb_c2 = symmetrize_c2_z(ha_c1), symmetrize_c2_z(hb_c1)
            fr2, fs_c2, _, _ = compute_fsc_pair(ha_c2, hb_c2, sph_mask)
            f_first_c2, f_last_c2 = crossing_first_and_last(fr2, fs_c2, 0.143)
            area_c2 = float(np.mean(fs_c2[:36]))
            print(f"  [Gate A] {cname_ctf:10s} C2Z -> first={f_first_c2:5.1f} Å | last_lobe={f_last_c2:5.1f} Å | area36={area_c2:+.4f} (gain={area_c2-area_c1:+.4f}!)", flush=True)
            if area_c2 > best_cfg[0]:
                best_cfg = (area_c2, (cname_ctf, rows, True, ha_c2, hb_c2, fr2, fs_c2, f_first_c2, f_last_c2))

    best_area, (best_ctf_name, best_rows, use_c2, ha, hb, freqs, fsc, r_first, r_last) = best_cfg
    print(f"  >>> Start v3 polish: {best_ctf_name} | sym={'C2-Z' if use_c2 else 'C1'} | first={r_first:.1f} Å | last_lobe={r_last:.1f} Å | area36={best_area:+.4f} <<<", flush=True)

    cur_ctf = compute_ctf_pack_v2(best_rows, z_beam_t, box, z_sign=+1.0, df_particle_offset_a=cur_df_off, dose_scale=1.0)

    # 2 ultra-fine polish rounds with unlocked multi-lobe alignment bandwidth!
    polish_sched = [
        (1.2, 1.8, True, 1200.0),
        (0.55, 1.2, True, 600.0),
    ]
    for rnd, (ang_s, sh_m, do_df, df_rng) in enumerate(polish_sched, 1):
        tr = time.time()
        print(f"\n  [Polish {rnd}/2] ang=±{ang_s}°, sh=±{sh_m}px, df=±{df_rng:.0f}Å, k_align={k_align_res_a:.1f}Å...", flush=True)
        sh_a, rot_a, df_a, cc_a, st_a = m_style_refine_half_set(
            ha, patches_t, valid_t, pos_2048, cur_rot, T_tilts, cur_ctf, ha_idx, cur_shifts,
            fsc_res_a=k_align_res_a, mask_radius_frac=mask_radius_frac, max_shift_px=sh_m,
            angle_step_deg=ang_s, use_affine_warp=True, refine_angles=True,
            refine_defocus=do_df, defocus_range_a=df_rng,
        )
        sh_b, rot_b, df_b, cc_b, st_b = m_style_refine_half_set(
            hb, patches_t, valid_t, pos_2048, cur_rot, T_tilts, cur_ctf, hb_idx, cur_shifts,
            fsc_res_a=k_align_res_a, mask_radius_frac=mask_radius_frac, max_shift_px=sh_m,
            angle_step_deg=ang_s, use_affine_warp=True, refine_angles=True,
            refine_defocus=do_df, defocus_range_a=df_rng,
        )
        cand_sh = cur_shifts.clone(); cand_sh[ha_idx] = sh_a; cand_sh[hb_idx] = sh_b
        cand_rot = cur_rot.clone(); cand_rot[ha_idx] = rot_a; cand_rot[hb_idx] = rot_b
        cand_df = cur_df_off.clone()
        cand_df[ha_idx] = (cur_df_off[ha_idx] + df_a).clamp(-3500.0, 3500.0)
        cand_df[hb_idx] = (cur_df_off[hb_idx] + df_b).clamp(-3500.0, 3500.0)
        cand_pw = cur_pw.clone()
        for idxs_h, cc_h in ((ha_idx, cc_a), (hb_idx, cc_b)):
            p10 = float(torch.quantile(cc_h, 0.10).item())
            p80 = float(torch.quantile(cc_h, 0.80).item())
            cand_pw[idxs_h] = torch.clamp((cc_h - p10) / max(p80 - p10, 1e-4), 0.10, 1.0)

        cand_ctf = compute_ctf_pack_v2(best_rows, z_beam_t, box, z_sign=+1.0, df_particle_offset_a=cand_df, dose_scale=1.0)
        ha_n, hb_n = recon_pair(cand_rot, cand_sh, cand_pw, cand_ctf, apply_c2=use_c2)
        fr_n, fs_n, _, _ = compute_fsc_pair(ha_n, hb_n, sph_mask)
        f_first_n, f_last_n = crossing_first_and_last(fr_n, fs_n, 0.143)
        area_n = float(np.mean(fs_n[:36]))
        print(f"    Polish {rnd} ({time.time() - tr:.1f}s): first={f_first_n:.1f} Å | last_lobe={f_last_n:.1f} Å | area36={area_n:+.4f} (prev {best_area:+.4f})", flush=True)
        if area_n > best_area + 0.0008 or f_last_n < r_last - 0.25:
            ha, hb, freqs, fsc, r_first, r_last, best_area = ha_n, hb_n, fr_n, fs_n, f_first_n, f_last_n, area_n
            cur_shifts, cur_rot, cur_df_off, cur_pw, cur_ctf = cand_sh, cand_rot, cand_df, cand_pw, cand_ctf
            print(f"    [ACCEPTED] -> last_lobe={r_last:.1f} Å, area36={best_area:+.4f}!", flush=True)
        else:
            print(f"    [REVERTED] Kept converged map (last_lobe={r_last:.1f} Å)!", flush=True)

    # Compute honest Chen-corrected solvent-masked FSC!
    freqs_s, fsc_solv, r143_solv_first, r500_solv, _ = compute_chen_solvent_fsc(ha, hb, mask_radius_frac)
    _, r143_solv_last = crossing_first_and_last(freqs_s, fsc_solv, 0.143)
    _, _, _, r500_sph = compute_fsc_pair(ha, hb, sph_mask)

    print(f"\n  >>> V3 FINAL {class_name} ({time.time() - t0:.1f}s):", flush=True)
    print(f"      Spherical-Mask Gold-Standard FSC 0.143 : first={r_first:.1f} Å | coherent_lobe={r_last:.1f} Å (FSC_0.5={r500_sph:.1f} Å)", flush=True)
    print(f"      Chen Solvent-Mask Gold-Standard FSC 0.143: first={r143_solv_first:.1f} Å | coherent_lobe={r143_solv_last:.1f} Å (FSC_0.5={r500_solv:.1f} Å)", flush=True)

    final_map = postprocess_multilobe_cref(ha, hb, freqs_s, fsc_solv, b_sharp=b_sharp, mask_radius_frac=mask_radius_frac)

    stem = f"sta_l1_v3_{class_name}"
    for tag, arr in [("halfA", ha), ("halfB", hb), ("sharpened", final_map)]:
        with mrcfile.new(STA_DIR / f"{stem}_{tag}.mrc", overwrite=True) as mrc:
            mrc.set_data(arr.astype(np.float32))
            mrc.voxel_size = PIXEL_A_L1
    np.savez_compressed(
        STA_DIR / f"{stem}_refined_params.npz",
        rot_mats=cur_rot.cpu().numpy(),
        shifts_2d=cur_shifts.cpu().numpy(),
        df_offsets=cur_df_off.cpu().numpy(),
        particle_weights=cur_pw.cpu().numpy(),
    )
    summary = {
        "class_name": class_name,
        "symmetry": "C2" if use_c2 else "C1",
        "num_particles": N,
        "effective_asymmetric_units": N * (2 if use_c2 else 1),
        "pixel_a": PIXEL_A_L1,
        "nyquist_a": 2.0 * PIXEL_A_L1,
        "box_px": box,
        "ctf_source": best_ctf_name,
        "z_beam_3dctf_sign": 1.0,
        "spherical_fsc_0143_first_a": round(r_first, 2),
        "spherical_fsc_0143_lobe_a": round(r_last, 2),
        "spherical_fsc_0500_a": round(r500_sph, 2),
        "solvent_chen_fsc_0143_first_a": round(r143_solv_first, 2),
        "solvent_chen_fsc_0143_lobe_a": round(r143_solv_last, 2),
        "solvent_chen_fsc_0500_a": round(r500_solv, 2),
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
    torch.set_num_threads(6)
    tilts, angles_deg, ctf_meta, ctf_thon, manifest = load_v2_data()
    res_ribo = polish_target(
        tilts, angles_deg, ctf_meta, ctf_thon, manifest,
        class_name="cytosolic_ribosome", sym_c2=False, k_align_res_a=15.0,
        mask_radius_frac=0.35, b_sharp=-105.0,
    )
    res_atp = polish_target(
        tilts, angles_deg, ctf_meta, ctf_thon, manifest,
        class_name="atp_synthase", sym_c2=True, k_align_res_a=18.5,
        mask_radius_frac=0.33, b_sharp=-110.0,
    )
    print("\n=== Lane A v3 Final Polish Summary ===", flush=True)
    for r in (res_ribo, res_atp):
        print(
            f"  {r['class_name']:20s} ({r['symmetry']}, {r['effective_asymmetric_units']:4d} ASU): "
            f"Spherical={r['spherical_fsc_0143_first_a']:.1f} Å (lobe {r['spherical_fsc_0143_lobe_a']:.1f} Å) | "
            f"Chen Solvent={r['solvent_chen_fsc_0143_first_a']:.1f} Å (lobe {r['solvent_chen_fsc_0143_lobe_a']:.1f} Å, FSC0.5={r['solvent_chen_fsc_0500_a']:.1f} Å)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
