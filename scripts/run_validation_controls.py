#!/usr/bin/env python3
"""
Complete local validation & negative-control suite for Tier 4 (CZI 10455 PP7 VLP @ 1.500 Å/px).

Runs directly from public tilt images (`raw_tilts_l0_31x4096x4096.npy`), committed checkpoints
(`pp7_l0_ann101_I1_refined_params.npz`), and external crystal assembly (`1DWN-assembly1.cif`) to verify:

  1. Three explicit half-map FSC masks on unsharpened Half-A / Half-B:
       - Whole-box truly unmasked (no real-space mask)
       - Soft hollow capsid-shell mask (r in [88, 161] Å)
       - Chen et al. (2013) high-res phase-randomization-corrected protein envelope
  2. Three reconstructions on the exact same 15 central tilts, verified CTF, frequency limit, and I1 symmetry:
       - Deposited Ann 101 starting poses (zero shifts, zero defocus offsets, unit weights)
       - Published refined parameters (exact replay verification)
       - Within-half orientation-shuffle negative control (final orientations shuffled within Half-A and Half-B)
  3. Opposite-half detector-box overlap diagnostic across all valid projected patches (256-px box width).
  4. Symmetry-only external 1DWN crystal registration (pure algebraic alignment of 1DWN's 2-fold & 5-fold
     symmetry axes onto I1; ZERO density fitting or translation search) evaluated against unsharpened
     Half-A, Half-B, and Mean maps (original and Z-inverted hands) at both FSC 0.143 and FSC 0.5.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import mrcfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PP7_DIR = ROOT / "experiments" / "sta_sub5_pp7"
STA_DIR = ROOT / "experiments" / "sta_l1"
TILT_DIR = ROOT / "experiments" / "tilt_ab"
sys.path.insert(0, str(PP7_DIR))
sys.path.insert(0, str(STA_DIR))
sys.path.insert(0, str(TILT_DIR))

from icosahedral_sym import get_icosahedral_groups
from run_sub5_pp7_l0 import (
    PX_L0,
    build_capsid_shell_mask,
    build_i1_v4_cosets,
    compute_chen_capsid_fsc,
    compute_fsc_pair,
    extract_l0_compact_patches,
    reconstruct_l0_i1,
)
from verify_geom_and_sym_bin2 import (
    build_raw_camera_matrices,
    compute_ctf_pack_raw,
    load_aretomo_local_patches,
    load_pp7_picks,
    project_3d_to_raw_2d,
)
from validate_and_render_sta import parse_mmcif_heavy_atoms, rasterize_atoms_to_grid


def crossing_from_curve(freqs: np.ndarray, vals: np.ndarray, thr: float, first: bool = True) -> float:
    out = 999.0
    for i in range(len(vals) - 1):
        if vals[i] >= thr and vals[i + 1] < thr:
            frac = (vals[i] - thr) / max(vals[i] - vals[i + 1], 1e-12)
            inv = float(freqs[i]) + frac * float(freqs[i + 1] - freqs[i])
            out = float(1.0 / max(inv, 1e-6))
            if first:
                return out
    return out


def compute_unmasked_fsc_curve(ha: np.ndarray, hb: np.ndarray, pixel_a: float = PX_L0):
    """Whole-box FSC with zero real-space masking (matches shell bin indexing of compute_fsc_pair)."""
    N = ha.shape[0]
    FA = np.fft.rfftn(ha.astype(np.float64))
    FB = np.fft.rfftn(hb.astype(np.float64))
    kz = np.fft.fftfreq(N)[:, None, None]
    ky = np.fft.fftfreq(N)[None, :, None]
    kx = np.fft.rfftfreq(N)[None, None, :]
    r_bin = np.round(np.sqrt(kx**2 + ky**2 + kz**2) * N).astype(np.int32)
    freqs, vals = [], []
    for b in range(1, N // 2):
        m = r_bin == b
        num = np.real(np.sum(FA[m] * np.conj(FB[m])))
        den = np.sqrt(np.sum(np.abs(FA[m])**2) * np.sum(np.abs(FB[m])**2)) + 1e-12
        freqs.append(b / (N * pixel_a))
        vals.append(float(num / den))
    freqs = np.array(freqs, dtype=np.float64)
    vals = np.array(vals, dtype=np.float64)
    return freqs, vals


def symmetry_only_1dwn_rotation(cif_path: Path) -> tuple[np.ndarray, float]:
    """
    Pure algebraic alignment of 1DWN-assembly1.cif's crystallographic icosahedral symmetry axes
    onto standard I1 (Heymann & Belnap 2005). Uses ZERO experimental density voxels.
    """
    chains: dict[str, list[tuple[float, float, float]]] = {}
    for ln in cif_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM "):
            toks = ln.split()
            if toks[3] == "CA":
                chains.setdefault(toks[6], []).append((float(toks[10]), float(toks[11]), float(toks[12])))

    c0 = next(iter(chains))
    P0 = np.array(chains[c0], dtype=np.float64)
    R_1dwn = []
    for pts in chains.values():
        if len(pts) != len(P0):
            continue
        Q = np.array(pts, dtype=np.float64)
        U, _, Vt = np.linalg.svd(P0.T @ Q)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        if float(np.sqrt(np.mean(np.sum((P0 @ R.T - Q) ** 2, axis=1)))) < 0.05:
            R_1dwn.append(R)
    assert len(R_1dwn) == 60, f"Expected 60 symmetry ops in 1DWN, got {len(R_1dwn)}"

    def extract_axes(rmats):
        a2, a5 = [], []
        for R in rmats:
            tr = float(np.trace(R))
            w, v = np.linalg.eig(R)
            ax = np.real(v[:, int(np.argmin(np.abs(w - 1.0)))])
            ax /= np.linalg.norm(ax)
            if abs(tr + 1.0) < 1e-3:
                a2.append(ax)
            elif abs(tr - (1.0 + 2.0 * math.cos(2.0 * math.pi / 5.0))) < 1e-3:
                a5.append(ax)
        return a2, a5

    a2_d, a5_d = extract_axes(R_1dwn)
    I1 = get_icosahedral_groups()["I1"]
    _, a5_i = extract_axes(I1)

    uniq = []
    for a in a2_d:
        if not any(abs(float(np.dot(a, u))) > 0.99 for u in uniq):
            uniq.append(a)
    B_dwn = None
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            if abs(float(np.dot(uniq[i], uniq[j]))) < 1e-3:
                for k in range(j + 1, len(uniq)):
                    if abs(float(np.dot(uniq[i], uniq[k]))) < 1e-3 and abs(float(np.dot(uniq[j], uniq[k]))) < 1e-3:
                        B = np.stack([uniq[i], uniq[j], uniq[k]], axis=1)
                        if np.linalg.det(B) < 0:
                            B[:, 2] *= -1
                        B_dwn = B
                        break
            if B_dwn is not None:
                break
        if B_dwn is not None:
            break
    assert B_dwn is not None

    Rz90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    best_R, best_err = None, 1e9
    for R_cand in (B_dwn.T, Rz90 @ B_dwn.T):
        err = max(
            min(min(np.linalg.norm(R_cand @ u - v), np.linalg.norm(R_cand @ u + v)) for v in a5_i)
            for u in a5_d
        )
        if err < best_err:
            best_err, best_R = float(err), R_cand
    return best_R.astype(np.float32), best_err


def compute_box_overlap_fraction(pos_l0, params_all, tilt_indices, mode, local_patches, valid_np, box=256) -> dict:
    """Fraction of valid projected patches whose detector center lies within 1 box width of an opposite-half particle."""
    N = pos_l0.shape[0]
    parity = (np.arange(N) % 2)
    n_valid_total = 0
    n_overlap_cheb = 0
    n_overlap_eucl = 0
    for k_t, ti in enumerate(tilt_indices):
        u_px, v_px, _ = project_3d_to_raw_2d(pos_l0, params_all[ti], mode, bin_factor=1.0, local_patches=local_patches, ti=ti)
        v_mask = valid_np[:, k_t].astype(bool)
        # Compare valid particles against all opposite-half particles projected into this tilt
        for p in np.where(v_mask)[0]:
            n_valid_total += 1
            opp = (parity != parity[p]) & v_mask
            dx = np.abs(u_px[opp] - u_px[p])
            dy = np.abs(v_px[opp] - v_px[p])
            if np.any(np.maximum(dx, dy) < box):
                n_overlap_cheb += 1
            if np.any(np.hypot(dx, dy) < box):
                n_overlap_eucl += 1
    return {
        "valid_patches": int(n_valid_total),
        "within_one_box_width_chebyshev_pct": round(100.0 * n_overlap_cheb / max(n_valid_total, 1), 2),
        "within_one_box_width_euclidean_pct": round(100.0 * n_overlap_eucl / max(n_valid_total, 1), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full PP7 Tier 4 local validation & negative controls.")
    ap.add_argument("--data-dir", type=Path, default=PP7_DIR, help="Directory holding raw_tilts_l0_31x4096x4096.npy and refined params.")
    ap.add_argument("--pdb-cif", type=Path, default=ROOT / "data" / "pdb" / "1DWN-assembly1.cif")
    ap.add_argument("--out-dir", type=Path, default=PP7_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    box = 256
    tilt_indices = list(range(8, 23))
    mode = {"tilt_axis": "y", "tilt_sign": 1.0, "use_R_T": False, "shift_sign": 1.0, "shift_order": "after"}

    raw_l0 = args.data_dir / "raw_tilts_l0_31x4096x4096.npy"
    params_npz = args.data_dir / "pp7_l0_ann101_I1_refined_params.npz"
    assert raw_l0.exists(), f"Missing {raw_l0}"
    assert params_npz.exists(), f"Missing {params_npz}"

    _, cosets_np = build_i1_v4_cosets()
    cosets_15 = torch.from_numpy(cosets_np)
    tilts_l0 = np.load(raw_l0, mmap_mode="r")
    aln = json.loads((PP7_DIR / "alignment_metadata.json").read_text(encoding="utf-8"))
    params_all = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    ctf_all = json.loads((PP7_DIR / "verified_ctf_31.json").read_text(encoding="utf-8"))
    local_patches = load_aretomo_local_patches()
    params_sel = [params_all[i] for i in tilt_indices]
    ctf_sel = [ctf_all[i] for i in tilt_indices]

    pos_l0, rot_dep = load_pp7_picks("101", zc=238.0)
    N = pos_l0.shape[0]
    ha_idx = np.arange(0, N, 2, dtype=np.int64)
    hb_idx = np.arange(1, N, 2, dtype=np.int64)
    shell_mask = build_capsid_shell_mask(box, r_in=0.23, r_out=0.42, edge=0.03)

    print("[1/5] Extracting 15 central L0 tilts & computing opposite-half detector overlap...", flush=True)
    patches_np, z_beam_np, valid_np, my_np, mx_np = extract_l0_compact_patches(
        tilts_l0, params_all, tilt_indices, pos_l0, mode, polarity=-1.0,
        local_patches=local_patches, box=box, r_max_frac=0.47,
    )
    overlap_stats = compute_box_overlap_fraction(pos_l0, params_all, tilt_indices, mode, local_patches, valid_np, box=box)
    print(f"  Overlap stats: {overlap_stats}", flush=True)

    patches_k = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    m_y = torch.from_numpy(my_np); m_x = torch.from_numpy(mx_np)
    C_tilts = build_raw_camera_matrices(params_sel, mode, rot2d_sign=+1.0)
    tilt_w = torch.from_numpy(np.cos(np.radians([p["tilt_angle"] for p in params_sel])).astype(np.float32).clip(0.5, 1.0))

    # Load published final parameters
    ckpt = np.load(params_npz)
    rot_fin = ckpt["rot_mats"].astype(np.float32)
    shifts_fin = torch.from_numpy(ckpt["shifts_l0_px"].astype(np.float32))
    df_p_fin = torch.from_numpy(ckpt["df_particle_a"].astype(np.float32))
    df_ta_fin = torch.from_numpy(ckpt["df_tilt_a"].astype(np.float32))
    df_tb_fin = torch.from_numpy(ckpt["df_tilt_b"].astype(np.float32))
    pw_fin = torch.from_numpy(ckpt["particle_weights"].astype(np.float32))

    # Angular change stat
    ang_deltas = [
        math.degrees(math.acos(max(-1.0, min(1.0, float((np.trace(a @ b.T) - 1.0) * 0.5)))))
        for a, b in zip(rot_dep.astype(np.float64), rot_fin.astype(np.float64))
    ]
    ang_stats = {
        "median_deg": round(float(np.median(ang_deltas)), 3),
        "mean_deg": round(float(np.mean(ang_deltas)), 3),
        "max_deg": round(float(np.max(ang_deltas)), 3),
    }

    def make_ctf(df_p_vec, df_t_vec):
        base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = compute_ctf_pack_raw(
            ctf_sel, z_beam_t, box, PX_L0, z_sign=-1.0, df_particle_offset_a=df_p_vec, dose_scale=1.0, use_meta_ctf=False,
        )
        return (base_df + df_t_vec[:, None, None], cs_phase, env_all, k2, lam, w, w_phase, dz)

    ctf_zero = make_ctf(torch.zeros(N), torch.zeros(len(tilt_indices)))
    ctf_a_fin = make_ctf(df_p_fin, df_ta_fin)
    ctf_b_fin = make_ctf(df_p_fin, df_tb_fin)
    sh_zero = torch.zeros((N, len(tilt_indices), 2), dtype=torch.float32)

    # [2/5] Replay A: Deposited baseline poses (zero shifts, zero defocus offsets, uniform weights)
    print("[2/5] Reconstructing Control A: Deposited Ann 101 baseline (same 15 tilts, r_max=0.46)...", flush=True)
    ha_dep = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_dep), C_tilts, ctf_zero, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=sh_zero, tilt_weights=tilt_w, r_max_frac=0.46)
    hb_dep = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_dep), C_tilts, ctf_zero, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=sh_zero, tilt_weights=tilt_w, r_max_frac=0.46)
    freqs, fsc_dep_sh, dep_143, dep_500 = compute_fsc_pair(ha_dep, hb_dep, shell_mask, pixel_a=PX_L0)
    idx_468 = int(np.argmin(np.abs(1.0 / freqs - 4.68)))
    print(f"  Deposited baseline: Shell FSC_0.143={dep_143:.2f} Å | FSC(4.68 Å)={fsc_dep_sh[idx_468]:+.4f}", flush=True)

    # [3/5] Replay B: Published final parameters (exact replay)
    print("[3/5] Reconstructing Published Final replay (exact checkpoint parameters)...", flush=True)
    ha_fin = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_fin), C_tilts, ctf_a_fin, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=shifts_fin, tilt_weights=tilt_w, particle_weights=pw_fin, r_max_frac=0.46)
    hb_fin = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_fin), C_tilts, ctf_b_fin, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=shifts_fin, tilt_weights=tilt_w, particle_weights=pw_fin, r_max_frac=0.46)
    _, fsc_fin_sh, fin_sh_143, fin_sh_500 = compute_fsc_pair(ha_fin, hb_fin, shell_mask, pixel_a=PX_L0)
    _, fsc_fin_chen, fin_ch_143, fin_ch_500 = compute_chen_capsid_fsc(ha_fin, hb_fin, shell_mask, pixel_a=PX_L0)
    f_unm, fsc_fin_unm = compute_unmasked_fsc_curve(ha_fin, hb_fin, pixel_a=PX_L0)
    unm_143_first = crossing_from_curve(f_unm, fsc_fin_unm, 0.143, first=True)
    unm_143_last = crossing_from_curve(f_unm, fsc_fin_unm, 0.143, first=False)
    unm_500 = crossing_from_curve(f_unm, fsc_fin_unm, 0.500, first=True)
    print(f"  Final Replay: Whole-Box={unm_143_first:.2f}/{unm_143_last:.2f} Å | Shell={fin_sh_143:.3f} Å | Chen={fin_ch_143:.3f} Å | FSC_sh(4.68 Å)={fsc_fin_sh[idx_468]:+.4f}", flush=True)

    # [4/5] Replay C: Within-half orientation shuffle negative control
    print(f"[4/5] Reconstructing Control B: Within-half orientation shuffle (seed={args.seed})...", flush=True)
    rng = np.random.default_rng(args.seed)
    rot_shuf = rot_fin.copy()
    rot_shuf[ha_idx] = rot_fin[rng.permutation(ha_idx)]
    rot_shuf[hb_idx] = rot_fin[rng.permutation(hb_idx)]
    ha_shuf = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_shuf), C_tilts, ctf_a_fin, m_y, m_x, box, ha_idx, cosets_15, shifts_2d=shifts_fin, tilt_weights=tilt_w, particle_weights=pw_fin, r_max_frac=0.46)
    hb_shuf = reconstruct_l0_i1(patches_k, valid_t, torch.from_numpy(rot_shuf), C_tilts, ctf_b_fin, m_y, m_x, box, hb_idx, cosets_15, shifts_2d=shifts_fin, tilt_weights=tilt_w, particle_weights=pw_fin, r_max_frac=0.46)
    _, fsc_shuf_sh, shuf_143, shuf_500 = compute_fsc_pair(ha_shuf, hb_shuf, shell_mask, pixel_a=PX_L0)
    print(f"  Orientation shuffle: Shell FSC_0.143={shuf_143:.2f} Å | FSC(4.68 Å)={fsc_shuf_sh[idx_468]:+.4f}", flush=True)

    # [5/5] Symmetry-only 1DWN external crystal test (ZERO density fitting!) against UNSHARPENED maps
    dwn_results = None
    fsc_1dwn_curves = {}
    if args.pdb_cif.exists():
        print(f"[5/5] Symmetry-only external 1DWN crystal validation (zero density fitting)...", flush=True)
        R_sym, sym_err = symmetry_only_1dwn_rotation(args.pdb_cif)
        pts_1dwn = parse_mmcif_heavy_atoms(args.pdb_cif)
        sim_1dwn = rasterize_atoms_to_grid(pts_1dwn, box, PX_L0, res_sigma_a=2.0, R=R_sym)
        mean_unsharp = 0.5 * (ha_fin + hb_fin)
        # Note: verify exact Rz90 sign convention (1DWN -> I1 has 1 unique proper axis-triad mapping modulo I1!)
        # Actually check whether mean_unsharp aligns with sim_1dwn or if mirror_Z is inverted hand
        dwn_results = {"algebraic_5fold_axis_error": round(sym_err, 8), "comparisons": {}}
        for label, vol in [
            ("halfA_original", ha_fin),
            ("halfB_original", hb_fin),
            ("mean_original", mean_unsharp),
            ("mean_inverted_mirrorZ", mean_unsharp[::-1, :, :].copy()),
        ]:
            _, fsc_m, r143_m, r500_m = compute_fsc_pair(vol, sim_1dwn, shell_mask, pixel_a=PX_L0)
            fsc_1dwn_curves[label] = fsc_m
            dwn_results["comparisons"][label] = {
                "fsc_0143_a": round(float(r143_m), 2),
                "fsc_0500_a": round(float(r500_m), 2),
                "fsc_at_4p68_a": round(float(fsc_m[idx_468]), 4),
            }
            print(f"  1DWN vs {label:22s}: FSC_0.143={r143_m:5.2f} Å | FSC_0.5={r500_m:5.2f} Å | FSC(4.68 Å)={fsc_m[idx_468]:+.4f}", flush=True)
    else:
        print(f"[5/5] Skipping 1DWN check ({args.pdb_cif} not found).", flush=True)

    summary = {
        "dataset": "CZI 10455 / 25aug25a_Position_101 (PP7 VLP in E. coli)",
        "annotation_id": "101",
        "num_particles": int(N),
        "tilts_used": int(len(tilt_indices)),
        "pixel_a": PX_L0,
        "box_px": box,
        "shuffle_seed": int(args.seed),
        "elapsed_s": round(time.time() - t0, 1),
        "orientation_delta_from_deposited": ang_stats,
        "opposite_half_detector_overlap": overlap_stats,
        "reconstructions": {
            "deposited_baseline_shell": {
                "fsc_0143_a": round(float(dep_143), 2),
                "fsc_0500_a": round(float(dep_500), 2),
                "fsc_at_4p68_a": round(float(fsc_dep_sh[idx_468]), 4),
            },
            "published_final_whole_box_unmasked": {
                "first_fsc_0143_a": round(float(unm_143_first), 2),
                "last_fsc_0143_a": round(float(unm_143_last), 2),
                "fsc_0500_a": round(float(unm_500), 2),
                "fsc_at_4p68_a": round(float(fsc_fin_unm[idx_468]), 4),
            },
            "published_final_capsid_shell": {
                "fsc_0143_a": round(float(fin_sh_143), 3),
                "fsc_0500_a": round(float(fin_sh_500), 3),
                "fsc_at_4p68_a": round(float(fsc_fin_sh[idx_468]), 4),
            },
            "published_final_chen_envelope": {
                "fsc_0143_a": round(float(fin_ch_143), 3),
                "fsc_0500_a": round(float(fin_ch_500), 3),
                "fsc_at_4p68_a": round(float(fsc_fin_chen[idx_468]), 4),
            },
            "orientation_shuffle_within_half_shell": {
                "fsc_0143_a": round(float(shuf_143), 2),
                "fsc_0500_a": round(float(shuf_500), 2),
                "fsc_at_4p68_a": round(float(fsc_shuf_sh[idx_468]), 4),
            },
        },
        "symmetry_only_1dwn_unsharpened": dwn_results,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "pp7_validation_controls.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export clean CSV of all FSC curves for direct inspection/plotting
    out_csv = args.out_dir / "pp7_fsc_curves.csv"
    n_bins = min(len(freqs), len(fsc_fin_unm))
    cols = [
        "inv_a", "res_a",
        "fsc_whole_box_unmasked", "fsc_capsid_shell", "fsc_chen_envelope",
        "fsc_deposited_baseline_shell", "fsc_orientation_shuffle_shell",
    ]
    if fsc_1dwn_curves:
        cols.extend(["fsc_1dwn_halfA_orig", "fsc_1dwn_halfB_orig", "fsc_1dwn_mean_orig", "fsc_1dwn_mean_mirrorZ"])
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(n_bins):
            row = [
                f"{freqs[i]:.6f}", f"{1.0 / freqs[i]:.3f}",
                f"{fsc_fin_unm[i]:.5f}", f"{fsc_fin_sh[i]:.5f}", f"{fsc_fin_chen[i]:.5f}",
                f"{fsc_dep_sh[i]:.5f}", f"{fsc_shuf_sh[i]:.5f}",
            ]
            if fsc_1dwn_curves:
                row.extend([
                    f"{fsc_1dwn_curves['halfA_original'][i]:.5f}",
                    f"{fsc_1dwn_curves['halfB_original'][i]:.5f}",
                    f"{fsc_1dwn_curves['mean_original'][i]:.5f}",
                    f"{fsc_1dwn_curves['mean_inverted_mirrorZ'][i]:.5f}",
                ])
            w.writerow(row)
    print(f"\nSaved {out_json} and {out_csv} in {time.time() - t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
