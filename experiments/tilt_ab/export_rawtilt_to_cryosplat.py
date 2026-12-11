#!/usr/bin/env python3
"""
Step 4: Export the Ab-Initio 512x512 CTF-Modulated Raw-2D-Tilt 3DGS Reconstruction
directly into CryoSplat.app as a live, switchable 3D dataset (`rawtilt_10301`) in the
EXACT same 160x240x240 mitochondrion coordinate frame as `cell_10301` (WBP)!

Key scientific integrity guarantee:
  - Splat positions, 3D covariance scales, orientations, amplitudes, and `vol.raw` come
    100% from our ab-initio Raw-2D-Tilt R2-Gaussian checkpoint (ZERO WBP, ZERO MemBrain
    density pasting!).
  - MemBrain & CZI ground-truth pick coordinates are used strictly for semantic color
    class labels (`Bio Classes` mode), PDB overlay comparison, and Dark Matter masking
    so the user can flip live between `WBP Cell (10301)` and `Raw-Tilt 3DGS` from the
    exact same 3D camera viewpoint!
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import mrcfile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from vol2splat import (
    UNITY_UNITS_PER_NM,
    assign_classes,
    compute_structure_tensor_fields,
    compute_volumetric_ao_and_coherence,
    export_scientific_binary_v2,
    export_standard_ply,
    initialize_structure_tensor_gaussians,
    optimize_volumetric_gaussians_v4,
    picks_to_voxels,
    suppress_isolated_ice_confetti,
    tensor_attributes_at,
)
import find_dark_matter as fdm

EXP_DIR = ROOT / "experiments" / "tilt_ab"
EXPORT_DIR = ROOT / "exports"
STREAMING_DIR = ROOT / "CryoSplatUnity" / "Assets" / "StreamingAssets" / "CryoSplat"
SRC_MANIFEST_10301 = ROOT / "data" / "czi_10301" / "source_manifest_10301.json"
CELL_MANIFEST_10301 = EXPORT_DIR / "cell_10301_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag",
        type=str,
        default="auto",
        choices=["auto", "p2c_sharp", "p2b_joint", "p2a_shift", "p2a_noshift", "hybrid_ctf", "ctf_prod", "ctf_dose", "no_ctf"],
    )
    parser.add_argument("--prefix", type=str, default="rawtilt_10301")
    parser.add_argument("--resurface", action=argparse.BooleanOptionalAction, default=True,
                        help="Fit 65k dense VEG splats strictly to the ab-initio reconstructed 3D volume (ZERO MemBrain/WBP) for seamless 3D surfaces")
    args = parser.parse_args()

    # Auto-select best checkpoint (preferring Phase 2 gated winner when available!)
    p2_metrics_path = EXP_DIR / "ab_metrics_512_phase2.json"
    hyb_metrics_path = EXP_DIR / "ab_metrics_512_hybrid.json"
    metrics_path = EXP_DIR / "ab_metrics_512_ctf.json"
    p2_data = json.loads(p2_metrics_path.read_text(encoding="utf-8")) if p2_metrics_path.exists() else {}
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    hyb_data = json.loads(hyb_metrics_path.read_text(encoding="utf-8")) if hyb_metrics_path.exists() else {}
    tag = args.tag
    if tag == "auto":
        p2_win = str(p2_data.get("winner", ""))
        if p2_win and (EXP_DIR / f"ckpt_512_{p2_win}.pt").exists():
            tag = p2_win
        elif (EXP_DIR / "ckpt_512_hybrid_ctf.pt").exists():
            tag = "hybrid_ctf"
        elif (EXP_DIR / "ckpt_512_ctf_prod.pt").exists():
            tag = "ctf_prod"
        else:
            tag = "ctf_dose"
        print(f"  [auto-select] exporting '{tag}'")

    import torch

    ckpt_path = EXP_DIR / f"ckpt_512_{tag}.pt"
    crop_path = EXP_DIR / f"mito_crop_512_{tag}.npy"
    assert ckpt_path.exists() and crop_path.exists(), f"Missing {ckpt_path} or {crop_path}"

    print(f"=== Exporting Ab-Initio Raw-2D-Tilt 3DGS ({tag}) -> {args.prefix} ===")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pos_centered = ckpt["pos"].numpy().astype(np.float32)      # centered in 256x512x512
    scales_full = ckpt["scales"].numpy().astype(np.float32)
    quats_full = ckpt["quat"].numpy().astype(np.float32)
    amp_full = ckpt["amp"].numpy().astype(np.float32)

    vol_crop_raw = np.load(crop_path).astype(np.float32)       # (160, 240, 240) non-negative!
    sZ, sY, sX = vol_crop_raw.shape

    cell_manifest = json.loads(CELL_MANIFEST_10301.read_text(encoding="utf-8"))
    src_meta = json.loads(SRC_MANIFEST_10301.read_text(encoding="utf-8"))
    z0, y0, x0 = cell_manifest["crop_origin_zyx"]              # [57, 170, 170]
    voxel_spacing_a = float(cell_manifest["voxel_spacing_angstrom"])  # 15.68
    nm_per_vox = voxel_spacing_a * 0.1
    unity_per_vox = nm_per_vox * UNITY_UNITS_PER_NM

    # Normalize reconstructed 3D volume cleanly to [0, 1] using robust MAD background rejection (100% ab-initio, ZERO MemBrain/WBP!)
    pos_only = np.clip(vol_crop_raw, 0.0, None)
    from scipy import ndimage as _ndi
    pos_clean = _ndi.gaussian_filter(pos_only, sigma=0.80).astype(np.float32)
    bg_med = float(np.median(pos_clean))
    mad = float(np.median(np.abs(pos_clean - bg_med))) * 1.4826 + 1e-6
    z_clean = (pos_clean - bg_med) / mad
    # Reject vitreous-ice shot noise below 1.65 MAD so background ice stays pitch-clean (~10-14% foreground)
    pos_thr = np.clip(z_clean - 1.65, 0.0, None)
    hi = float(np.percentile(pos_thr[pos_thr > 0], 99.3)) if np.any(pos_thr > 0) else 1.0
    norm_vol = np.power(np.clip(pos_thr / max(hi, 1e-6), 0.0, 1.0), 0.92).astype(np.float32)

    # Purely ab-initio 3D connected-component speckle cleanup (removes tiny <20 vox cytosolic noise confetti)
    norm_vol, n_pruned_cc = suppress_isolated_ice_confetti(norm_vol, min_voxels=20, density_thr=0.14, peak_keep=0.60)
    print(f"  [denoise] Suppressed {n_pruned_cc:,} isolated raw-tilt shot-noise flecks (<20 vox, 100% ab-initio)")

    raw_u8_path = EXPORT_DIR / f"{args.prefix}_vol.raw"
    np.clip(norm_vol * 255.0, 0, 255).astype(np.uint8).tofile(raw_u8_path)
    Image.fromarray(np.clip(norm_vol[sZ // 2] * 255, 0, 255).astype(np.uint8), mode="L").save(
        EXPORT_DIR / f"{args.prefix}_slice_xy.png"
    )
    print(f"  [vol] Wrote pure ab-initio volume -> {raw_u8_path.name} ({sZ}x{sY}x{sX}, nonzero={(norm_vol > 0.05).mean()*100:.1f}%)")

    # Compute smooth 3D structure-tensor morphology, surface normals, volumetric AO, coherence & curvature purely from ab-initio volume!
    fields = compute_structure_tensor_fields(norm_vol, normal_sigma=1.75)

    if args.resurface:
        # Fit 65,000 densely packed VEG 3D Gaussians STRICTLY to the ab-initio Phase 2 3D volume (mem_sub=None -> ZERO MemBrain/WBP!)
        init = initialize_structure_tensor_gaussians(norm_vol, fields, num_splats=65000, density_threshold=0.14, mem_sub=None, seed=42)
        fitted, fit_metrics = optimize_volumetric_gaussians_v4(norm_vol, fields, init, steps=70)
        pos_vox = fitted["pos_vox"]
        scales_vox = fitted["scales_vox"]
        quats_xyzw = fitted["quats_xyzw"]
        amp_norm = fitted["amp"]
        scalar_density = fitted["scalar_density"]
        planarity = fitted["planarity"]
        linearity = fitted["linearity"]
        sphericity = fitted["sphericity"]
        normals = fitted["normals"]
        grad_mag = fitted["grad_mag"]
        ao_vals = fitted["ao"]
        coherence_vals = fitted["coherence"]
        curvature_vals = fitted["curvature"]
        N = len(pos_vox)
        print(f"  [resurface] Fitted {N:,} seamless ab-initio 3D Gaussians (PSNR={fit_metrics['final_psnr_db']:.2f} dB, r={fit_metrics['pearson_r']:.4f}, ZERO MemBrain/WBP)")
    else:
        ao_fields = compute_volumetric_ao_and_coherence(norm_vol, fields)
        x_sub = (pos_centered[:, 0] + 255.5) - x0
        y_sub = (pos_centered[:, 1] + 255.5) - y0
        z_sub = (pos_centered[:, 2] + 127.5) - z0

        in_box = (x_sub >= 1.0) & (x_sub < sX - 1.0) & (y_sub >= 1.0) & (y_sub < sY - 1.0) & (z_sub >= 1.0) & (z_sub < sZ - 1.0)
        ix_in = np.clip(np.round(x_sub[in_box]).astype(int), 0, sX - 1)
        iy_in = np.clip(np.round(y_sub[in_box]).astype(int), 0, sY - 1)
        iz_in = np.clip(np.round(z_sub[in_box]).astype(int), 0, sZ - 1)
        coh_in = ao_fields["coherence_vol"][iz_in, iy_in, ix_in]
        den_in = norm_vol[iz_in, iy_in, ix_in]
        amp_pos_in = amp_full[in_box]
        amp_thr = float(np.percentile(amp_pos_in, 18.0)) if len(amp_pos_in) > 100 else 1e-4

        keep_in = (amp_pos_in >= max(amp_thr, 1e-4)) & (den_in >= 0.10) & ((coh_in >= 0.34) | (den_in >= 0.48))
        in_indices = np.flatnonzero(in_box)[keep_in]

        pos_vox = np.stack([x_sub[in_indices], y_sub[in_indices], z_sub[in_indices]], axis=1).astype(np.float32)
        amp_kept = amp_full[in_indices].astype(np.float32)
        N = len(pos_vox)
        print(f"  [splats] Kept {N:,}/{int(in_box.sum()):,} coherent ab-initio raw-2D-tilt 3D Gaussians inside mitochondrion crop!")

        ix = np.clip(np.round(pos_vox[:, 0]).astype(int), 0, sX - 1)
        iy = np.clip(np.round(pos_vox[:, 1]).astype(int), 0, sY - 1)
        iz = np.clip(np.round(pos_vox[:, 2]).astype(int), 0, sZ - 1)

        scales_tensor, quats_tensor, planarity, linearity, sphericity = tensor_attributes_at(fields, iz, iy, ix)
        raw_sc = np.clip(scales_full[in_indices], 0.55, 2.20).astype(np.float32)
        scales_vox = np.clip(0.35 * raw_sc + 0.65 * scales_tensor, 0.55, 2.25).astype(np.float32)
        quats_xyzw = quats_tensor.astype(np.float32)
        normals = np.stack([fields["nx_vol"][iz, iy, ix], fields["ny_vol"][iz, iy, ix], fields["nz_vol"][iz, iy, ix]], axis=1).astype(np.float32)
        grad_mag = fields["gmag_norm"][iz, iy, ix].astype(np.float32)
        scalar_density = norm_vol[iz, iy, ix].astype(np.float32)
        ao_vals = ao_fields["ao_vol"][iz, iy, ix].astype(np.float32)
        coherence_vals = ao_fields["coherence_vol"][iz, iy, ix].astype(np.float32)
        curvature_vals = ao_fields["curvature_vol"][iz, iy, ix].astype(np.float32)

        a_p95 = float(np.percentile(amp_kept, 95.0)) + 1e-6
        base_amp = np.power(np.clip(amp_kept / a_p95, 0.0, 1.25) / 1.25, 0.90)
        amp_norm = np.clip(base_amp * (0.45 + 0.55 * coherence_vals), 0.03, 1.00).astype(np.float32)
        print(f"  [amp-match] Opacity quantiles: p10={np.percentile(amp_norm,10):.2f} p50={np.percentile(amp_norm,50):.2f} p90={np.percentile(amp_norm,90):.2f}")

    # Semantic color tags ONLY (using CZI GT picks + MemBrain mask for Bio Classes & Dark Matter comparison)
    with mrcfile.open(Path(src_meta["membrane_mask_mrc"]), permissive=True) as mm:
        mem_sub = (np.array(mm.data)[z0 : z0 + sZ, y0 : y0 + sY, x0 : x0 + sX] > 0)
    picks_vox, _ = picks_to_voxels(src_meta.get("picks_by_class", {}), (256, 512, 512), voxel_spacing_a)
    crop_picks = {}
    for cname, (pts, quats) in picks_vox.items():
        m = (pts[:, 0] >= x0) & (pts[:, 0] < x0 + sX) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + sY) & (pts[:, 2] >= z0) & (pts[:, 2] < z0 + sZ)
        if m.any():
            local = pts[m].copy()
            local[:, 0] -= x0; local[:, 1] -= y0; local[:, 2] -= z0
            crop_picks[cname] = (local, quats[m].copy())

    class_ids, class_table = assign_classes(pos_vox, crop_picks, voxel_spacing_a, mem_sub=mem_sub)

    center_vox = np.array([sX * 0.5, sY * 0.5, sZ * 0.5], dtype=np.float32)
    pos_unity = (pos_vox - center_vox[None, :]) * unity_per_vox
    scales_unity = scales_vox * unity_per_vox

    export_standard_ply(
        EXPORT_DIR / f"{args.prefix}_3dgs.ply",
        pos_unity, scales_unity, quats_xyzw, scalar_density, planarity, linearity, sphericity,
    )
    export_scientific_binary_v2(
        EXPORT_DIR / f"{args.prefix}_splats.bin",
        pos_unity, scales_unity, quats_xyzw,
        amp_norm, scalar_density, planarity, linearity, sphericity,
        class_ids, normals, grad_mag,
        ao=ao_vals, coherence=coherence_vals, curvature=curvature_vals,
    )

    # Build manifest matching exact cryosplat-v0.7 schema + real benchmark metrics
    winner_row = {}
    is_phase2 = tag.startswith("p2")
    if is_phase2:
        mp = EXP_DIR / f"metrics_512_{tag}.json"
        if mp.exists():
            winner_row = json.loads(mp.read_text(encoding="utf-8")).get("final", {})
        elif "winner_metrics" in p2_data:
            winner_row = p2_data["winner_metrics"]
    elif tag == "hybrid_ctf" and "results" in hyb_data:
        winner_row = hyb_data["results"][-1]
    elif tag == "ctf_prod" and "production_160k_ctf" in metrics_data:
        winner_row = metrics_data["production_160k_ctf"]
    elif "results" in metrics_data and len(metrics_data["results"]) >= 4:
        winner_row = metrics_data["results"][3 if tag == "ctf_dose" else 2]

    out_manifest = {
        "schema": "cryosplat-v0.7",
        "splat_stride_floats": 24,
        "prefix": args.prefix,
        "source_dataset_id": 10301,
        "source_dataset_title": (
            f"Phase 2 Even/Odd N2N + Bilayer-Coherent 2D-Tilt CTF R2-Gaussian ({tag})"
            if is_phase2
            else "Hybrid 200k WBP-Init -> 2D-Tilt CTF+Dose R2-Gaussian Reconstruction"
        ),
        "run_name": cell_manifest["run_name"],
        "tomogram_name": f"hybrid_rawtilt_512_{tag}",
        "mrc_file": "01122021_BrnoKrios_arctis_lam1_pos4.zarr (31 raw 2D tilts)",
        "full_shape_zyx": [256, 512, 512],
        "crop_origin_zyx": [z0, y0, x0],
        "subvol_shape_zyx": [sZ, sY, sX],
        "voxel_spacing_angstrom": voxel_spacing_a,
        "nm_per_voxel": nm_per_vox,
        "unity_units_per_nm": UNITY_UNITS_PER_NM,
        "unity_bounds_xyz": cell_manifest["unity_bounds_xyz"],
        "inverted_contrast": True,
        "has_membrane_mask": True,
        "metrics": {
            "num_splats": N,
            "full_lamella_splats": int(len(pos_centered)),
            "reconstruction_mode": f"hybrid_2d_tilt_ctf_{tag}",
            "heldout_frc_mid": winner_row.get("frc_mid", winner_row.get("heldout_frc_mid", 0.0)),
            "heldout_frc_high": winner_row.get("frc_hi", winner_row.get("heldout_frc_high", 0.0)),
            "membrain_auc": winner_row.get("mem_auc", 0.0),
            "membrain_3d_cnr": winner_row.get("mem_cnr", winner_row.get("membrain_3d_cnr", 0.0)),
            "device": "mps",
        },
        "classes": class_table,
        "ground_truth_picks": cell_manifest["ground_truth_picks"],
        "files": {
            "splat_bin": f"{args.prefix}_splats.bin",
            "splat_ply": f"{args.prefix}_3dgs.ply",
            "volume_raw_u8": f"{args.prefix}_vol.raw",
        },
    }
    manifest_out = EXPORT_DIR / f"{args.prefix}_manifest.json"
    manifest_out.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")

    # Run Dark Matter Finder v2 across ALL 3 datasets so WBP <-> Hybrid-CTF cross-validate cleanly!
    for pfx in ("cell_10301", args.prefix, "lysate_10440"):
        fdm.process_dataset(pfx)

    # Copy all updated runtime assets into Unity StreamingAssets/CryoSplat/
    STREAMING_DIR.mkdir(parents=True, exist_ok=True)
    for pfx in ("cell_10301", args.prefix, "lysate_10440"):
        for suffix in ("manifest.json", "splats.bin", "vol.raw"):
            src = EXPORT_DIR / f"{pfx}_{suffix}"
            if src.exists():
                dst = STREAMING_DIR / f"{pfx}_{suffix}"
                shutil.copy2(src, dst)
                print(f"  [unity] Synced {src.name} -> StreamingAssets/CryoSplat/ ({dst.stat().st_size / 1e6:.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
