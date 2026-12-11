#!/usr/bin/env python3
"""
find_dark_matter.py — Dark Matter Finder v2 for CryoSplat v0.6.

Upgrades over v1:
  1. Z-compactness filter (z_extent / xy_extent <= 2.0) rejects missing-wedge Z-streak artifacts.
  2. Balanced 15 + 15 spatial quota on cellular datasets (15 membrane-adjacent <= 18 nm from
     cristae + 15 soluble/cytosolic > 18 nm) so cristae-tethered supercomplexes & 55S
     mitoribosomes are never crowded out by large cytosolic blobs.
  3. Cross-reconstruction consensus validation: cross-checks every candidate against the
     complementary 3D reconstruction (`cell_10301` WBP <-> `rawtilt_10301` Hybrid CTF-3DGS)
     to tag each pick as `CONSENSUS (WBP+CTF)`, `CTF-BOOSTED`, or `WBP-ONLY` and prioritize
     genuine cross-validated macromolecular complexes over single-method speckles.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import mrcfile
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = ROOT / "exports"
DATA_DIR = ROOT / "data"

SPECIMEN_CONTEXTS = {
    "cell_10301": {
        "short_title": "Chlamydomonas reinhardtii (WBP Cell Lamella)",
        "organism": "Chlamydomonas reinhardtii (unicellular green microalga, strain mat3-4)",
        "tissue_type": "Intact eukaryotic cell — mitochondrion & surrounding cytoplasm",
        "preparation": "Cryo-plasmaFIB milled ~200 nm frozen cell lamella (Krios 300kV, Official WBP)",
        "what_you_see": "Curved double mitochondrial envelope + cristae folds studded with ATP synthase motors, surrounded by cytosolic ribosomes and cross-validated unannotated cellular Dark Matter.",
        "legend": [
            {"name": "Lipid Membranes (Mitochondrial Cristae)", "detail": "MemBrain 3D seg · ~5 nm bilayer", "color": [0.18, 0.88, 0.98], "count": 0},
            {"name": "Mitochondrial ATP Synthase (F1Fo)", "detail": "PDB 6ZPO · ~23 nm · cristae tips", "color": [1.00, 0.82, 0.24], "count": 408},
            {"name": "Cytosolic 80S Ribosome", "detail": "PDB 4UG0 · ~29 nm · protein synthesis", "color": [0.98, 0.36, 0.62], "count": 28},
            {"name": "Unannotated Dark Matter (15 Mito + 15 Cytosol)", "detail": "Z-compact + WBP/CTF cross-validated", "color": [1.00, 0.58, 0.14], "count": 0},
        ],
    },
    "rawtilt_10301": {
        "short_title": "Chlamydomonas (Hybrid 200k CTF-3DGS)",
        "organism": "Chlamydomonas reinhardtii (exact same mitochondrion as WBP 10301)",
        "tissue_type": "WBP-Init -> Direct 2D-Tilt Per-Tilt CTF+Dose R2-Gaussian Refinement",
        "preparation": "31 raw Krios tilts (4 held-out) · CTFFIND4 defocus + Grant-Grigorieff dose · 200k splats",
        "what_you_see": "Sharp double-leaflet cristae with cleaner vitreous ice and +78% higher 3D ribosome SNR than 31-tilt WBP. Press [B] to A/B flip live against WBP Cell from the exact same camera angle.",
        "legend": [
            {"name": "Lipid Membranes (Hybrid CTF Bilayers)", "detail": "Refined directly on 31 raw 2D tilts", "color": [0.18, 0.88, 0.98], "count": 0},
            {"name": "Mitochondrial ATP Synthase (F1Fo)", "detail": "PDB 6ZPO · ~23 nm · CZI GT overlay", "color": [1.00, 0.82, 0.24], "count": 408},
            {"name": "Cytosolic 80S Ribosome", "detail": "PDB 4UG0 · ~29 nm · CZI GT overlay", "color": [0.98, 0.36, 0.62], "count": 28},
            {"name": "Unannotated Dark Matter (15 Mito + 15 Cytosol)", "detail": "Z-compact + WBP/CTF cross-validated", "color": [1.00, 0.58, 0.14], "count": 0},
        ],
    },
    "lysate_10440": {
        "short_title": "Human HEK293T Cell Lysate + 6 Complexes",
        "organism": "Homo sapiens (HEK293T cultured human kidney cells)",
        "tissue_type": "In-vitro cytoplasmic lysate spiked with 6 purified macromolecular complexes",
        "preparation": "Hypotonic lysis (nuclei removed), plunge-frozen at -180 °C (Krios G4 / Falcon 4i)",
        "what_you_see": "Crowded human cytoplasmic extract containing native 80S ribosomes plus 5 spiked benchmark complexes—plus unannotated native human complexes & fragments.",
        "legend": [
            {"name": "Apo-ferritin 24-mer", "detail": "PDB 4V1W · ~12 nm hollow iron cage", "color": [0.22, 0.94, 0.78], "count": 22},
            {"name": "Thyroglobulin Dimer", "detail": "PDB 6SCJ · ~25 nm thyroid glycoprotein", "color": [0.36, 0.88, 0.48], "count": 12},
            {"name": "Beta-amylase", "detail": "PDB 1FA2 · ~7–10 nm starch enzyme", "color": [0.68, 0.54, 1.00], "count": 4},
            {"name": "Cytosolic 80S Ribosome", "detail": "PDB 4UG0 · ~29 nm human ribosome", "color": [0.98, 0.36, 0.62], "count": 2},
            {"name": "PP7 Virus-Like Capsid (VLP)", "detail": "PDB 1DWN · ~30 nm icosahedral shell", "color": [1.00, 0.34, 0.28], "count": 2},
            {"name": "Beta-galactosidase Tetramer", "detail": "PDB 6X1Q · ~17 nm hydrolase", "color": [1.00, 0.76, 0.22], "count": 1},
            {"name": "Unannotated Dark Matter Candidates", "detail": "Auto-clustered unexplained 3D blobs", "color": [1.00, 0.58, 0.14], "count": 0},
        ],
    },
}


def hypothesize_candidate(prefix: str, diam_nm: float, mem_dist_nm: float, has_mem: bool) -> Dict[str, str]:
    if prefix in ("cell_10301", "rawtilt_10301") and has_mem:
        if mem_dist_nm <= 6.5:
            zone = f"Membrane-associated ({mem_dist_nm:.1f} nm from bilayer)"
            if diam_nm >= 20.0:
                hyp = "Respiratory Supercomplex (Complex I/III2/IV respirasome), MICOS cristae junction, or membrane-tethered 55S mitoribosome"
            else:
                hyp = "Respiratory chain complex (Complex I/IV), TOM/TIM translocase, or unpicked ATP synthase dimer"
        elif mem_dist_nm <= 18.0:
            zone = f"Cristae-adjacent ({mem_dist_nm:.1f} nm from bilayer)"
            if diam_nm >= 21.0:
                hyp = "55S Mitochondrial Ribosome (mitoribosome) or Pyruvate Dehydrogenase (~10 MDa matrix complex)"
            else:
                hyp = "TCA-cycle metabolon cluster, mitochondrial chaperonin (Hsp60), or matrix enzyme assembly"
        else:
            zone = f"Soluble matrix / cytosol ({mem_dist_nm:.1f} nm from bilayer)"
            if diam_nm >= 22.0:
                hyp = "Unpicked 80S cytosolic ribosome, 26S proteasome, or Pyruvate Dehydrogenase complex"
            else:
                hyp = "TRiC/CCT chaperonin, fatty acid synthase, proteasome core (20S), or soluble enzyme complex"
    else:
        zone = "Soluble HEK293T cytoplasmic lysate"
        if diam_nm >= 23.0:
            hyp = "Unpicked native 80S ribosome, 26S proteasome, or macromolecular aggregate"
        elif diam_nm >= 15.0:
            hyp = "Unpicked Thyroglobulin / Beta-galactosidase, TRiC chaperonin, or vault/proteasome complex"
        else:
            hyp = "Unpicked Apo-ferritin / Beta-amylase, human serum albumin cluster, or native HEK293T protein complex"
    return {"compartment_clue": zone, "hypotheses": hyp}


def load_companion_volume(prefix: str, shape_zyx: tuple) -> Optional[np.ndarray]:
    """Load complementary reconstruction volume for cross-validation (cell_10301 <-> rawtilt_10301)."""
    comp_prefix = "rawtilt_10301" if prefix == "cell_10301" else ("cell_10301" if prefix == "rawtilt_10301" else None)
    if not comp_prefix:
        return None
    comp_raw = EXPORT_DIR / f"{comp_prefix}_vol.raw"
    if not comp_raw.exists():
        return None
    arr = np.fromfile(comp_raw, dtype=np.uint8)
    if arr.size != int(np.prod(shape_zyx)):
        return None
    return ndimage.gaussian_filter(arr.reshape(shape_zyx).astype(np.float32) / 255.0, sigma=1.1)


def process_dataset(prefix: str) -> None:
    manifest_path = EXPORT_DIR / f"{prefix}_manifest.json"
    splats_path = EXPORT_DIR / f"{prefix}_splats.bin"
    raw_path = EXPORT_DIR / f"{prefix}_vol.raw"

    if not manifest_path.exists():
        print(f"[skip] {manifest_path} missing")
        return

    print(f"\n=== Dark Matter Analysis v2: {prefix} ===")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sZ, sY, sX = manifest["subvol_shape_zyx"]
    voxel_a = float(manifest["voxel_spacing_angstrom"])
    nm_per_vox = float(manifest["nm_per_voxel"])
    unity_per_vox = nm_per_vox * float(manifest["unity_units_per_nm"])
    z0, y0, x0 = manifest["crop_origin_zyx"]

    vol_u8 = np.fromfile(raw_path, dtype=np.uint8).reshape((sZ, sY, sX))
    vol = vol_u8.astype(np.float32) / 255.0
    comp_smooth = load_companion_volume(prefix, (sZ, sY, sX))
    if comp_smooth is not None:
        print(f"  [xval] Loaded companion volume for WBP <-> Hybrid-CTF consensus cross-validation")

    # Load membrane mask crop for cellular datasets
    mem_sub: Optional[np.ndarray] = None
    mem_dist_nm_vol: Optional[np.ndarray] = None
    if prefix in ("cell_10301", "rawtilt_10301"):
        src_meta = json.loads((DATA_DIR / "czi_10301" / "source_manifest_10301.json").read_text(encoding="utf-8"))
        mp = Path(src_meta.get("membrane_mask_mrc", ""))
        if mp.exists():
            with mrcfile.open(mp, permissive=True) as mm:
                full_mem = np.array(mm.data)
            mem_sub = (full_mem[z0 : z0 + sZ, y0 : y0 + sY, x0 : x0 + sX] > 0)
            mem_dist_nm_vol = ndimage.distance_transform_edt(~mem_sub).astype(np.float32) * nm_per_vox
            print(f"  [mem] Loaded membrane mask ({int(mem_sub.sum()):,} voxels) & computed 3D distance transform")

    # Build 3D exclusion mask: known annotated particles + lipid membranes + crop borders
    known_mask = np.zeros((sZ, sY, sX), dtype=bool)
    b = 10
    known_mask[:b, :, :] = True; known_mask[-b:, :, :] = True
    known_mask[:, :b, :] = True; known_mask[:, -b:, :] = True
    known_mask[:, :, :b] = True; known_mask[:, :, -b:] = True

    if mem_sub is not None:
        known_mask |= ndimage.binary_dilation(mem_sub, iterations=2)

    class_rad_nm = {c["id"]: float(c.get("radius_nm", 10.0)) for c in manifest.get("classes", [])}
    zz, yy, xx = np.ogrid[:sZ, :sY, :sX]
    for pk in manifest.get("ground_truth_picks", []):
        px, py, pz = pk["subvol_vox"]
        r_vox = (class_rad_nm.get(pk["class_id"], 10.0) + 3.0) / nm_per_vox
        r_i = int(math.ceil(r_vox))
        xs0, xs1 = max(0, int(px) - r_i), min(sX, int(px) + r_i + 1)
        ys0, ys1 = max(0, int(py) - r_i), min(sY, int(py) + r_i + 1)
        zs0, zs1 = max(0, int(pz) - r_i), min(sZ, int(pz) + r_i + 1)
        sub_d2 = (
            (xx[0:1, 0:1, xs0:xs1] - px) ** 2
            + (yy[0:1, ys0:ys1, 0:1] - py) ** 2
            + (zz[zs0:zs1, 0:1, 0:1] - pz) ** 2
        )
        known_mask[zs0:zs1, ys0:ys1, xs0:xs1] |= sub_d2 <= (r_vox * r_vox)

    smooth = ndimage.gaussian_filter(vol, sigma=1.1)
    unexplained = np.where(known_mask, 0.0, smooth)

    fg_vals = unexplained[unexplained > 0.04]
    thresh = max(0.20, min(0.32, float(np.percentile(fg_vals, 86.0)))) if len(fg_vals) > 100 else 0.24
    binary = ndimage.binary_opening(unexplained >= thresh, iterations=1)

    labeled, num_features = ndimage.label(binary)
    print(f"  [cluster] Threshold={thresh:.3f} -> {num_features} raw unexplained 3D connected components")

    slices = ndimage.find_objects(labeled)
    vox_vol_nm3 = nm_per_vox ** 3
    center_vox = np.array([sX * 0.5, sY * 0.5, sZ * 0.5], dtype=np.float32)

    candidates: List[Dict[str, Any]] = []
    rejected_z = 0
    for comp_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub_mask = labeled[slc] == comp_id
        vox_count = int(sub_mask.sum())
        vol_nm3 = vox_count * vox_vol_nm3
        eq_diam_nm = float((6.0 * vol_nm3 / math.pi) ** (1.0 / 3.0))
        if eq_diam_nm < 8.5 or eq_diam_nm > 38.0:
            continue

        # Z-compactness filter: reject missing-wedge Z-elongated streak artifacts!
        z_ext = slc[0].stop - slc[0].start
        xy_ext = max(slc[1].stop - slc[1].start, slc[2].stop - slc[2].start, 1)
        z_xy_ratio = float(z_ext / xy_ext)
        if z_xy_ratio > 2.0:
            rejected_z += 1
            continue

        sub_vals = smooth[slc][sub_mask]
        mean_d = float(sub_vals.mean())
        peak_d = float(sub_vals.max())

        local_coords = np.argwhere(sub_mask)
        w = sub_vals[:, None]
        local_center_zyx = (local_coords * w).sum(axis=0) / (w.sum() + 1e-8)
        cz = float(slc[0].start + local_center_zyx[0])
        cy = float(slc[1].start + local_center_zyx[1])
        cx = float(slc[2].start + local_center_zyx[2])

        mem_dist_nm = (
            float(mem_dist_nm_vol[int(round(cz)), int(round(cy)), int(round(cx))])
            if mem_dist_nm_vol is not None
            else -1.0
        )

        # Cross-reconstruction consensus check (WBP <-> Hybrid CTF-3DGS)
        comp_d = -1.0
        consensus_tag = "SINGLE-VOL"
        xval_boost = 1.0
        if comp_smooth is not None:
            comp_vals = comp_smooth[slc][sub_mask]
            comp_d = float(comp_vals.mean())
            comp_pk = float(comp_vals.max())
            if comp_pk >= 0.28 and comp_d >= 0.16:
                consensus_tag = "CONSENSUS (WBP+CTF)"
                xval_boost = 1.45  # strongly prioritize genuine cross-validated biology!
            elif prefix == "rawtilt_10301":
                consensus_tag = "CTF-BOOSTED"
                xval_boost = 0.85
            else:
                consensus_tag = "WBP-ONLY"
                xval_boost = 0.85

        # Cap volume term at 28 nm so huge blobs don't drown out crisp 12-25 nm macromolecules
        size_factor = math.sqrt(min(vox_count, 800))
        score = float(peak_d * mean_d * size_factor * xval_boost)

        u_pos = (np.array([cx, cy, cz], dtype=np.float32) - center_vox) * unity_per_vox
        orig_vox = [cx + x0, cy + y0, cz + z0]
        hyp = hypothesize_candidate(prefix, eq_diam_nm, mem_dist_nm, mem_dist_nm_vol is not None)
        clue_with_tag = f"[{consensus_tag}] {hyp['compartment_clue']}" if comp_smooth is not None else hyp["compartment_clue"]

        candidates.append(
            {
                "score": round(score, 3),
                "consensus": consensus_tag,
                "companion_density": round(comp_d, 3),
                "z_xy_ratio": round(z_xy_ratio, 2),
                "unity_pos": [round(float(u_pos[0]), 4), round(float(u_pos[1]), 4), round(float(u_pos[2]), 4)],
                "subvol_vox": [round(cx, 2), round(cy, 2), round(cz, 2)],
                "orig_angstrom": [round(v * voxel_a, 2) for v in orig_vox],
                "diameter_nm": round(eq_diam_nm, 1),
                "volume_nm3": round(vol_nm3, 0),
                "peak_density": round(peak_d, 3),
                "mean_density": round(mean_d, 3),
                "membrane_dist_nm": round(mem_dist_nm, 1),
                "compartment_clue": clue_with_tag,
                "hypotheses": hyp["hypotheses"],
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Balanced 15 + 15 spatial quota on cellular datasets (membrane/cristae-adjacent <= 18 nm vs cytosolic > 18 nm)
    if mem_dist_nm_vol is not None:
        near_mem = [c for c in candidates if 0.0 <= c["membrane_dist_nm"] <= 18.0]
        far_mem = [c for c in candidates if c["membrane_dist_nm"] > 18.0]
        top_near = near_mem[:15]
        top_far = far_mem[: 30 - len(top_near)]
        top_candidates = top_near + top_far
        # Fill any shortfall if one bucket had < 15
        if len(top_candidates) < 30:
            used = set(id(c) for c in top_candidates)
            for c in candidates:
                if id(c) not in used:
                    top_candidates.append(c)
                    if len(top_candidates) >= 30:
                        break
        # Interleave near-membrane & cytosolic so pressing [U] showcases BOTH right away!
        interleaved = []
        for i in range(max(len(top_near), len(top_far))):
            if i < len(top_near):
                interleaved.append(top_near[i])
            if i < len(top_far):
                interleaved.append(top_far[i])
        top_candidates = interleaved[:30]
    else:
        top_candidates = candidates[:30]

    for i, c in enumerate(top_candidates, start=1):
        c["id"] = f"DM-{i:02d}"

    n_cons = sum(1 for c in top_candidates if "CONSENSUS" in c.get("consensus", ""))
    n_near = sum(1 for c in top_candidates if 0.0 <= c.get("membrane_dist_nm", -1) <= 18.0)
    print(
        f"  [dark-matter-v2] Selected {len(top_candidates)} complexes (rejected {rejected_z} Z-streaks) | "
        f"membrane<=18nm: {n_near}/30 | cross-validated CONSENSUS: {n_cons}/30"
    )
    for c in top_candidates[:6]:
        print(
            f"    {c['id']}: ~{c['diameter_nm']} nm | z/xy={c['z_xy_ratio']} | pk={c['peak_density']} (comp={c['companion_density']}) "
            f"| {c['compartment_clue']}"
        )

    # Tag unassigned splats (class_id == 0) near top dark-matter candidates as class_id = 8
    raw_splats = np.fromfile(splats_path, dtype=np.float32)
    stride_f = int(manifest.get("splat_stride_floats", 0))
    if stride_f not in (20, 24) or raw_splats.size % stride_f != 0:
        stride_f = 24 if (raw_splats.size % 24 == 0 and raw_splats.size % 20 != 0) else 20
    splats = raw_splats.reshape((-1, stride_f))
    pos_u = splats[:, 0:3]
    cids = np.round(splats[:, 15]).astype(np.int32)
    cids[cids == 8] = 0

    tagged = 0
    for c in top_candidates:
        cp = np.array(c["unity_pos"], dtype=np.float32)
        rad_u = max(0.75, (c["diameter_nm"] * 0.55) * 0.1)
        d2 = np.sum((pos_u - cp[None, :]) ** 2, axis=1)
        hit = (cids == 0) & (d2 <= rad_u * rad_u)
        cids[hit] = 8
        tagged += int(hit.sum())

    splats[:, 15] = cids.astype(np.float32)
    splats.tofile(splats_path)
    print(f"  [splats] Tagged {tagged:,} unassigned splats as class_id=8 (Unannotated Dark Matter)")

    ctx = json.loads(json.dumps(SPECIMEN_CONTEXTS[prefix]))
    for item in ctx["legend"]:
        if "Dark Matter" in item["name"]:
            item["count"] = len(top_candidates)
    manifest["specimen_context"] = ctx
    manifest["dark_matter_candidates"] = top_candidates
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [saved] Updated {manifest_path.name}")


def main() -> int:
    for prefix in ("cell_10301", "rawtilt_10301", "lysate_10440"):
        process_dataset(prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
