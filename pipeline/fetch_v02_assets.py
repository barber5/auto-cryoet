#!/usr/bin/env python3
"""
Fetch v0.2 upgraded CryoSplat assets:
  1. Missing RCSB PDB biological assemblies so ZERO cartoon spheres remain:
       - 6SCJ.cif            (Human Thyroglobulin)
       - 1FA2.cif            (Beta-amylase)
       - 1DWN-assembly1.cif  (Full 180-chain icosahedral PP7 Virus-Like Capsid!)
       - 6ZPO.cif            (Mitochondrial F1Fo ATP Synthase)
  2. Real intact eukaryotic cell lamella subvolume (CZI Dataset 10301,
     01122021_BrnoKrios_arctis_lam1_pos4) streamed directly from cloud-optimized
     OME-Zarr scale 1 (15.68 Å/voxel) — only ~10-25 MB instead of 2.1 GB! —
     plus real oriented picks for Mitochondrial ATP Synthase & Cytosolic Ribosomes
     and real MemBrain membrane segmentation mask!
"""

import gzip
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import mrcfile
import numpy as np
import numcodecs
import requests
import zarr

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDB_DIR = DATA_DIR / "pdb"
CELL_DIR = DATA_DIR / "czi_10301"
PDB_DIR.mkdir(parents=True, exist_ok=True)
CELL_DIR.mkdir(parents=True, exist_ok=True)

S3_BASE = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"

NEW_PDBS = {
    "thyroglobulin": ("6SCJ", "https://files.rcsb.org/download/6SCJ.cif.gz", "Human Thyroglobulin"),
    "beta_amylase": ("1FA2", "https://files.rcsb.org/download/1FA2.cif.gz", "Beta-amylase"),
    "pp7_vlp": ("1DWN-assembly1", "https://files.rcsb.org/download/1DWN-assembly1.cif.gz", "PP7 Icosahedral VLP Capsid"),
    "atp_synthase": ("6ZPO", "https://files.rcsb.org/download/6ZPO.cif.gz", "Mitochondrial F1Fo ATP Synthase"),
}


def download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"  [fetch] {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        written = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
        print(f"  [saved] {dest.name} ({written / 1e6:.2f} MB)")
    tmp.replace(dest)
    return dest


def fetch_new_pdbs():
    print("\n=== Fetching Missing Real RCSB PDB Biological Assemblies ===")
    for key, (stem, url, desc) in NEW_PDBS.items():
        gz = PDB_DIR / f"{stem}.cif.gz"
        cif = PDB_DIR / f"{stem}.cif"
        if not cif.exists():
            download_file(url, gz)
            with gzip.open(gz, "rb") as src, open(cif, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  [unzip] {cif.name} ({cif.stat().st_size / 1e6:.2f} MB) — {desc}")
        else:
            print(f"  [cache] {cif.name} — {desc}")


def fetch_zarr_array_http(zarr_prefix_url: str, level: str = "1") -> np.ndarray:
    """Download a compact scale-level Zarr v2 array over plain HTTPS using .zarray + chunks."""
    meta_url = f"{zarr_prefix_url}/{level}/.zarray"
    r = requests.get(meta_url, timeout=30)
    r.raise_for_status()
    meta = r.json()
    shape = tuple(meta["shape"])
    chunks = tuple(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    sep = meta.get("dimension_separator", ".")
    comp_cfg = meta.get("compressor")
    compressor = numcodecs.get_codec(comp_cfg) if comp_cfg else None

    print(f"  [zarr] Level {level}: shape={shape}, chunks={chunks}, dtype={dtype}, sep='{sep}'")
    arr = np.zeros(shape, dtype=dtype)

    n_cz = (shape[0] + chunks[0] - 1) // chunks[0]
    n_cy = (shape[1] + chunks[1] - 1) // chunks[1]
    n_cx = (shape[2] + chunks[2] - 1) // chunks[2]
    total_chunks = n_cz * n_cy * n_cx
    print(f"  [zarr] Fetching {total_chunks} compressed chunks ({n_cz}x{n_cy}x{n_cx})...")

    fetched = 0
    for iz in range(n_cz):
        for iy in range(n_cy):
            for ix in range(n_cx):
                key = sep.join(str(k) for k in (iz, iy, ix))
                cu = f"{zarr_prefix_url}/{level}/{key}"
                rc = requests.get(cu, timeout=60)
                if rc.status_code == 404:
                    continue
                rc.raise_for_status()
                raw = compressor.decode(rc.content) if compressor else rc.content
                chunk_arr = np.frombuffer(raw, dtype=dtype).reshape(chunks)

                z0, z1 = iz * chunks[0], min((iz + 1) * chunks[0], shape[0])
                y0, y1 = iy * chunks[1], min((iy + 1) * chunks[1], shape[1])
                x0, x1 = ix * chunks[2], min((ix + 1) * chunks[2], shape[2])
                arr[z0:z1, y0:y1, x0:x1] = chunk_arr[: z1 - z0, : y1 - y0, : x1 - x0]
                fetched += 1
    print(f"  [zarr] Assembled volume from {fetched}/{total_chunks} chunks!")
    return arr


def parse_oriented_ndjson(path: Path) -> List[Dict[str, Any]]:
    pts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            loc = obj.get("location")
            if isinstance(loc, dict) and all(k in loc for k in ("x", "y", "z")):
                entry: Dict[str, Any] = {"x": float(loc["x"]), "y": float(loc["y"]), "z": float(loc["z"])}
                if "xyz_rotation_matrix" in obj:
                    entry["rot"] = obj["xyz_rotation_matrix"]
                pts.append(entry)
    return pts


def fetch_czi_10301_intact_cell():
    print("\n=== Streaming Real Intact Eukaryotic Cell (CZI Dataset 10301: Mitochondrion + Membranes + Ribosomes) ===")
    run_name = "01122021_BrnoKrios_arctis_lam1_pos4"
    vs_prefix = f"10301/{run_name}/Reconstructions/VoxelSpacing7.840"
    zarr_url = f"{S3_BASE}/{vs_prefix}/Tomograms/100/{run_name}.zarr"

    mrc_out = CELL_DIR / f"{run_name}_scale1.mrc"
    if not mrc_out.exists():
        # Level 1 = 2x binned -> 15.68 Å/voxel (~1.57 nm/voxel), super crisp membranes & ribosomes!
        vol = fetch_zarr_array_http(zarr_url, level="1").astype(np.float32)
        with mrcfile.new(mrc_out, overwrite=True) as mrc:
            mrc.set_data(vol)
            mrc.voxel_size = 15.68
        print(f"  [saved] {mrc_out.name} ({mrc_out.stat().st_size / 1e6:.1f} MB, shape={vol.shape}, 15.68 Å/voxel)")
    else:
        print(f"  [cache] {mrc_out.name}")

    # Also check if MemBrain membrane segmentation OME-Zarr exists at level 1!
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    r = requests.get(S3_BASE, params={"list-type": "2", "prefix": f"{vs_prefix}/Annotations/", "max-keys": "300"}, timeout=30)
    root = ET.fromstring(r.text)
    keys = [c.findtext("s3:Key", "", ns) for c in root.findall("s3:Contents", ns)]

    ann_dir = CELL_DIR / "annotations"
    ann_dir.mkdir(exist_ok=True)
    picks_by_class: Dict[str, List[Dict[str, Any]]] = {}

    ann_targets = [
        ("atp_synthase", "mitochondrial_proton_transporting_atp_synthase_complex"),
        ("cytosolic_ribosome", "cytosolic_ribosome"),
    ]
    for label, substr in ann_targets:
        matches = [k for k in keys if substr in k and k.endswith(".ndjson")]
        if matches:
            k = matches[0]
            dest = ann_dir / Path(k).name
            download_file(f"{S3_BASE}/{k}", dest)
            raw_pts = parse_oriented_ndjson(dest)
            # Scale 0 voxel coords -> Scale 1 voxel coords (divide by 2.0!)
            scaled = []
            for p in raw_pts:
                sp = {"x": p["x"] * 0.5, "y": p["y"] * 0.5, "z": p["z"] * 0.5}
                if "rot" in p:
                    sp["rot"] = p["rot"]
                scaled.append(sp)
            picks_by_class[label] = scaled
            print(f"  [picks] {label}: {len(scaled)} oriented cellular picks (mapped to scale-1)")

    # Look for membrain segmentation zarr (so we can highlight REAL curved mitochondrial cristae!)
    membrain_zarr_keys = [k for k in keys if "membrain" in k.lower() and ".zarr/1/.zarray" in k]
    mem_mrc_out = CELL_DIR / f"{run_name}_membrain_scale1.mrc"
    if membrain_zarr_keys and not mem_mrc_out.exists():
        z_base = membrain_zarr_keys[0].split("/1/.zarray")[0]
        print(f"  [membrain] Streaming real MemBrain lipid membrane mask from {z_base}...")
        mem = fetch_zarr_array_http(f"{S3_BASE}/{z_base}", level="1").astype(np.uint8)
        with mrcfile.new(mem_mrc_out, overwrite=True) as mrc:
            mrc.set_data(mem)
            mrc.voxel_size = 15.68
        print(f"  [saved] {mem_mrc_out.name} ({mem_mrc_out.stat().st_size / 1e6:.1f} MB)")

    manifest = {
        "dataset_id": 10301,
        "dataset_title": "Intact Eukaryotic Cellular Lamella — Mitochondrial Cristae, ATP Synthase & Ribosomes",
        "run_name": run_name,
        "tomogram_name": f"{run_name}_scale1",
        "voxel_spacing_angstrom": 15.68,
        "local_mrc": str(mrc_out),
        "membrane_mask_mrc": str(mem_mrc_out) if mem_mrc_out.exists() else "",
        "picks_by_class": picks_by_class,
    }
    mpath = CELL_DIR / "source_manifest_10301.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved intact cell manifest -> {mpath}")


def main() -> int:
    fetch_new_pdbs()
    fetch_czi_10301_intact_cell()
    return 0


if __name__ == "__main__":
    sys.exit(main())
