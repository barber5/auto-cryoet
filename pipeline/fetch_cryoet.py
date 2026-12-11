#!/usr/bin/env python3
"""
Fetch a real experimental Cryo-ET tomogram (.mrc) + ground-truth macromolecule picks
(.ndjson) directly from the Chan Zuckerberg Initiative (CZI) CryoET Data Portal public
AWS S3 bucket (Dataset 10440: CZII CryoET Object Identification experimental dataset),
plus real atomic PDB/mmCIF structures (80S ribosome, apo-ferritin, beta-galactosidase)
from RCSB PDB.

Everything is saved under CryoSplat/data/ with zero credentials required.
"""

import gzip
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

S3_BASE = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"
DATASET_ID = 10440

# Real atomic complexes present in CZI Dataset 10440 (and living cells)
PDB_TARGETS = {
    "ribosome": ("4UG0", "Human 80S Ribosome"),
    "apo-ferritin": ("4V1W", "Apo-ferritin 24-mer"),
    "beta-galactosidase": ("6X1Q", "Beta-galactosidase tetramer"),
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


def s3_list(prefix: str, delimiter: Optional[str] = None, max_keys: int = 1000) -> Dict[str, List[Dict[str, Any]]]:
    params: Dict[str, Any] = {"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)}
    if delimiter:
        params["delimiter"] = delimiter
    r = requests.get(S3_BASE, params=params, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    prefixes = [el.text for el in root.findall("s3:CommonPrefixes/s3:Prefix", ns) if el.text]
    objects = []
    for c in root.findall("s3:Contents", ns):
        k = c.findtext("s3:Key", default="", namespaces=ns)
        sz = int(c.findtext("s3:Size", default="0", namespaces=ns))
        if k:
            objects.append({"key": k, "size": sz})
    return {"prefixes": prefixes, "objects": objects}


def discover_czi_10440_run() -> Dict[str, Any]:
    """Browse public S3 bucket for Dataset 10440 to find a denoised .mrc + annotations."""
    top = s3_list(f"{DATASET_ID}/", delimiter="/")
    run_prefixes = [p for p in top["prefixes"] if "TS_" in p]
    if not run_prefixes:
        run_prefixes = [p for p in top["prefixes"] if not p.endswith("Images/") and not p.endswith("Metadata/")]
    if not run_prefixes:
        raise RuntimeError(f"No runs found under s3://cryoet-data-portal-public/{DATASET_ID}/: {top}")

    # Pick first experimental run (e.g., 10440/TS_5_4/)
    run_prefix = run_prefixes[0]
    run_name = run_prefix.rstrip("/").split("/")[-1]
    print(f"[czi] Selected run: {run_name} ({run_prefix})")

    # List Reconstructions (tomograms & annotations)
    recon = s3_list(f"{run_prefix}Reconstructions/", delimiter="/")
    vs_prefixes = recon["prefixes"]
    if not vs_prefixes:
        raise RuntimeError(f"No voxel spacing dirs under {run_prefix}Reconstructions/")

    # Prefer ~10 Å voxel spacing (e.g., VoxelSpacing10.000/)
    vs_prefixes.sort(key=lambda p: (0 if "10." in p else 1, p))
    vs_prefix = vs_prefixes[0]
    print(f"[czi] Voxel spacing dir: {vs_prefix}")

    # List all Tomograms/*.mrc and Annotations/*
    tomo_objs = s3_list(f"{vs_prefix}Tomograms/", max_keys=200)["objects"]
    mrc_objs = [o for o in tomo_objs if o["key"].endswith(".mrc")]
    if not mrc_objs:
        raise RuntimeError(f"No .mrc files found under {vs_prefix}Tomograms/")

    # Prefer denoised tomogram, then smallest reasonable size
    def score_mrc(o: Dict[str, Any]):
        k = o["key"].lower()
        pref = 2 if "denois" in k else (1 if "wbp" in k else 0)
        return (pref, -o["size"])

    mrc_objs.sort(key=score_mrc, reverse=True)
    chosen_mrc = mrc_objs[0]
    print(f"[czi] Chosen tomogram: {chosen_mrc['key']} ({chosen_mrc['size'] / 1e6:.1f} MB)")

    # List Annotations
    ann_objs = s3_list(f"{vs_prefix}Annotations/", max_keys=500)["objects"]
    ndjson_objs = [o for o in ann_objs if o["key"].endswith(".ndjson")]
    json_meta_objs = [o for o in ann_objs if o["key"].endswith(".json")]
    print(f"[czi] Found {len(ndjson_objs)} .ndjson annotation files and {len(json_meta_objs)} .json metadata files")

    # Parse voxel spacing from directory name (e.g. VoxelSpacing10.000)
    vs_val = 10.0
    for part in vs_prefix.split("/"):
        if part.startswith("VoxelSpacing"):
            try:
                vs_val = float(part.replace("VoxelSpacing", ""))
            except ValueError:
                pass

    return {
        "dataset_id": DATASET_ID,
        "dataset_title": "CZII CryoET Object Identification - Experimental Training Dataset",
        "run_name": run_name,
        "tomogram_name": Path(chosen_mrc["key"]).stem,
        "voxel_spacing_angstrom": vs_val,
        "mrc_key": chosen_mrc["key"],
        "mrc_url": f"{S3_BASE}/{chosen_mrc['key']}",
        "ndjson_objs": ndjson_objs,
        "json_meta_objs": json_meta_objs,
    }


def parse_ndjson_points(path: Path) -> List[Dict[str, float]]:
    pts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            loc = obj.get("location")
            if isinstance(loc, dict) and all(k in loc for k in ("x", "y", "z")):
                pts.append({"x": float(loc["x"]), "y": float(loc["y"]), "z": float(loc["z"])})
    return pts


def fetch_pdb_structures() -> Dict[str, str]:
    pdb_dir = DATA_DIR / "pdb"
    pdb_dir.mkdir(exist_ok=True)
    out = {}
    for key, (pdb_id, desc) in PDB_TARGETS.items():
        url = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
        gz_path = pdb_dir / f"{pdb_id}.cif.gz"
        cif_path = pdb_dir / f"{pdb_id}.cif"
        if not cif_path.exists():
            download_file(url, gz_path)
            with gzip.open(gz_path, "rb") as src, open(cif_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  [unzip] {cif_path.name} ({cif_path.stat().st_size / 1e6:.2f} MB) — {desc}")
        else:
            print(f"  [cache] {cif_path.name} — {desc}")
        out[key] = str(cif_path)
    return out


def main() -> int:
    print("=== CryoSplat Data Fetcher (CZI CryoET S3 + RCSB PDB) ===")
    info = discover_czi_10440_run()

    tomo_dir = DATA_DIR / "czi_10440"
    tomo_dir.mkdir(exist_ok=True)

    # Download MRC tomogram
    mrc_dest = tomo_dir / f"{info['run_name']}_{Path(info['mrc_key']).name}"
    download_file(info["mrc_url"], mrc_dest)
    info["local_mrc"] = str(mrc_dest)

    # Download annotation metadata JSONs & point NDJSONs
    ann_dir = tomo_dir / "annotations"
    ann_dir.mkdir(exist_ok=True)

    # Map folder/prefix -> friendly object name via annotation .json sidecars
    name_by_prefix: Dict[str, str] = {}
    for obj in info["json_meta_objs"]:
        k = obj["key"]
        try:
            r = requests.get(f"{S3_BASE}/{k}", timeout=20)
            if r.status_code == 200:
                meta = r.json()
                obj_info = meta.get("annotation_object") or {}
                oname = obj_info.get("name") or Path(k).stem
                parent = str(Path(k).parent)
                name_by_prefix[parent] = oname
                name_by_prefix[Path(k).stem] = oname
        except Exception:
            pass

    picks_by_class: Dict[str, List[Dict[str, float]]] = {}
    for obj in info["ndjson_objs"]:
        k = obj["key"]
        fname = Path(k).name
        stem = Path(k).stem
        parent = str(Path(k).parent)
        # Try deriving class name from json metadata or filename
        cname = name_by_prefix.get(stem) or name_by_prefix.get(parent) or stem
        dest = ann_dir / f"{Path(parent).name}_{fname}"
        try:
            download_file(f"{S3_BASE}/{k}", dest)
            pts = parse_ndjson_points(dest)
            if pts:
                # Merge or store under clean name
                clean_name = cname.strip()
                if clean_name in picks_by_class:
                    # Keep the larger/first set rather than duplicating
                    if len(pts) > len(picks_by_class[clean_name]):
                        picks_by_class[clean_name] = pts
                else:
                    picks_by_class[clean_name] = pts
                print(f"  [picks] {clean_name}: {len(pts)} ground-truth 3D coordinates ({fname})")
        except Exception as e:
            print(f"  [warn] Skipping {fname}: {e}")

    info["picks_by_class"] = picks_by_class
    info.pop("ndjson_objs", None)
    info.pop("json_meta_objs", None)

    print("\nFetching real RCSB PDB macromolecular structures...")
    info["pdb_files"] = fetch_pdb_structures()

    manifest_path = DATA_DIR / "source_manifest.json"
    manifest_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSaved source manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
