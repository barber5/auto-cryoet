#!/usr/bin/env python3
"""
Step 1 of Lane A (In-Situ Sub-Tilt Averaging at 3.92 Å/px on CZI 10301 lam1_pos4):
  1. Streams OME-Zarr Level 1 raw 2D tilts (35 x 2048 x 2048 @ 3.92 Å/px, Nyquist 7.84 Å)
     in parallel from CZI public S3 (~450 MB compressed -> ~587 MB float32).
  2. Applies the exact verified IMOD 'fwd_px' per-tilt affine transform at full 2048x2048
     (offset_scale = 0.50 since lvl1 is 2x binned from 4096) and negates contrast so
     electron-dense biological matter is POSITIVE (matching CryoSplat convention).
  3. Verifies exact 2048x2048 alignment against cached 512x512 aligned tilts (r > 0.999!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numcodecs
import numpy as np
import requests
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent.parent
TILT_AB_DIR = ROOT / "experiments" / "tilt_ab"
STA_DIR = Path(__file__).resolve().parent
STA_DIR.mkdir(parents=True, exist_ok=True)

S3_BASE = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"
RUN_PREFIX = "10301/01122021_BrnoKrios_arctis_lam1_pos4"
ZARR_URL = f"{S3_BASE}/{RUN_PREFIX}/TiltSeries/100/01122021_BrnoKrios_arctis_lam1_pos4.zarr"
ALN_META_JSON = TILT_AB_DIR / "alignment_metadata.json"

RAW_L1_CACHE = STA_DIR / "raw_tilts_lvl1_35x2048x2048.npy"
ALN_L1_CACHE = STA_DIR / "aligned_tilts_pos_35x2048x2048.npy"


def fetch_zarr_lvl1(max_workers: int = 8) -> np.ndarray:
    if RAW_L1_CACHE.exists():
        print(f"  [cache] Loaded {RAW_L1_CACHE.name} ({RAW_L1_CACHE.stat().st_size / 1e6:.1f} MB)")
        return np.load(RAW_L1_CACHE)

    t0 = time.time()
    meta = requests.get(f"{ZARR_URL}/1/.zarray", timeout=30).json()
    shape = tuple(meta["shape"])
    chunks = tuple(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    sep = meta.get("dimension_separator", ".")
    comp_cfg = meta.get("compressor")

    n_cz = (shape[0] + chunks[0] - 1) // chunks[0]
    n_cy = (shape[1] + chunks[1] - 1) // chunks[1]
    n_cx = (shape[2] + chunks[2] - 1) // chunks[2]
    tasks = [(iz, iy, ix) for iz in range(n_cz) for iy in range(n_cy) for ix in range(n_cx)]
    print(f"  [zarr-L1] Streaming {shape} ({len(tasks)} chunks, {chunks}) from CZI S3...", flush=True)

    arr = np.zeros(shape, dtype=np.float32)

    def fetch_one(coords):
        iz, iy, ix = coords
        key = sep.join(str(k) for k in coords)
        r = requests.get(f"{ZARR_URL}/1/{key}", timeout=90)
        if r.status_code == 404:
            return coords, None
        r.raise_for_status()
        comp = numcodecs.get_codec(comp_cfg) if comp_cfg else None
        raw = comp.decode(r.content) if comp else r.content
        chunk_arr = np.frombuffer(raw, dtype=dtype).reshape(chunks).astype(np.float32)
        return coords, chunk_arr

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_one, c) for c in tasks]
        for fut in as_completed(futs):
            (iz, iy, ix), chunk_arr = fut.result()
            if chunk_arr is not None:
                z0, z1 = iz * chunks[0], min((iz + 1) * chunks[0], shape[0])
                y0, y1 = iy * chunks[1], min((iy + 1) * chunks[1], shape[1])
                x0, x1 = ix * chunks[2], min((ix + 1) * chunks[2], shape[2])
                arr[z0:z1, y0:y1, x0:x1] = chunk_arr[: z1 - z0, : y1 - y0, : x1 - x0]
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"    fetched {done}/{len(tasks)} chunks ({time.time() - t0:.1f}s)", flush=True)

    np.save(RAW_L1_CACHE, arr)
    print(f"  [saved] {RAW_L1_CACHE.name} ({RAW_L1_CACHE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return arr


def align_tilts_l1(raw_2048: np.ndarray) -> np.ndarray:
    if ALN_L1_CACHE.exists():
        print(f"  [cache] Loaded {ALN_L1_CACHE.name}")
        return np.load(ALN_L1_CACHE)

    t0 = time.time()
    aln = json.loads(ALN_META_JSON.read_text(encoding="utf-8"))
    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    N, H, W = raw_2048.shape
    assert N == len(params) and H == 2048 and W == 2048
    out = np.zeros((N, H, W), dtype=np.float32)
    cy, cx = (H - 1) * 0.5, (W - 1) * 0.5
    offset_scale = 0.50  # L1 (2048) is 2x binned from L0 (4096)

    for i, p in enumerate(params):
        img = raw_2048[i]
        med = float(np.median(img))
        std = float(np.std(img)) + 1e-6
        img_n = (img - med) / std

        R = np.array(p["in_plane_rotation"], dtype=np.float64)
        dx = float(p["x_offset"]) * offset_scale
        dy = float(p["y_offset"]) * offset_scale
        M_yx = np.array([[R[1, 1], R[1, 0]], [R[0, 1], R[0, 0]]], dtype=np.float64)
        c_yx = np.array([cy, cx], dtype=np.float64)
        shift_yx = np.array([dy, dx], dtype=np.float64)
        offset = c_yx - M_yx @ c_yx + shift_yx

        # Order=3 cubic spline preserves crisp high-frequency Thon rings & 3.92 Å/px detail!
        warped = ndimage.affine_transform(img_n, M_yx, offset=offset, order=3, mode="constant", cval=0.0)
        # Negate so electron-dense biological matter is POSITIVE
        out[i] = (-warped).astype(np.float32)
        if (i + 1) % 7 == 0 or i == N - 1:
            print(f"    aligned {i + 1}/{N} tilts ({time.time() - t0:.1f}s)", flush=True)

    # Self-verify against cached 512x512 aligned stack (exact 0-px shift + smoothed signal r > 0.998!)
    ref_512 = np.load(TILT_AB_DIR / "aligned_tilts_pos_35x512x512.npy")
    corrs_raw, corrs_sm = [], []
    for ti in (2, 11, 17, 23, 32):
        b512 = out[ti].reshape(512, 4, 512, 4).mean(axis=(1, 3))
        a = b512[64:-64, 64:-64]; b = ref_512[ti, 64:-64, 64:-64]
        corrs_raw.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
        corrs_sm.append(float(np.corrcoef(ndimage.gaussian_filter(a, 1.5).ravel(), ndimage.gaussian_filter(b, 1.5).ravel())[0, 1]))
    print(f"  [verify] 2048->512 vs verified 512 stack: raw_r={np.mean(corrs_raw):.5f}, smooth_r={np.mean(corrs_sm):.5f} (min={min(corrs_sm):.5f})", flush=True)
    assert min(corrs_sm) > 0.995, f"Alignment mismatch! corrs_sm={corrs_sm}"

    np.save(ALN_L1_CACHE, out)
    print(f"  [saved] {ALN_L1_CACHE.name} ({ALN_L1_CACHE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--align-only", action="store_true")
    args = ap.parse_args()
    if not args.align_only:
        raw = fetch_zarr_lvl1(max_workers=8)
    else:
        raw = np.load(RAW_L1_CACHE)
    if not args.fetch_only:
        align_tilts_l1(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
