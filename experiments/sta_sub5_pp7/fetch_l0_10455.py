#!/usr/bin/env python3
"""
Step 1 of Sub-5 Å PP7 VLP Pipeline (CZI DS 10455 / 25aug25a_Position_101 @ 1.500 Å/px, Nyquist 3.00 Å):
Streams all 256 L0 OME-Zarr chunks (31 x 4096 x 4096 float32 = 2.08 GB uncompressed, ~700 MB over S3)
directly into raw_tilts_l0_31x4096x4096.npy (ZERO real-space warping -> 100% unblurred 3.0 Å Nyquist!).
Also downloads the CTFFIND text file for cross-verification.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numcodecs
import numpy as np
import requests

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
S3 = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"
PREFIX = "10455/25aug25a_Position_101"
ZARR = f"{S3}/{PREFIX}/TiltSeries/100/25aug25a_Position_101.zarr"
RAW_CACHE = OUT / "raw_tilts_l0_31x4096x4096.npy"


def main() -> int:
    # Download CTFFIND text file too
    ctf_p = OUT / "25aug25a_Position_101_CTFFIND_format_CTF.txt"
    if not ctf_p.exists():
        r = requests.get(f"{S3}/{PREFIX}/TiltSeries/100/25aug25a_Position_101_CTFFIND_format_CTF.txt", timeout=30)
        if r.status_code == 200:
            ctf_p.write_bytes(r.content)
            print(f"  [saved] {ctf_p.name} ({len(r.content)} bytes)", flush=True)

    if RAW_CACHE.exists():
        print(f"  [cache] {RAW_CACHE.name} ({RAW_CACHE.stat().st_size / 1e9:.2f} GB)", flush=True)
        return 0

    t0 = time.time()
    z0 = requests.get(f"{ZARR}/0/.zarray", timeout=20).json()
    shape = tuple(z0["shape"])
    chunks = tuple(z0["chunks"])
    dtype = np.dtype(z0["dtype"])
    sep = z0.get("dimension_separator", ".")
    comp_cfg = z0.get("compressor")

    n_cz = (shape[0] + chunks[0] - 1) // chunks[0]
    n_cy = (shape[1] + chunks[1] - 1) // chunks[1]
    n_cx = (shape[2] + chunks[2] - 1) // chunks[2]
    tasks = [(iz, iy, ix) for iz in range(n_cz) for iy in range(n_cy) for ix in range(n_cx)]
    print(f"  [zarr-L0] Streaming {shape} @ 1.500 Å/px ({len(tasks)} chunks, {chunks}) from CZI S3...", flush=True)

    # Pre-allocate directly as disk-backed memmap so peak RAM stays tiny (<200 MB)!
    tmp_path = OUT / "raw_tilts_l0_31x4096x4096.tmp.npy"
    arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=shape)

    def fetch_one(c):
        iz, iy, ix = c
        key = sep.join(str(k) for k in c)
        for attempt in range(3):
            try:
                r = requests.get(f"{ZARR}/0/{key}", timeout=90)
                if r.status_code == 404:
                    return c, None
                r.raise_for_status()
                comp = numcodecs.get_codec(comp_cfg) if comp_cfg else None
                raw = comp.decode(r.content) if comp else r.content
                blk = np.frombuffer(raw, dtype=dtype).reshape(chunks).astype(np.float32)
                return c, blk
            except Exception as e:
                if attempt == 2:
                    raise e
                time.sleep(1.0)

    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_one, c) for c in tasks]
        for fut in as_completed(futs):
            (iz, iy, ix), blk = fut.result()
            if blk is not None:
                z0_i, z1_i = iz * chunks[0], min((iz + 1) * chunks[0], shape[0])
                y0_i, y1_i = iy * chunks[1], min((iy + 1) * chunks[1], shape[1])
                x0_i, x1_i = ix * chunks[2], min((ix + 1) * chunks[2], shape[2])
                arr[z0_i:z1_i, y0_i:y1_i, x0_i:x1_i] = blk[: z1_i - z0_i, : y1_i - y0_i, : x1_i - x0_i]
            done += 1
            if done % 32 == 0 or done == len(tasks):
                print(f"    fetched {done}/{len(tasks)} chunks ({time.time() - t0:.1f}s)", flush=True)

    arr.flush()
    del arr
    tmp_path.rename(RAW_CACHE)
    print(f"  [saved] {RAW_CACHE.name} ({RAW_CACHE.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
