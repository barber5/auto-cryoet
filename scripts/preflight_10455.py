#!/usr/bin/env python3
"""
Pre-flight Astra verification on CZI DS 10455 (25aug25a_Position_101, PP7 VLP @ 1.50 Å/px):
  1. Downloads tiny metadata files (tiltseries_metadata.json, alignment_metadata.json, .aln, and annotation .ndjson files).
  2. Streams ONLY the 0° tilt (z=15) at full L0 (4096x4096 @ 1.50 Å/px) to verify crisp Thon rings down to 3.5-5.0 Å!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numcodecs
import numpy as np
import requests

OUT = Path(__file__).resolve().parents[1] / "experiments" / "sta_sub5_pp7"
OUT.mkdir(parents=True, exist_ok=True)

S3 = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"
PREFIX = "10455/25aug25a_Position_101"
ZARR = f"{S3}/{PREFIX}/TiltSeries/100/25aug25a_Position_101.zarr"

def dl(rel_path: str, name: str) -> Path:
    dest = OUT / name
    if not dest.exists():
        r = requests.get(f"{S3}/{rel_path}", timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest

t0 = time.time()
ts_p = dl(f"{PREFIX}/TiltSeries/100/tiltseries_metadata.json", "tiltseries_metadata.json")
aln_p = dl(f"{PREFIX}/Alignments/100/alignment_metadata.json", "alignment_metadata.json")
aretomo_p = dl(f"{PREFIX}/Alignments/100/25aug25a_Position_101.aln", "25aug25a_Position_101.aln")

for aid in ("101", "102", "103"):
    p = dl(f"{PREFIX}/Reconstructions/VoxelSpacing4.995/Annotations/{aid}/pseudomonas_phage_pp7_vlp-1.0_orientedpoint.ndjson", f"pp7_ann_{aid}.ndjson")
    meta_a = dl(f"{PREFIX}/Reconstructions/VoxelSpacing4.995/Annotations/{aid}/pseudomonas_phage_pp7_vlp-1.0.json", f"pp7_ann_{aid}_meta.json")
    n_lines = sum(1 for ln in p.read_text().splitlines() if ln.strip())
    am = json.loads(meta_a.read_text())
    print(f"  Ann {aid}: N={n_lines:4d} | method={am.get('annotation_method')} | software={am.get('annotation_software')} | dep={am.get('deposition_id')}")

print("\n=== AreTomo3 .aln header & first 10 lines ===")
for ln in aretomo_p.read_text().splitlines()[:12]:
    print("  ", ln)

# Stream ONLY the 0-deg tilt (z=15) from L0 zarr (chunks=[256, 256, 256] -> wait, z chunk 0 holds ALL 31 tilts? Let's check!)
z0 = requests.get(f"{ZARR}/0/.zarray", timeout=15).json()
print(f"\n=== Zarr L0 info: shape={z0['shape']}, chunks={z0['chunks']}, dtype={z0['dtype']}, comp={z0.get('compressor')} ===")
# Wait: chunks=[256, 256, 256] means ONE z-chunk holds ALL 31 tilts for a 256x256 XY tile!
# So streaming just 16 central XY chunks (1024x1024 across all 31 tilts = 16 * 31 * 256 * 256 * 4 B = 130 MB uncompressed, ~45 MB compressed) gives us instant Thon-ring check on ALL 31 tilts!
# Let's stream just 4 central XY chunks (iy in [7,8], ix in [7,8] -> 512x512 central patch across all 31 tilts = ~11 MB!)
sep = z0.get("dimension_separator", ".")
comp = numcodecs.get_codec(z0["compressor"]) if z0.get("compressor") else None
dtype = np.dtype(z0["dtype"])
chunks = tuple(z0["chunks"])
shape = tuple(z0["shape"])

# Stream 4x4 = 16 central XY chunks (iy=6..9, ix=6..9 -> 1024x1024 across all 31 tilts!)
patch_31 = np.zeros((shape[0], 1024, 1024), dtype=np.float32)
coords = [(0, iy, ix) for iy in range(6, 10) for ix in range(6, 10)]
def fetch_c(c):
    key = sep.join(str(k) for k in c)
    r = requests.get(f"{ZARR}/0/{key}", timeout=60)
    r.raise_for_status()
    raw = comp.decode(r.content) if comp else r.content
    arr = np.frombuffer(raw, dtype=dtype).reshape(chunks)[:shape[0]]
    return c, arr.astype(np.float32)

with ThreadPoolExecutor(max_workers=8) as ex:
    for (_, iy, ix), arr in ex.map(fetch_c, coords):
        y0 = (iy - 6) * 256; x0 = (ix - 6) * 256
        patch_31[:, y0:y0+256, x0:x0+256] = arr
print(f"  Streamed 1024x1024 central L0 patch (all 31 tilts @ 1.50 Å/px) in {time.time()-t0:.1f}s!")

# Check REAL 2D Thon-ring correlation across 10-5 Å and 6-3.5 Å on tilts 13, 14, 15, 16, 17!
ts_meta = json.loads(ts_p.read_text())
psps = {int(s["z_index"]): s for s in ts_meta["per_section_parameter"]}
V = float(ts_meta["acceleration_voltage"])
cs = float(ts_meta["spherical_aberration_constant"]) * 1e7
lam = 12.2639 / math.sqrt(V + 0.97845e-6 * V * V)
px = float(ts_meta["pixel_spacing"])
w = 0.07; wp = math.sqrt(1 - w*w)

tile = 512; stride = 128
win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
fy = np.fft.fftfreq(tile, d=px)[:, None]
fx = np.fft.rfftfreq(tile, d=px)[None, :]
k = np.sqrt(fx*fx + fy*fy)

kbins = np.linspace(0.05, 0.31, 220)  # 20 Å down to 3.2 Å!
k_mid = 0.5 * (kbins[:-1] + kbins[1:])
bmasks = [(k >= kbins[i]) & (k < kbins[i+1]) for i in range(len(k_mid))]

print(f"\n=== Real L0 ({px:.3f} Å/px, Nyq={2*px:.2f} Å) Thon-Ring Check Down to 3.5 Å! ===")
for ti in (5, 12, 14, 15, 16, 20, 25):
    img = patch_31[ti]
    acc = np.zeros((tile, tile // 2 + 1), dtype=np.float64); cnt = 0
    for y in range(0, 1024 - tile + 1, stride):
        for x in range(0, 1024 - tile + 1, stride):
            p = (img[y:y+tile, x:x+tile] - img[y:y+tile, x:x+tile].mean()) * win
            f = np.fft.rfft2(p)
            acc += f.real**2 + f.imag**2; cnt += 1
    psd = np.log1p(acc / cnt)
    rad = np.array([psd[m].mean() for m in bmasks])
    osc = rad - np.polyval(np.polyfit(k_mid, rad, 5), k_mid)
    s = psps[ti]
    df_meta = 0.5 * (float(s["major_defocus"]) + float(s["minor_defocus"]))
    # Sweep df around metadata +/- 5000 Å in 100 Å steps
    dfs = np.arange(max(5000.0, df_meta - 5000.0), df_meta + 5001.0, 100.0)
    chi = math.pi * lam * dfs[:, None] * (k_mid[None, :]**2) - 0.5 * math.pi * cs * (lam**3) * (k_mid[None, :]**4)
    c2 = (wp * np.sin(chi) + w * np.cos(chi))**2
    c2 -= c2.mean(axis=1, keepdims=True)
    # Check 12-5 Å band AND 5.5-3.5 Å band!!
    m_mid = (k_mid >= 1/12.0) & (k_mid <= 1/5.0)
    m_hi = (k_mid >= 1/5.5) & (k_mid <= 1/3.5)
    c_mid = (c2[:, m_mid] @ (osc[m_mid] - osc[m_mid].mean())) / (np.linalg.norm(c2[:, m_mid], axis=1) * np.linalg.norm(osc[m_mid] - osc[m_mid].mean()) + 1e-12)
    best_i = int(np.argmax(c_mid))
    df_fit = float(dfs[best_i])
    chi_f = math.pi * lam * df_fit * (k_mid**2) - 0.5 * math.pi * cs * (lam**3) * (k_mid**4)
    c2_f = (wp * np.sin(chi_f) + w * np.cos(chi_f))**2
    def band_r(mask):
        a = osc[mask] - osc[mask].mean(); b = c2_f[mask] - c2_f[mask].mean()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  ti={ti:2d} (order={s.get('frame_acquisition_order')}, df_meta={df_meta:6.0f} Å -> df_fit={df_fit:6.0f} Å): r(12-5Å)={band_r(m_mid):+.3f} | r(5.5-3.5Å)={band_r(m_hi):+.3f}")
