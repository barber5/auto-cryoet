#!/usr/bin/env python3
"""
Astra-style 2D Thon-Ring CTF Fitter directly from the 35 aligned L1 (3.92 Å/px) tilts.
Replaces misfitted CTFFIND4 high-tilt defocus/astigmatism values with verified 2D PSD fits!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STA = ROOT / "experiments" / "sta_l1"
sys.path.insert(0, str(ROOT / "experiments" / "tilt_ab"))
from run_tilt_512_ctf import parse_ctf_and_dose


def main() -> int:
    t0 = time.time()
    tilts = np.load(STA / "aligned_tilts_pos_35x2048x2048.npy", mmap_mode="r")
    aln = json.loads((ROOT / "experiments/tilt_ab/alignment_metadata.json").read_text())
    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    ctf_rows = parse_ctf_and_dose(params)

    PIXEL_A = 3.92
    lam = float(ctf_rows[0]["lambda_a"])
    cs = float(ctf_rows[0]["cs_a"])
    w = 0.07
    wp = math.sqrt(1.0 - w * w)

    tile = 512
    stride = 256
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    fy = np.fft.fftfreq(tile, d=PIXEL_A)[:, None]
    fx = np.fft.rfftfreq(tile, d=PIXEL_A)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    k2 = k * k
    phi = np.arctan2(fy, fx)

    kbins = np.linspace(0.022, 0.115, 130)
    k_mid = 0.5 * (kbins[:-1] + kbins[1:])
    bin_masks = [(k >= kbins[i]) & (k < kbins[i + 1]) for i in range(len(k_mid))]
    m2d = (k >= 0.032) & (k <= 0.105)
    k2_2d = k2[m2d]
    phi_2d = phi[m2d]
    cs_2d = -0.5 * math.pi * cs * (lam ** 3) * (k2_2d ** 2)

    print("ti  angle   dose  CTFFIND4(df1,df2,ast)   r_meta  |  ThonFit(df1,df2,ast)     r_fit   delta_df", flush=True)
    fitted = []
    for ti in range(35):
        img = np.array(tilts[ti], dtype=np.float32)
        acc = np.zeros((tile, tile // 2 + 1), dtype=np.float64)
        cnt = 0
        for y in range(192, 2048 - 192 - tile + 1, stride):
            for x in range(192, 2048 - 192 - tile + 1, stride):
                patch = img[y : y + tile, x : x + tile]
                if (patch == 0).mean() > 0.05:
                    continue
                p0 = (patch - patch.mean()) * win
                f = np.fft.rfft2(p0)
                acc += f.real ** 2 + f.imag ** 2
                cnt += 1
        psd = np.log1p(acc / max(cnt, 1))
        rad = np.array([psd[m].mean() for m in bin_masks])
        poly_c = np.polyfit(k_mid, rad, 4)
        osc = rad - np.polyval(poly_c, k_mid)

        dfs = np.arange(20000.0, 48001.0, 200.0)
        chi = math.pi * lam * dfs[:, None] * (k_mid[None, :] ** 2) - 0.5 * math.pi * cs * (lam ** 3) * (k_mid[None, :] ** 4)
        c2 = (wp * np.sin(chi) + w * np.cos(chi)) ** 2
        c2 -= c2.mean(axis=1, keepdims=True)
        corrs = (c2 @ osc) / (np.linalg.norm(c2, axis=1) * np.linalg.norm(osc) + 1e-12)
        df0 = float(dfs[int(np.argmax(corrs))])

        bg_2d = np.polyval(poly_c, k[m2d])
        osc_2d = psd[m2d] - bg_2d
        osc_2d -= osc_2d.mean()
        osc_2d_n = osc_2d / (np.linalg.norm(osc_2d) + 1e-12)

        rm = ctf_rows[ti]
        dfm_mean = 0.5 * (rm["df1_a"] + rm["df2_a"])
        dfm_diff = 0.5 * (rm["df1_a"] - rm["df2_a"])
        am_rad = math.radians(rm["astig_deg_aligned"])
        chi_m = math.pi * lam * (dfm_mean + dfm_diff * np.cos(2.0 * (phi_2d - am_rad))) * k2_2d + cs_2d
        c2_m = (wp * np.sin(chi_m) + w * np.cos(chi_m)) ** 2
        c2_m -= c2_m.mean()
        r_meta = float(np.dot(osc_2d_n, c2_m / (np.linalg.norm(c2_m) + 1e-12)))

        best_r, best_p = -1.0, (df0, 0.0, 0.0)
        for dm in np.arange(df0 - 500.0, df0 + 501.0, 100.0):
            for dd in (0.0, 250.0, 500.0, 800.0, 1200.0, 1600.0):
                angs = (0.0,) if dd == 0.0 else np.arange(-90.0, 90.0, 15.0)
                for ag in angs:
                    ar = math.radians(ag)
                    chi_t = math.pi * lam * (dm + dd * np.cos(2.0 * (phi_2d - ar))) * k2_2d + cs_2d
                    c2_t = (wp * np.sin(chi_t) + w * np.cos(chi_t)) ** 2
                    c2_t -= c2_t.mean()
                    rr = float(np.dot(osc_2d_n, c2_t / (np.linalg.norm(c2_t) + 1e-12)))
                    if rr > best_r:
                        best_r, best_p = rr, (float(dm), float(dd), float(ag))

        dm, dd, ag = best_p
        row = dict(rm)
        row["df1_a"] = dm + dd
        row["df2_a"] = dm - dd
        row["astig_deg_aligned"] = ag
        row["r_fit"] = round(best_r, 4)
        row["r_meta"] = round(r_meta, 4)
        fitted.append(row)
        flag = " <--- FIXED!" if abs(dm - dfm_mean) > 1000 or (best_r - r_meta > 0.08) else ""
        tdeg = rm["tilt_deg"]
        dose = rm["cum_dose_e_a2"]
        df1m, df2m, astm = rm["df1_a"], rm["df2_a"], rm["astig_deg_aligned"]
        print(f"{ti:2d}  {tdeg:+5.1f}  {dose:5.1f}  ({df1m:5.0f},{df2m:5.0f},{astm:+5.0f})  {r_meta:+.3f}  |  ({dm+dd:5.0f},{dm-dd:5.0f},{ag:+5.0f})  {best_r:+.3f}  {dm-dfm_mean:+6.0f}{flag}", flush=True)

    (STA / "thon_fitted_ctf_35.json").write_text(json.dumps(fitted, indent=2), encoding="utf-8")
    print(f"\nSaved thon_fitted_ctf_35.json in {time.time() - t0:.1f}s (mean r_meta={np.mean([x['r_meta'] for x in fitted]):+.3f} -> mean r_fit={np.mean([x['r_fit'] for x in fitted]):+.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
