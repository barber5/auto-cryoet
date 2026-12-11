#!/usr/bin/env python3
"""
Step 2 of Sub-5 Å PP7 VLP Pipeline:
Exact 2D Astigmatic Thon-Ring Verification & High-Res Refinement directly on raw L0 (4096x4096 @ 1.500 Å/px)
detector images down to 3.5 Å!
  - Empirically verifies the exact astigmatic azimuth sign convention (+astig vs -astig vs 90-astig vs 90+astig)
    against the deposited CTFFIND values across all 31 tilts in the 12-4.0 Å high-resolution band!
  - Refines per-tilt (df1, df2, astig_deg) directly from the 2D periodograms and saves verified_ctf_31.json!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

OUT = Path(__file__).resolve().parent
RAW_L0 = OUT / "raw_tilts_l0_31x4096x4096.npy"
TS_META = OUT / "tiltseries_metadata.json"


def compute_2d_psd(img: np.ndarray, tile: int = 512, stride: int = 384) -> np.ndarray:
    H, W = img.shape
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    acc = np.zeros((tile, tile // 2 + 1), dtype=np.float64)
    cnt = 0
    for y in range(256, H - 256 - tile + 1, stride):
        for x in range(256, W - 256 - tile + 1, stride):
            p = img[y : y + tile, x : x + tile]
            p0 = (p - p.mean()) * win
            f = np.fft.rfft2(p0)
            acc += f.real ** 2 + f.imag ** 2
            cnt += 1
    return np.log1p(acc / max(cnt, 1))


def main() -> int:
    t0 = time.time()
    tilts = np.load(RAW_L0, mmap_mode="r")
    ts = json.loads(TS_META.read_text(encoding="utf-8"))
    psps = sorted(ts["per_section_parameter"], key=lambda s: int(s["z_index"]))

    px = float(ts["pixel_spacing"])  # 1.500 Å/px
    V = float(ts["acceleration_voltage"])
    cs = float(ts["spherical_aberration_constant"]) * 1e7
    lam = 12.2639 / math.sqrt(V + 0.97845e-6 * V * V)
    total_flux = float(ts["total_flux"])
    n_frames = float(len(psps))
    w = 0.07
    wp = math.sqrt(1.0 - w * w)

    tile = 512
    fy = np.fft.fftfreq(tile, d=px)[:, None]
    fx = np.fft.rfftfreq(tile, d=px)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    k2 = k * k
    phi = np.arctan2(fy, fx)

    # Fit band: 16 Å down to 3.8 Å! (Plus diagnostic check in 5.5 - 3.6 Å!)
    kbins = np.linspace(1.0 / 18.0, 1.0 / 3.4, 180)
    k_mid = 0.5 * (kbins[:-1] + kbins[1:])
    bmasks = [(k >= kbins[i]) & (k < kbins[i + 1]) for i in range(len(k_mid))]
    m_fit = (k >= 1.0 / 15.0) & (k <= 1.0 / 3.8)
    m_sub5 = (k >= 1.0 / 5.5) & (k <= 1.0 / 3.6)

    k2_fit = k2[m_fit]; phi_fit = phi[m_fit]; cs_fit = -0.5 * math.pi * cs * (lam ** 3) * (k2_fit ** 2)
    k2_s5 = k2[m_sub5]; phi_s5 = phi[m_sub5]; cs_s5 = -0.5 * math.pi * cs * (lam ** 3) * (k2_s5 ** 2)

    # First check exact CTFFIND astigmatism angle convention on high-astigmatism central tilts!
    print("=== [Gate CTF] Testing CTFFIND astigmatism azimuth convention on raw L0 2D PSDs (15–3.8 Å) ===", flush=True)
    psds = []
    oscs_fit = []
    oscs_s5 = []
    for ti in range(len(psps)):
        psd = compute_2d_psd(np.array(tilts[ti], dtype=np.float32), tile=tile, stride=384)
        rad = np.array([psd[m].mean() for m in bmasks])
        poly_c = np.polyfit(k_mid, rad, 5)
        bg_fit = np.polyval(poly_c, k[m_fit])
        o_fit = psd[m_fit] - bg_fit; o_fit -= o_fit.mean(); o_fit /= (np.linalg.norm(o_fit) + 1e-12)
        bg_s5 = np.polyval(poly_c, k[m_sub5])
        o_s5 = psd[m_sub5] - bg_s5; o_s5 -= o_s5.mean(); o_s5 /= (np.linalg.norm(o_s5) + 1e-12)
        psds.append(psd)
        oscs_fit.append(o_fit)
        oscs_s5.append(o_s5)

    def eval_2d(osc_n, k2_v, phi_v, cs_v, df1, df2, ang_deg):
        dm = 0.5 * (df1 + df2); dd = 0.5 * (df1 - df2); ar = math.radians(ang_deg)
        chi = math.pi * lam * (dm + dd * np.cos(2.0 * (phi_v - ar))) * k2_v + cs_v
        c2 = (wp * np.sin(chi) + w * np.cos(chi)) ** 2
        c2 -= c2.mean()
        return float(np.dot(osc_n, c2 / (np.linalg.norm(c2) + 1e-12)))

    conv_modes = {
        "+astig": lambda a: a,
        "-astig": lambda a: -a,
        "90-astig": lambda a: 90.0 - a,
        "90+astig": lambda a: 90.0 + a,
    }
    best_conv = (-1.0, "+astig")
    for cname, fn in conv_modes.items():
        rs_all, rs_s5 = [], []
        for ti, s in enumerate(psps):
            df1, df2, ang = float(s["major_defocus"]), float(s["minor_defocus"]), float(s["astigmatic_angle"])
            rs_all.append(eval_2d(oscs_fit[ti], k2_fit, phi_fit, cs_fit, df1, df2, fn(ang)))
            rs_s5.append(eval_2d(oscs_s5[ti], k2_s5, phi_s5, cs_s5, df1, df2, fn(ang)))
        mr, ms5 = float(np.mean(rs_all)), float(np.mean(rs_s5))
        print(f"  convention={cname:10s} -> mean r(15-3.8Å)={mr:+.4f} | mean r(5.5-3.6Å)={ms5:+.4f}", flush=True)
        if mr > best_conv[0]:
            best_conv = (mr, cname)
    win_conv = best_conv[1]
    win_fn = conv_modes[win_conv]
    print(f"  >>> Astigmatism Convention Winner: {win_conv} <<<\n", flush=True)

    # Fine per-tilt 2D refinement around CTFFIND values (+/- 600 Å in 40 Å steps, +/- 400 Å astig diff, +/- 12 deg)!
    print("ti  ang   ord  dose   CTFFIND(df1,df2,ast)     r_meta  r_s5  |  Refined(df1,df2,ast)    r_fit   r_s5", flush=True)
    rows = []
    for ti, s in enumerate(psps):
        df1_m = float(s["major_defocus"])
        df2_m = float(s["minor_defocus"])
        ast_m = win_fn(float(s["astigmatic_angle"]))
        r_m = eval_2d(oscs_fit[ti], k2_fit, phi_fit, cs_fit, df1_m, df2_m, ast_m)
        rs5_m = eval_2d(oscs_s5[ti], k2_s5, phi_s5, cs_s5, df1_m, df2_m, ast_m)

        dm0 = 0.5 * (df1_m + df2_m); dd0 = 0.5 * (df1_m - df2_m)
        best = (r_m, dm0, dd0, ast_m)
        # Coarse 1D mean defocus sweep (+/- 1000 Å, step 80 Å)
        for dm in np.arange(dm0 - 1000.0, dm0 + 1001.0, 80.0):
            rr = eval_2d(oscs_fit[ti], k2_fit, phi_fit, cs_fit, dm + dd0, dm - dd0, ast_m)
            if rr > best[0]:
                best = (rr, float(dm), dd0, ast_m)
        # Fine 3D local polish around best!
        _, dm_b, dd_b, ast_b = best
        for dm in np.arange(dm_b - 120.0, dm_b + 121.0, 30.0):
            for dd in np.arange(max(0.0, dd_b - 300.0), dd_b + 301.0, 75.0):
                for da in (-12.0, -6.0, 0.0, 6.0, 12.0):
                    rr = eval_2d(oscs_fit[ti], k2_fit, phi_fit, cs_fit, dm + dd, dm - dd, ast_b + da)
                    if rr > best[0]:
                        best = (rr, float(dm), float(dd), float(ast_b + da))
        r_f, dm_f, dd_f, ast_f = best
        df1_f, df2_f = dm_f + dd_f, dm_f - dd_f
        rs5_f = eval_2d(oscs_s5[ti], k2_s5, phi_s5, cs_s5, df1_f, df2_f, ast_f)

        acq_order = int(s["frame_acquisition_order"])
        cum_dose = total_flux * (acq_order + 0.5) / n_frames
        row = {
            "z_index": ti,
            "tilt_deg": float(s["raw_angle"]),
            "acq_order": acq_order,
            "cum_dose_e_a2": round(cum_dose, 3),
            "df1_a": round(df1_f, 2),
            "df2_a": round(df2_f, 2),
            "astig_deg_raw": round(ast_f, 2),
            "df1_meta_a": round(df1_m, 2),
            "df2_meta_a": round(df2_m, 2),
            "astig_deg_meta_conv": round(ast_m, 2),
            "astig_convention": win_conv,
            "lambda_a": lam,
            "cs_a": cs,
            "r_fit_15_3p8": round(r_f, 4),
            "r_fit_5p5_3p6": round(rs5_f, 4),
        }
        rows.append(row)
        print(
            f"{ti:2d} {s['raw_angle']:+5.1f}  {acq_order:2d}  {cum_dose:5.1f}  "
            f"({df1_m:5.0f},{df2_m:5.0f},{ast_m:+5.0f}) {r_m:+.3f} {rs5_m:+.3f}  |  "
            f"({df1_f:5.0f},{df2_f:5.0f},{ast_f:+5.0f}) {r_f:+.3f} {rs5_f:+.3f}",
            flush=True,
        )

    (OUT / "verified_ctf_31.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(
        f"\nSaved verified_ctf_31.json in {time.time() - t0:.1f}s | "
        f"mean r(15-3.8Å)={np.mean([r['r_fit_15_3p8'] for r in rows]):+.4f} | "
        f"mean r(5.5-3.6Å)={np.mean([r['r_fit_5p5_3p6'] for r in rows]):+.4f} | "
        f"early-10 tilts r(5.5-3.6Å)={np.mean([r['r_fit_5p5_3p6'] for r in rows if r['acq_order'] < 10]):+.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
