#!/usr/bin/env python3
"""
Independent validation & mask-audit script for Tier 4 (CZI 10455 PP7 VLP @ 1.500 Å/px).

Computes and compares all three half-map FSC masks directly on unsharpened Half-A & Half-B:
  1. Whole-box truly unmasked (no real-space mask): first 0.143 crossing, final >0.143 lobe, FSC 0.5
  2. Soft hollow capsid-shell mask (r in ~80–165 Å, cosine-tapered)
  3. Chen et al. (2013) high-resolution phase-randomization-corrected protein envelope
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mrcfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PP7_DIR = ROOT / "experiments" / "sta_sub5_pp7"
STA_DIR = ROOT / "experiments" / "sta_l1"
TILT_DIR = ROOT / "experiments" / "tilt_ab"
sys.path.insert(0, str(PP7_DIR))
sys.path.insert(0, str(STA_DIR))
sys.path.insert(0, str(TILT_DIR))

from run_sub5_pp7_l0 import (
    PX_L0,
    build_capsid_shell_mask,
    compute_chen_capsid_fsc,
    compute_fsc_pair,
)


def compute_unmasked_fsc(ha: np.ndarray, hb: np.ndarray, pixel_a: float = PX_L0) -> dict:
    """Whole-box FSC with zero real-space masking (reports first crossing, final >0.143 lobe, and FSC 0.5)."""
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
    freqs = np.array(freqs)
    vals = np.array(vals)

    def crossing(thr: float, first: bool = True) -> float:
        out = 999.0
        for i in range(len(vals) - 1):
            if vals[i] >= thr and vals[i + 1] < thr:
                frac = (vals[i] - thr) / max(vals[i] - vals[i + 1], 1e-12)
                inv = freqs[i] + frac * (freqs[i + 1] - freqs[i])
                out = float(1.0 / inv)
                if first:
                    return out
        return out

    return {
        "first_0143_a": round(crossing(0.143, first=True), 2),
        "last_0143_a": round(crossing(0.143, first=False), 2),
        "first_0500_a": round(crossing(0.500, first=True), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit whole-box unmasked, shell-masked, and Chen-corrected PP7 half-map FSCs.")
    ap.add_argument("--data-dir", type=Path, default=PP7_DIR, help="Directory holding pp7_l0_ann101_I1_halfA/B.mrc.")
    args = ap.parse_args()

    halfA_p = args.data_dir / "pp7_l0_ann101_I1_halfA.mrc"
    halfB_p = args.data_dir / "pp7_l0_ann101_I1_halfB.mrc"
    if not (halfA_p.exists() and halfB_p.exists()):
        print(f"Half-maps not found in {args.data_dir}. Run experiments/sta_sub5_pp7/run_sub5_pp7_l0.py first.")
        return 1

    with mrcfile.open(halfA_p, permissive=True) as f:
        hA = f.data.copy().astype(np.float32)
    with mrcfile.open(halfB_p, permissive=True) as f:
        hB = f.data.copy().astype(np.float32)

    B = hA.shape[0]
    unmasked = compute_unmasked_fsc(hA, hB, PX_L0)
    shell_m = build_capsid_shell_mask(B, r_in=0.23, r_out=0.42, edge=0.03)
    _, _, sh_143, sh_500 = compute_fsc_pair(hA, hB, shell_m, pixel_a=PX_L0)
    _, _, ch_143, ch_500 = compute_chen_capsid_fsc(hA, hB, shell_m, pixel_a=PX_L0)

    summary = {
        "whole_box_unmasked_fsc": unmasked,
        "capsid_shell_masked_fsc": {"0143_a": round(float(sh_143), 3), "0500_a": round(float(sh_500), 3)},
        "chen_corrected_envelope_fsc": {"0143_a": round(float(ch_143), 3), "0500_a": round(float(ch_500), 3)},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
