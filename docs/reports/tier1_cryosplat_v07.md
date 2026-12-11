# CryoSplat v0.7 — Tier 1 + Phase 2 Visual & Quantitative Verification

## 1. 3D Sculpted AO Comparison (v0.6 Soft Cloud vs. v0.7 + Phase 2)

Rendered from identical 3D viewpoints comparing v0.6 soft-cloud rendering + 20-float splats (left) against v0.7 **Sculpted AO** + 24-float AO/coherence/curvature splats with Phase 2 `p2a_shift` powering `rawtilt_10301` (right).

![CryoSplat v0.6 vs v0.7 + Phase 2 3D Comparison](../figures/cryosplat_v06_vs_v07_sheet.png)

## 2. Phase 2 Ab-Initio Raw 2D-Tilt Reconstruction (Mito XY & Lamella XZ)

Strict confounder-free comparison on CZI Dataset 10301 (`512×512 @ 15.68 Å/px`, 31 training tilts, 4 untouched held-out tilts `[2, 11, 23, 32]`, zero MemBrain/GT leakage):

![Phase 2 2D Mito XY & Lamella XZ Contact Sheet](../figures/ab_results_sheet_512_phase2.png)

## 3. Astra-Style Gated Hypothesis Results (Held-Out 4 Tilts + 3D Biology)

| Method (31 Training Tilts unless noted) | FRC mid | FRC hi | FRC ult | Mem AUC | Mem CNR | ATP Hit | Ribo SNR (Hit) | Ribo Z/X | Gate Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Oracle: Official WBP 35t + G(1.2)* | *0.871* | *0.749* | *0.530* | *0.895* | *+1.81* | *46.5%* | *+0.407 (100%)* | *0.67* | Reference |
| 31-Tilt WBP + Gauss(1.25) | 0.521 | 0.149 | 0.071 | 0.875 | +1.57 | 44.5% | +0.346 (75%) | 0.79 | Baseline |
| v0.6 Hybrid 200k → 2D-Tilt (+CTF) | 0.559 | 0.201 | 0.065 | 0.850 | +1.47 | 51.0% | +0.617 (88%) | 0.78 | Prior Best (`gate=4.804`) |
| **H1a:** 31t Even/Odd 3D Wiener (FSC=85.1 Å) | 0.523 | 0.157 | 0.090 | **0.891** | +1.68 | 43.9% | +0.395 (75%) | 0.83 | Kept (init fusion) |
| **H1b:** 31t Even↔Odd CryoCARE 3D N2N | 0.551 | **0.263** | **0.116** | 0.811 | +1.46 | **55.2%** | +0.519 (100%) | 0.93 | Kept (init fusion) |
| **H1c:** Fused Even/Odd Wiener+CryoCARE | 0.549 | 0.254 | 0.115 | 0.880 | +1.76 | 48.2% | +0.501 (100%) | 0.86 | Init Consensus |
| **H2:** 5-Slab Z-Beam 3D-CTF (±sign) | 0.549 | 0.195 | 0.063 | — | — | — | — | — | **Omitted** (`±0.0002` opposing) |
| **P2A:** H1c Init + k-NN Bilayer Manifold + Charbonnier | **0.571** | 0.193 | 0.050 | 0.873 | **+1.88** | 43.1% | +0.634 (100%) | 0.91 | `gate=4.936` |
| **P2A+H3 (`p2a_shift`):** + Per-Tilt Shift/Gain Calib | **0.570** | 0.193 | 0.052 | **0.874** | **+1.87** | 44.2% | **+0.652 (100%)** | **0.91** | **WINNER (`gate=4.955`)** |
| **P2B (`p2b_joint`):** + 3D Even/Odd Amp Anchor | 0.570 | 0.194 | 0.052 | 0.874 | +1.88 | 43.7% | +0.645 (100%) | 0.90 | `gate=4.948` |
| **P2C (`p2c_sharp`):** Sheet-Only Lap + 0.41 Passband | 0.565 | 0.186 | 0.065 | 0.874 | +1.85 | 42.8% | +0.645 (100%) | **0.95** | `gate=4.948` |

## 4. Final Synced v0.7 StreamingAssets (`96 B / splat`)

- **`cell_10301`**: 64,150 splats · `30.17 dB` (`r = 0.9856`) · 8,916 ice flecks pruned · 9/9 Dark Matter picks cross-validated CONSENSUS.
- **`rawtilt_10301`**: 64,616 resurfaced seamless ab-initio splats (`31.06 dB`, `r = 0.9894`, ZERO MemBrain/WBP pasting) from Phase 2 winner **`p2a_shift`**.
- **`lysate_10440`**: 55,610 splats · `39.29 dB` (`r = 0.9918`) · 3,693 shot-noise flecks pruned.
