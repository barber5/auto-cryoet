# CryoSplat v0.7 — Tier 1 + Tier 2 Visual & Quantitative Verification

## 1. 3D Sculpted AO Comparison (v0.6 Soft Cloud vs. v0.7 + Phase 2)

Rendered from identical 3D viewpoints comparing v0.6 translucent soft-cloud rendering (`80 B` splats, left) against v0.7 **Sculpted Volumetric AO** (`96 B` AO/coherence/curvature splats + morphological low-coherence fleck pruning, right) with Phase 2 `p2a_shift` powering `rawtilt_10301`.

![CryoSplat v0.6 vs v0.7 + Phase 2 3D Comparison](../figures/cryosplat_v06_vs_v07_sheet.png)

### Tier 1 Pre-Pruning Fit vs. Direct Post-Pruning Exported Payload Rescore

`vol2splat.py` records its in-sample optimization PSNR/Pearson `r` immediately *before* morphological fleck pruning and AO sampling. Direct post-pruning rescoring of the exported v0.7 (`96 B`) vs. v0.6 (`80 B`) splat binaries against the normalized volumes confirms volumetric approximation gains separately from perceived AO shading clarity:

| Scene | Final Splats (`v0.7` / `v0.6`) | Pre-Pruning Fit (`v0.7`) | **Post-Pruning Exported `v0.7` (Raw / Affine PSNR, `r`)** | **Exported `v0.6` Baseline (Raw / Affine PSNR, `r`)** | **Post-Pruning Gain** | Low-Coherence Flecks Pruned* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cell_10301`** | `64,150` / `64,901` | `30.17 dB`, `r = 0.9856` | **`25.02` / `29.21 dB`**, `r = 0.9819` | `21.52` / `25.58 dB`, `r = 0.9577` | **`+3.50 dB` raw (`+3.63 dB` aff)** | `8,916` |
| **`lysate_10440`** | `55,610` / `63,871` | `39.29 dB`, `r = 0.9918` | **`36.07` / `36.52 dB`**, `r = 0.9835` | `27.38` / `31.81 dB`, `r = 0.9504` | **`+8.69 dB` raw (`+4.71 dB` aff)** | `3,693` |
| **`rawtilt_10301`** | `64,616` / `49,078` | `31.06 dB`, `r = 0.9894` | **`25.97` / `30.58 dB`**, `r = 0.9876` | `16.83` / `17.16 dB`, `r = 0.6773` (prior target) | Seamless resurface | Zero MemBrain / WBP pasting |

*\*Pruned flecks are morphological low-coherence/low-amplitude outliers; biological vs. ice identity requires independent labeling.*

---

## 2. Tier 2 — Ab-Initio Raw 2D-Tilt Reconstruction (Mito XY & Lamella XZ)

Comparison on CZI Dataset `10301` (`512×512 @ 15.68 Å/px`, `31` training tilts, `4` training-excluded validation tilts `[2, 11, 23, 32]`; note indices `2` and `32` also entered the initial coarse geometry sign check in `fetch_and_align_tilts.py` against the official 35-tilt tomogram; zero MemBrain/GT supervision in training):

![Phase 2 2D Mito XY & Lamella XZ Contact Sheet](../figures/ab_results_sheet_512_phase2.png)

## 3. Tier 2 Validation Matrix

| Method (`31` Training Tilts unless noted) | `FRC mid` | `FRC hi` | `FRC ult` | `Mem AUC` | `Mem CNR` | `ATP Box+` | `Ribo Box Contrast (8/8)`* | `Ribo Z/X` | `gate_score` & Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Reference: Official WBP 35t + G(1.2)* | *0.8714* | *0.7493* | *0.5300* | ***0.8946*** | *+1.814* | *46.5%* | *+0.407 (8/8)* | *0.67* | Upper WBP reference (highest Mem AUC) |
| 31-Tilt WBP + Gauss(1.25) | 0.5212 | 0.1493 | 0.0711 | 0.8749 | +1.574 | 44.5% | +0.346 (6/8) | 0.79 | Baseline (`4.578`) |
| v0.6 Hybrid 200k → 2D-Tilt (+CTF) | 0.5589 | 0.2007 | 0.0652 | 0.8499 | +1.467 | 51.0% | +0.617 (7/8) | 0.78 | Prior 3DGS best (`4.804`) |
| **H1c:** Fused Even/Odd Wiener + CryoCARE (tilt-to-tilt) | 0.5491 | **0.2536** | **0.1151** | **0.8795** | +1.757 | **48.2%** | +0.501 (8/8) | 0.86 | **Highest overall score (`5.058`)**; voxel init |
| **H2:** 5-Slab Z-Beam 3D-CTF (`±` sign) | 0.549 | 0.195 | 0.063 | — | — | — | — | — | **Omitted** (`±0.0002` opposing) |
| **P2A:** H1c Init + k-NN Bilayer + Charbonnier | **0.5705** | 0.1927 | 0.0500 | 0.8732 | **+1.878** | 43.1% | +0.634 (8/8) | 0.91 | Splat variant (`4.936`) |
| **P2A+H3 (`p2a_shift`):** + Per-Tilt Shift/Gain | **0.5696** | 0.1933 | 0.0515 | 0.8744 | **+1.868** | 44.2% | **+0.652 (8/8)** | **0.91** | **Top 3DGS splat variant (`4.955`)** |
| **P2B (`p2b_joint`):** + 3D Even/Odd Amp Anchor | 0.5699 | 0.1935 | 0.0515 | 0.8743 | +1.880 | 43.7% | +0.645 (8/8) | 0.90 | Splat variant (`4.948`) |
| **P2C (`p2c_sharp`):** Sheet-Only Lap + 0.41 Passband | 0.5651 | 0.1855 | 0.0654 | 0.8737 | +1.849 | 42.8% | +0.645 (8/8) | **0.95** | Splat variant (`4.948`) |

*\*`Ribo Box Contrast (8/8)` evaluates whether each of the `8` annotated ribosome centers in the crop is brighter than its surrounding box; it is a local contrast check at known coordinates, not a blind particle detector, and reports no false-positive rate.*
