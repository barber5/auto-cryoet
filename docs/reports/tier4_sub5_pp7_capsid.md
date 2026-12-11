# Sub-5 Å In-Situ Cryo-ET — Pure-PyTorch "Mini-M" Reconstruction of the PP7 Viral Capsid (`4.43 Å`)

Autonomous, pure-PyTorch sub-tilt averaging and refinement (**zero RELION, zero Warp, zero M**) on a single cellular cryo-ET tilt series from CZI Dataset **`10455`** (`25aug25a_Position_101`: PP7 virus-like particles in *E. coli*, Titan Krios G4 / Selectris X / Falcon 4i at **`1.500 Å/px`**, Nyquist **`3.00 Å`**).

![Sub-5 Å In-Situ PP7 Capsid & Secondary-Structure Close-Up](../figures/sub5_pp7_capsid_comparison_sheet.png)

---

## Final Verified Metrics (Strict Gold-Standard Half-Sets + Independent Crystal Structure)

All alignment, per-tilt image-warp, defocus, and 60-fold icosahedral symmetrization steps ran strictly inside independent **Half-A (even particles)** and **Half-B (odd particles)** sets — zero data leakage across half-sets, zero atomic prior used during reconstruction.

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Particles / Symmetry / ASUs** | `693` / **`I1 (60×)`** / **`41,580 ASUs`** | `Ann 101` (`octopi + 2D/3D filtered`), 15 lowest-dose tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) |
| **Conservative Capsid-Shell Gold-Standard FSC `0.143`** | **`4.50 Å`** | Smooth unmasked hollow shell `r ∈ [88, 161] Å` (`FSC 0.5 = 7.92 Å`) |
| **Chen-Corrected Solvent-Mask Gold-Standard FSC `0.143`** | **`4.43 Å`** | Exact Chen et al. (2013) high-res phase randomization (`FSC 0.5 = 7.73 Å`) |
| **External Map-to-Model FSC `0.143` vs. `1DWN` (`174,240` atoms)** | **`4.51 Å`** | **0.01 Å agreement** with independent half-map FSC (`FSC 0.5 = 8.65 Å`, `r = +0.513`) |
| **Atomic Chirality Proof (`original` vs. `mirror_Z`)** | **`4.51 Å` vs. `25.89 Å`** | `original r = +0.5127` vs. `mirror_Z r = +0.3060` (decisively proves right-handed chirality) |
| **`β`-Sheet `4.7 Å` Diffraction Peak** | **`+0.274` Chen / `+0.182` Shell** | Clear physical inter-strand spacing bump across `4.74–4.57 Å` before dropping cleanly to `0.00` at `4.27 Å` |
| **Runtime (Apple Silicon CPU, 6 threads)** | **9 min 12 s** | Full `256³ @ 1.500 Å/vox` with Klein-4-factored `I1` Fourier symmetrization (`< 2 GB` patch RAM) |

---

## Astra-Style Falsifiable Physics Progression (`24.59 Å → 4.43 Å`)

| Stage | Resolution (`FSC 0.143`) | Key Physics Discovery / Upgrade |
| :--- | :---: | :--- |
| 1. Raw `bin2` (`3.00 Å/px`) `C1` baseline | `24.59 Å` | Zero-warp raw Falcon 4i extraction (`zc = 238.0`, AreTomo3 16-patch `.aln` local deformation boosted tilted ring SNR `+13–17%`). |
| 2. Real-space `I1` post-division | `10.80 Å` | Confirmed `row2 = R^T e_z` fills the exact `I1` asymmetric unit triangle (`tilt ≤ 31.64°` vs. `31.72°` theoretical), exposing an `85%` C1 missing-cone dilution when symmetrizing *after* Wiener division. |
| 3. **Pre-division 3D Fourier-Space `I1`** + `z_sign = −1` | `7.32 Å` | Symmetrizing `(F_re, F_im, F_w)` across all 60 `I1` operations *before* Wiener division (factored into 4 exact zero-interp Klein-4 flips + 15 right-cosets -> `4×` faster!) eliminated missing-cone dilution and verified AreTomo3 `dfHand = −1`. |
| 4. **+ 2D Astigmatic Thon-Ring Fit (`15–3.6 Å`)** | `6.45 Å` | Direct 2D PSD fitting ([fit_2d_ctf_10455.py](../../experiments/sta_sub5_pp7/fit_2d_ctf_10455.py)) caught a `~450 Å` defocus plane shift on the early low-dose tilts (`0°..±6°`), flipping `5.5–3.6 Å` Thon rings from out-of-phase (`−0.012`) to in-phase (`+0.015`) and slamming `bin2` into its `6.00 Å` Nyquist wall. |
| 5. Full `L0` (`1.500 Å/px`) `256³` baseline | `6.37 Å` | Warm-started on raw unwarped Falcon 4i frames (`fsc(5 Å) = +0.070`, `hi(9–4 Å) = +0.178`). |
| 6. L0 Mini-M Round 1 (Per-tilt 2D warp + 3D shift) | `5.19 Å` | Collapsed residual motion down to `0.18 Å` (`hi: +0.178 → +0.278`). |
| 7. L0 Mini-M Round 2 (Per-tilt + per-particle defocus) | `5.08 Å` | Independent per-tilt & per-particle defocus (`p_df RMS = 101 Å`) drove `fsc(4.5 Å) = +0.163` (`hi → +0.305`). |
| 8. L0 Mini-M Rounds 3–4 (`±0.60° → ±0.25°` SO(3) + outlier weights) | **`4.50 Å` Shell / `4.43 Å` Chen** | Every single round accepted monotonically; external `1DWN` crystal docking matched at **`4.51 Å`** with clearly resolved **`α`-helical rods** and **`β`-sheet clefts** (Row 2 close-up). |

---

## Saved Outputs & Scripts

- **Pipeline Scripts:**
  - [fetch_l0_10455.py](../../experiments/sta_sub5_pp7/fetch_l0_10455.py) — parallel L0 OME-Zarr raw Falcon 4i streamer (`31 × 4096 × 4096 @ 1.500 Å/px`)
  - [fit_2d_ctf_10455.py](../../experiments/sta_sub5_pp7/fit_2d_ctf_10455.py) — raw-detector 2D astigmatic Thon-ring verifier & fitter down to `3.6 Å` ([verified_ctf_31.json](../../experiments/sta_sub5_pp7/verified_ctf_31.json))
  - [icosahedral_sym.py](../../experiments/sta_sub5_pp7/icosahedral_sym.py) — exact 60-element `I1/I2/I3/I4` group generators & symmetry detector
  - [verify_geom_and_sym_bin2.py](../../experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py) — AreTomo3 raw-detector geometry & `bin2` Mini-M verifier
  - [run_sub5_pp7_l0.py](../../experiments/sta_sub5_pp7/run_sub5_pp7_l0.py) — Full `L0 (1.500 Å/px)` Klein-4 `I1` Fourier-space Mini-M engine
  - [validate_and_render_sub5_pp7.py](../../experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py) — External `1DWN` chirality/FSC validator & trilinear ChimeraX AO renderer
- **Solved Maps & Validation Data (`256³ @ 1.500 Å/vox`):**
  - `pp7_l0_ann101_I1_sharpened.mrc` *(regenerated locally via scripts)* (+ `halfA`, `halfB`, [pp7_l0_ann101_I1_metrics.json](../../experiments/sta_sub5_pp7/pp7_l0_ann101_I1_metrics.json))
  - `docked_1DWN_at_1p50A.mrc` *(regenerated locally via scripts)*, [pp7_atomic_validation.json](../../experiments/sta_sub5_pp7/pp7_atomic_validation.json)
