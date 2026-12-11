# Tier 4 — Sub-5 Å Local Sub-Tilt Refinement of the *In-Situ* PP7 Viral Capsid (`CZI 10455` @ `1.500 Å/px`)

Direct pure-PyTorch sub-tilt reconstruction and local refinement (zero local RELION, Warp, or M execution; consuming portal-deposited `AreTomo3` 16-patch `.aln` alignment and `octopi 1.2.0` + `RELION 5.0`-classified and refined starting poses in `Ann 101`) on a single *E. coli* tilt series from CZI Dataset `10455` (`25aug25a_Position_101`, Titan Krios G4 / Selectris X / Falcon 4i at **`1.500 Å/px`**, Nyquist **`3.00 Å`**, `693 × I1 = 41,580` ASUs across `15` central tilts / `10,264` valid projected patches).

![Sub-5 Å In-Situ PP7 Capsid & Close-Up](../figures/sub5_pp7_capsid_comparison_sheet.png)

---

## Independently Replayed Controls & Explicit Three-Mask Audit

| Control / Mask Tier (`15` Central Tilts, Same CTF & `I1` Symmetry) | First `FSC 0.143` | Final `>0.143` Lobe | `FSC 0.5` | `FSC` at `4.68 Å` |
| :--- | :---: | :---: | :---: | :---: |
| **Deposited `Ann 101` poses** (zero shifts, defocus offsets, or weights; capsid shell) | `6.90 Å` | — | — | `+0.023` |
| **Orientation-shuffle negative control** (final orientations shuffled within each half; shell) | `20.50 Å` | — | — | `−0.026` |
| **Published Final — Whole Box (truly unmasked, zero real-space mask)** | **`6.34 Å`** | **`4.56 Å`** | **`8.35 Å`** | `+0.120` |
| **Published Final — Soft Hollow Capsid Shell (`r ∈ [88, 161] Å`)** | **`4.501 Å`** | — | **`7.921 Å`** | **`+0.172`** |
| **Published Final — Chen-Corrected Protein Envelope** | **`4.435 Å`** | — | **`7.729 Å`** | **`+0.274`** |

### External `1DWN` Crystal Validation Without Density Fitting (Unsharpened Maps, Radial Shell)

Registering `1DWN-assembly1.cif` (`180` chains, `3.7 Å` X-ray structure) to the reconstruction frame using *only* published icosahedral symmetry operators (zero density fitting) against unsharpened half-maps and mean map:

| Unsharpened PP7 Density vs. Symmetry-Registered `1DWN` | Map–Model `FSC 0.143` | Conventional Map–Model `FSC 0.5` | `FSC` at `4.68 Å` |
| :--- | :---: | :---: | :---: |
| Half-A, original hand | `4.49 Å` | `8.62 Å` | `+0.179` |
| Half-B, original hand | `4.60 Å` | `8.68 Å` | `+0.168` |
| **Mean map, original hand** | **`4.48 Å`** | **`8.60 Å`** | **`+0.224`** |
| Mean map, inverted hand (`mirror_Z`) | `25.89 Å` | `27.03 Å` | `+0.099` |

---

## Scope, Provenance, and Methodological Notes

- **Upstream Provenance & Half-Set Coupling:** `Ann 101` imports `octopi`/`RELION 5.0`-refined starting orientations (`0.25°` median angular change during local refinement, `max = 0.85°`). Parity half-sets were assigned after import, mutual half-set FSC gated refinement rounds, and `99.2%` of valid projections have an opposite-half particle center within one `256`-pixel box width. The orientation-shuffle control (`20.50 Å`) and symmetry-only `1DWN` crystal comparison (`4.48 Å` vs. `25.89 Å`) provide orthogonal verification of genuine particle-specific structure, while strict end-to-end independence requires preserving upstream `_rlnRandomSubset` half-set labels on a previously unused tilt series.
- **Klein-4 Subgroup Algebra (`V_4 < I_1`):** $V_4$ is a non-normal subgroup of the simple group $I_1 \cong A_5$ (normalizer order `12`). Its `15` disjoint right cosets $I_1 = \bigsqcup_{j=1}^{15} V_4 g_j$ match a direct 60-operation Fourier sum to `2.5 × 10⁻⁷` relative error while reducing 3D trilinear resampling count fourfold (`60 → 15`).
- **Runtime & Benchmark Context:** `9 min 12 s` (`549.3 s`, 6 Apple Silicon CPU threads) covers the reported `L0` refinement stage after streaming/preprocessing. Ali et al. (2026) (`PMC13228412`) reported `3.8 Å` from two plunge-frozen tomograms of this PP7 characterization standard.
- **Scripts & Controls:** [fetch_l0_10455.py](../../experiments/sta_sub5_pp7/fetch_l0_10455.py), [fit_2d_ctf_10455.py](../../experiments/sta_sub5_pp7/fit_2d_ctf_10455.py), [icosahedral_sym.py](../../experiments/sta_sub5_pp7/icosahedral_sym.py), [verify_geom_and_sym_bin2.py](../../experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py), [run_sub5_pp7_l0.py](../../experiments/sta_sub5_pp7/run_sub5_pp7_l0.py), [validate_and_render_sub5_pp7.py](../../experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py), [run_validation_controls.py](../../scripts/run_validation_controls.py).
