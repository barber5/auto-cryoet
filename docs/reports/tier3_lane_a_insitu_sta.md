# Tier 3 (Lane A) — Pure-PyTorch "Mini-M" *In-Situ* Sub-Tilt Averaging (`CZI 10301 lam1_pos4` @ `3.92 Å/px`)

Direct pure-PyTorch sub-tilt averaging and local refinement (zero local RELION, Warp, or M execution; consuming portal IMOD `.xf`, CTFFIND4 metadata, and deposited particle picks) on Level-1 (`35 × 2048 × 2048 @ 3.92 Å/px`, Nyquist `7.84 Å`) 2D tilt images from CZI Dataset `10301` (`01122021_BrnoKrios_arctis_lam1_pos4`).

![Lane A In-Situ Sub-Tilt Averaging Comparison Sheet](../figures/lane_a_insitu_sta_comparison_sheet.png)

---

## Verified Half-Map Results (Independently Replayed Checkpoints)

| Complex | Particles (`Sym` / `ASUs`, CTF Selected) | Naive v1 STA | **v3 Spherical FSC `0.143` (1st / Later Lobe)** | **v3 Chen Envelope FSC `0.143` (1st / Later Lobe)** | **Chen FSC `0.5`** | External Atomic Comparison |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **80S Cytosolic Ribosome** | `452` (`C1` / `452`, `ThonFit35`) | `45.5 Å` | `19.13 Å` / **`15.88 Å`** (3rd lobe) | **`15.27 Å`** / — | **`20.30 Å`** | **`4UG0.cif`**: `original r = +0.8255` (`FSC 0.143 = 18.32 Å`, `FSC 0.5 = 28.96 Å`) vs. `mirror_Z r = +0.6677` (`FSC 0.143 = 64.6 Å`) |
| **Mitochondrial F1Fo ATP Synthase V-Dimer** | `804` (`C2-Z` / `1,608`, `CTFFIND4`) | `30.1 Å` | **`26.22 Å`** / **`20.14 Å`** (2nd lobe) | **`24.87 Å`** / **`19.98 Å`** (2nd lobe) | **`26.56 Å`** | Empirical half-set `C2-Z` (`+0.2156` vs. `+0.2117` identity); mammalian bovine monomer `6ZPO` diverges (`r = +0.563`, `FSC 0.143 = 78.46 Å` — reflecting chlorophycean Type-II algal dimer architecture) |

---

## Key Diagnostic Observations

1. **Standalone Synthetic Nyquist Unit Test:** [diagnose_sta_physics.py](../../scripts/diagnose_sta_physics.py) runs standalone using committed metadata and recovers an asymmetric 3D phantom to **`r = 0.99457`** and **`FSC 0.143 = FSC 0.5 = 7.84 Å`** (exact Nyquist).
2. **Class-Specific `−70.6 Å` (`−4.50 vox`) Coordinate Offset in `cytosolic_ribosome`:** Deposited `cytosolic_ribosome` picks exhibited a `−4.50` `scale1`-voxel (`−70.6 Å` / `−18 px` at L1) X-offset relative to the tomogram / `atp_synthase` coordinate frame (origin pending independent coordinate-transform or depositor confirmation) plus `15°–30°` PyTom angular quantization; applying `+4.50 vox` jumped unrefined baseline FSC from `45.6 Å → 29.2 Å`.
3. **High-Tilt Defocus Discrepancies & Per-Complex CTF Selection:** Direct 2D Thon-ring fitting ([fit_thon_rings_l1.py](../../experiments/sta_l1/fit_thon_rings_l1.py)) found mean defocus discrepancies up to `12,015 Å` relative to `ctfphaseflip_ctffind4.txt` on high tilts (`+26°..+59°`). Gated by half-map FSC, the 80S ribosome selected our 2D Thon fit (`ThonFit35`, tracking five coherent Thon lobes down to `12.5 Å`), whereas ATP synthase retained deposited `CTFFIND4`.
4. **Residual Per-Tilt Motion (`12.7 Å` RMS) & Empirical `C2-Z` Symmetry:** While IMOD `.xf` translations vary by tilt, its in-plane rotation matrix is constant, leaving `±4.3 px` (`±17 Å`) residual per-tilt particle displacement corrected by ridge-regularized 2D affine tilt warps + rigid 3D shifts (attributing this residual specifically to beam-induced drift vs. stage/alignment error requires independent physical measurement). Testing rotational symmetry across halves detected `C2-Z` dimer symmetry (`+0.2156` vs. `+0.2117` identity), doubling ASUs (`804 → 1,608`) and raising broadband FSC area by `+0.0443`.
5. **Code Bug Fix:** `validate_and_render_sta.py` originally skipped `mirror_Z` for `make_c2_dimer=True` (returning the original-hand score twice); this has been corrected so both hands are evaluated explicitly.
