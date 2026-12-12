# auto-cryoet

**Direct Pure-PyTorch Sub-Tilt Reconstruction & Volumetric Rendering for *In-Situ* Cryo-ET**  
*From Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`) to Sub-5 Å Local Sub-Tilt Refinement on Public CZI CryoET Benchmarks (Zero Local RELION / Warp / M Execution).*

[![Full Technical Monograph](https://img.shields.io/badge/Monograph-Markdown-blue)](docs/technical_monograph.md)
[![Monograph PDF](https://img.shields.io/badge/Monograph-PDF-b91c1c)](docs/auto-cryoet_technical_monograph.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](requirements.txt)
[![Pure PyTorch](https://img.shields.io/badge/Engine-Pure%20PyTorch-EE4C2C)](experiments/sta_sub5_pp7/run_sub5_pp7_l0.py)

Inspired by Ligo Biosciences and OpenAI's *CryoAnalysisBench* / GPT-6.2 Astra paradigm, **`auto-cryoet`** provides an inspectable, replayable **pure-PyTorch** implementation of volumetric Gaussian splat rendering (Tier 1), 2D-tilt cellular reconstruction (Tier 2), and local multi-particle sub-tilt averaging and refinement (Tiers 3–4) operating directly on public **CZI CryoET Data Portal** tilt images and portal-deposited upstream alignments and starting particle poses (`IMOD`/`AreTomo3` + `PyTom`/`octopi`/`RELION`).

> **Read the revised monograph:** **[`docs/technical_monograph.md`](docs/technical_monograph.md)** · **[Download Typeset PDF](docs/auto-cryoet_technical_monograph.pdf)** — updated following an independent computational reproduction & code audit, with explicit whole-box vs. shell vs. Chen-corrected masks, orientation-shuffle negative controls, symmetry-only external crystal validation, exact subgroup algebra (`V_4 < I_1`), and 29 DOI-verified citations.

---

## Headline Result: `6.90 Å → 4.50 Å` Local Sub-Tilt Refinement on *In-Situ* PP7 Capsids

![Sub-5 Å In-Situ PP7 Capsid & Close-Up](docs/figures/sub5_pp7_capsid_comparison_sheet.png)

On a single cellular tilt series from **CZI CryoET Data Portal Dataset `10455`** (`25aug25a_Position_101`, *E. coli* expressing PP7 VLPs, Titan Krios G4 / Selectris X / Falcon 4i at `1.500 Å/px`, Nyquist `3.00 Å`, `Ann 101`: `693 × I1 = 41,580` ASUs, portal `AreTomo3` 16-patch `.aln` + `octopi`/`RELION 5.0` starting poses), our pure-PyTorch "Mini-M" local refinement engine—combining zero-interpolation raw-detector cropping, raw-detector 2D astigmatic Thon-ring fitting (`15–3.6 Å`), and **Klein-4 (`V_4 < I_1`) right-coset-factored pre-division 3D Fourier-space `I1` symmetrization**—delivers an independently replayed engineering gain across the `15` central low-dose tilts (`10,264` valid patches):

| Control / Mask Comparison (Same `15` Tilts, Verified CTF & `I1` Symmetry) | First `FSC 0.143` | Final `>0.143` Lobe | `FSC 0.5` | `FSC` at `4.68 Å` |
| :--- | :---: | :---: | :---: | :---: |
| Deposited `Ann 101` poses (zero shifts, defocus offsets, or weights; capsid shell) | `6.90 Å` | — | — | `+0.023` |
| **Published final parameters — Whole Box (truly unmasked, no real-space mask)** | **`6.34 Å`** | **`4.56 Å`** | **`8.35 Å`** | `+0.120` |
| **Published final parameters — Soft Hollow Capsid Shell (`r ∈ [88, 161] Å`)** | **`4.501 Å`** | — | **`7.921 Å`** | **`+0.172`** |
| **Published final parameters — Chen-Corrected Protein Envelope** | **`4.435 Å`** | — | **`7.729 Å`** | **`+0.274`** |
| Orientation-shuffle negative control (final orientations shuffled within each half; shell) | `20.50 Å` | — | — | `−0.026` |
| **Symmetry-only `1DWN` X-ray assembly vs. unsharpened mean map (zero density fitting)** | **`4.48 Å`** (`orig`) / `25.89 Å` (`mir`) | — | **`8.60 Å`** (`orig`) / `27.03 Å` (`mir`) | **`+0.224`** (`orig`) |

- **Scope & Provenance Transparency:** No RELION, Warp, or M executables are run locally; upstream portal `AreTomo3` alignments and `octopi`/`RELION 5.0` classifications/orientations (`0.25°` median angular change during local refinement) are consumed as inputs, with parity half-sets assigned after import and `9 min 12 s` covering the L0 refinement stage after preprocessing on 6 Apple Silicon CPU threads. See [Section 2.1](docs/technical_monograph.md#21-data-partitioning-half-set-provenance-and-validation-controls) and [Section 5.4](docs/technical_monograph.md#54-decisive-prospective-confirmation-experiment--roadmap) for the full provenance audit and prospective confirmation protocol.

---

## Unified Four-Tier Experimental Summary

| Tier | Target & Open CZI Dataset | Pixel Size (Nyquist) | Symmetry & ASUs | Headline Verified Metrics | Key Qualification / Scope | Detailed Report |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **Tier 1** | **CryoSplat v0.7** Volumetric 3DGS (`10301`, `10440`, `rawtilt`) | `15.68 Å/vox` | `55k–64k` splats (`96 B` GPU payload) | **Post-pruning exported payload vs. v0.6:** `+3.50 dB` raw / `+3.63 dB` affine on `cell_10301` (`r = 0.9819`), `+8.69 dB` raw / `+4.71 dB` affine on `lysate_10440` (`r = 0.9835`) | Separates pre-pruning fit (`30.17 / 39.29 dB`) from post-pruning rescore and AO shading perception | [Tier 1 Report](docs/reports/tier1_cryosplat_v07.md) |
| **Tier 2** | **Ab-Initio 2D-Tilt Cellular Reconstruction** (`CZI 10301 lam1_pos4`) | `15.68 Å/px` (`31.4 Å`) | Whole slab (`31` train / `4` val tilts) | Voxel init `H1c` scores `5.058`; top 3DGS variant **`p2a_shift`** scores `4.955` (`Mem CNR +1.87` > 35t WBP `+1.81`; `Ribo Z/X 0.91` vs. `0.67` WBP; `8/8` annotated box contrast) | Official 35t WBP leads on `Mem AUC` (`0.895` vs. `0.874`); `8/8` is local contrast at known centers (not blind search); tilts `2` & `32` entered early geometry sign check | [Tier 1 & 2 Sheet](docs/reports/tier1_cryosplat_v07.md) |
| **Tier 3** | **Lane A Eukaryotic Mini-M STA** (`CZI 10301`, *C. reinhardtii* lamella) | `3.92 Å/px` (`7.84 Å`) | 80S: `C1 (452)` · ATP: `C2-Z (1,608)` | **80S Ribosome:** **`15.27 Å`** Chen (`19.13 / 15.88 Å` sph; `4UG0` `r = +0.826`, `18.32 Å` vs. `64.6 Å` mir) · **ATP Synthase Dimer:** **`24.87 Å` 1st / `19.98 Å` 2nd lobe** Chen (`26.22 / 20.14 Å` sph) | Class-specific `−70.6 Å` ribosome X-offset; ribosome used 2D Thon fit, ATP used deposited CTFFIND4; bovine `6ZPO` diverges (`78.46 Å`) from algal Type-II dimer | [Tier 3 Report](docs/reports/tier3_lane_a_insitu_sta.md) |
| **Tier 4** | **Sub-5 Å Local Mini-M Refinement** (`CZI 10455`, *E. coli* PP7 VLP) | `1.500 Å/px` (`3.00 Å`) | `I1` (`693 × 60 = 41,580`) | **`6.90 → 4.501 Å`** Shell (**`4.435 Å`** Chen; **`6.34 / 4.56 Å`** whole-box; **`4.48 Å` (`0.143`) / `8.60 Å` (`0.5`)** vs. `1DWN`; `20.50 Å` shuffled) | Local refinement from portal AreTomo3 + octopi/RELION starting poses (`0.25°` median delta); Ali et al. (2026) achieved `3.8 Å` from 2 plunge-frozen tomograms | [Tier 4 Report](docs/reports/tier4_sub5_pp7_capsid.md) |

### Visual Gallery Across Tiers 1–3

<details>
<summary><strong>Click to view Tier 1 (CryoSplat v0.7), Tier 2 (Ab-Initio 2D-Tilt Reconstruction), and Tier 3 (15.3 Å 80S Ribosome & 24.9 / 20.0 Å ATP Synthase Dimer)</strong></summary>

#### Tier 1: CryoSplat v0.6 Soft Cloud vs. v0.7 Sculpted Volumetric AO
![CryoSplat v0.6 vs v0.7](docs/figures/cryosplat_v06_vs_v07_sheet.png)

#### Tier 2: Ab-Initio Raw 2D-Tilt Reconstruction (`512×512 @ 15.68 Å/px`)
![Phase 2 Ab-Initio Cellular Reconstruction](docs/figures/ab_results_sheet_512_phase2.png)

#### Tier 3: Lane A *In-Situ* 80S Cytosolic Ribosome (`15.3 Å`) & Mitochondrial ATP Synthase V-Dimer (`24.9 Å` 1st / `20.0 Å` 2nd Lobe)
![Lane A In-Situ Sub-Tilt Averaging](docs/figures/lane_a_insitu_sta_comparison_sheet.png)

</details>

---

## Repository Structure

```text
auto-cryoet/
├── docs/
│   ├── technical_monograph.md         # Complete revised monograph (Markdown)
│   ├── auto-cryoet_technical_monograph.pdf # Typeset 18-page publication PDF (STIX Two Math + vector SVG)
│   ├── figures/                       # All 4 high-resolution comparison sheets
│   └── reports/                       # Focused per-tier verification reports
├── pipeline/                          # Tier 1: CryoSplat v0.7 volumetric 3DGS, Dark Matter & MedGemma bridge
├── unity/                             # Tier 1: Unity 6 URP GPU Bitonic-sorted Sculpted AO Splat Explorer
├── data/
│   └── czi_10301/annotations/         # Lightweight orientedpoint .ndjson picks (80S ribosome & ATP synthase)
├── experiments/
│   ├── tilt_ab/                       # Tier 2: Phase 2 Ab-Initio 2D-Tilt Cellular Reconstruction (15.68 Å/px)
│   ├── sta_l1/                        # Tier 3: Lane A Eukaryotic Mini-M STA (CZI 10301 @ 3.92 Å/px)
│   └── sta_sub5_pp7/                  # Tier 4: Sub-5 Å Local Mini-M Refinement (CZI 10455 @ 1.500 Å/px)
└── scripts/
    ├── diagnose_sta_physics.py        # Standalone synthetic 3D phantom Nyquist unit test (runs zero-.npy!)
    ├── run_validation_controls.py     # Three-mask PP7 half-map FSC auditor (whole-box, shell, Chen)
    ├── build_monograph_pdf.py         # Reproducible HTML/MathML/SVG -> Chrome PDF builder
    ├── preflight_10455.py             # CZI 10455 metadata & alignment fetcher
    ├── survey_czi_highres.py          # High-resolution CZI CryoET portal scanner
    └── check_top4_ctf.py              # CTF passband quality checker
```

*Note: Multi-gigabyte raw 2D tilt stacks (`*.npy`), reconstructed 3D volumes (`*.mrc`), and external PDB structures (`*.cif`) are excluded via `.gitignore`. All lightweight alignment files, particle annotations (`.ndjson`), CTF fits, converged refinement checkpoints (`.npz`), and verified FSC metrics (`.json`) are committed directly.*

---

## Quick Start & Reproducibility

[Open the offline annotation and slice viewer](viewer/README.md) with the bundled CZI 10301 point data or an existing v0.7 volume export.

### 1. Environment Setup

```bash
git clone https://github.com/barber5/auto-cryoet.git
cd auto-cryoet
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Standalone Physics Unit Test (Zero Large Downloads Required)

Verify that the Central Slice + 3D-CTF + sub-pixel Fourier phase-shift kernel recovers an asymmetric 3D phantom to exact Nyquist (`r = 0.99457`, `FSC 0.143 = 7.84 Å`) using only committed metadata:

```bash
python3 scripts/diagnose_sta_physics.py
```

### 3. Reproduce Tier 4 — Sub-5 Å *In-Situ* PP7 Viral Capsid (`CZI 10455`)

```bash
# Stream raw unwarped Falcon 4i L0 tilt frames (31 x 4096 x 4096 @ 1.500 Å/px, ~2.08 GB)
python3 experiments/sta_sub5_pp7/fetch_l0_10455.py

# Fit 2D astigmatic Thon rings directly on raw detector frames (15–3.6 Å)
python3 experiments/sta_sub5_pp7/fit_2d_ctf_10455.py

# Verify AreTomo3 16-patch geometry on bin2
python3 experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py

# Run full L0 Mini-M local refinement (~9 min L0 stage on 6 Apple Silicon CPU threads)
python3 experiments/sta_sub5_pp7/run_sub5_pp7_l0.py

# Audit whole-box unmasked, capsid-shell masked, and Chen-corrected envelope FSCs
python3 scripts/run_validation_controls.py --data-dir experiments/sta_sub5_pp7

# Download external crystal structure 1DWN biological assembly & run chirality + Map-to-Model FSC validation
mkdir -p data/pdb
curl -fsSL https://files.rcsb.org/download/1DWN-assembly1.cif.gz | gunzip > data/pdb/1DWN-assembly1.cif
python3 experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py
```

### 4. Reproduce Tier 3 — *In-Situ* Eukaryotic 80S Ribosome (`15.3 Å`) & ATP Synthase Dimer (`24.9 / 20.0 Å`)

```bash
# Fetch CZI 10301 manifest/annotations first if needed, then stream L1 tilts (35 x 2048 x 2048 @ 3.92 Å/px)
python3 pipeline/fetch_v02_assets.py
python3 experiments/sta_l1/fetch_l1_tilts.py
python3 experiments/sta_l1/fit_thon_rings_l1.py

# Run pure-PyTorch Mini-M STA + C2-Z / 3D-CTF v3 polish
python3 experiments/sta_l1/run_subtilt_sta_v2.py
python3 experiments/sta_l1/polish_v3_sta.py

# Validate against RCSB PDB 4UG0 & 6ZPO (both chiralities evaluated)
mkdir -p data/pdb
curl -fsSL https://files.rcsb.org/download/4UG0.cif -o data/pdb/4UG0.cif
curl -fsSL https://files.rcsb.org/download/6ZPO.cif -o data/pdb/6ZPO.cif
python3 experiments/sta_l1/validate_and_render_sta.py
```

### 5. Reproduce Tier 2 (Ab-Initio Cellular 2D-Tilt) & Tier 1 (`CryoSplat v0.7`)

```bash
# Tier 2: Bootstrap CZI 10301 assets, align 512x512 tilts, run Even/Odd H1c init & Phase 2 variant
python3 pipeline/fetch_v02_assets.py
python3 experiments/tilt_ab/fetch_and_align_tilts.py
python3 experiments/tilt_ab/probe_phase2_physics.py
python3 experiments/tilt_ab/run_tilt_512_phase2.py --variant p2a_shift --steps 160
python3 experiments/tilt_ab/export_rawtilt_to_cryosplat.py

# Tier 1: Fit CryoSplat v0.7 96-byte Sculpted AO volumetric Gaussian splats
python3 pipeline/fetch_cryoet.py
python3 pipeline/vol2splat.py --splats 65000
python3 pipeline/find_dark_matter.py
```

---

## Open Datasets & External Standards

- **CZI CryoET Data Portal — Dataset `10301`** (*Chlamydomonas reinhardtii* cryo-plasmaFIB lamellae, `EMPIAR-11756`, Khavnekar et al. 2023): [Dataset 10301](https://cryoetdataportal.czscience.com/datasets/10301)
- **CZI CryoET Data Portal — Dataset `10440`** (CZII CryoET Object Identification Challenge, Ermel et al. 2024): [Dataset 10440](https://cryoetdataportal.czscience.com/datasets/10440)
- **CZI CryoET Data Portal — Dataset `10455`** (*In-situ* PP7 virus-like particles in *E. coli*, `CZCDP-10336`, Ali et al. 2026 [PMC13228412](https://pmc.ncbi.nlm.nih.gov/articles/PMC13228412/)): [Dataset 10455](https://cryoetdataportal.czscience.com/datasets/10455)
- **RCSB PDB Atomic Validators:** `4UG0` (Human 80S Ribosome, Khatter et al. 2015), `6ZPO` (Bovine F1Fo ATP Synthase, Spikes et al. 2020), `1DWN` (PP7 Bacteriophage Capsid, Tars et al. 2000).

---

## Citation

```bibtex
@misc{barber2026autocryoet,
  title  = {auto-cryoet: Direct Pure-PyTorch Sub-Tilt Reconstruction and Volumetric Rendering for In-Situ Cryo-Electron Tomography},
  author = {Barber, Rick},
  year   = {2026},
  url    = {https://github.com/barber5/auto-cryoet}
}
```
