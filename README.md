# auto-cryoet

**First-Principles Autonomous *In-Situ* Cryo-Electron Tomography in Pure PyTorch**  
*From Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`) to Sub-5 Å Cellular Structural Biology — Zero RELION, Zero Warp, Zero M.*

[![Full Technical Monograph](https://img.shields.io/badge/Monograph-Markdown-blue)](docs/technical_monograph.md)
[![Monograph PDF](https://img.shields.io/badge/Monograph-PDF%20(18%20pp)-b91c1c)](docs/auto-cryoet_technical_monograph.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](requirements.txt)
[![Pure PyTorch](https://img.shields.io/badge/Engine-Pure%20PyTorch-EE4C2C)](experiments/sta_sub5_pp7/run_sub5_pp7_l0.py)

Inspired by Ligo Biosciences and OpenAI's *CryoAnalysisBench* / GPT-6.2 Astra paradigm, **`auto-cryoet`** demonstrates that transparent, first-principles PyTorch reconstruction code paired with visual self-critique and strict held-out physics gating transfers from single-particle cryo-EM to the far harder regime of **cellular *in-situ* cryo-electron tomography (cryo-ET)**—catching real deposited-data bugs and reaching **`4.43 Å`** (*in-situ* `4.51 Å` external crystal Map-to-Model FSC) in **`9 min 12 s`** on an Apple Silicon CPU.

> **Read the full monograph:** **[`docs/technical_monograph.md`](docs/technical_monograph.md)** · **[Download Typeset PDF (`18 pp`)](docs/auto-cryoet_technical_monograph.pdf)** — complete with mathematical derivations (3D-CTF, Grant–Grigorieff dose decay, Klein-4 $V_4$ coset-factored Fourier symmetry, Chen et al. noise substitution), architecture diagrams, failure analysis, and 29 DOI-verified citations.

---

## Headline Result: `4.43 Å` *In-Situ* PP7 Viral Capsid Inside Intact *E. coli*

![Sub-5 Å In-Situ PP7 Capsid & Secondary-Structure Close-Up](docs/figures/sub5_pp7_capsid_comparison_sheet.png)

On a single cellular tilt series from **CZI CryoET Data Portal Dataset `10455`** (`25aug25a_Position_101`, Titan Krios G4 / Selectris X / Falcon 4i at `1.500 Å/px`, Nyquist `3.00 Å`, `693 × I1 = 41,580` ASUs), our pure-PyTorch "Mini-M" engine—combining zero-interpolation raw-detector cropping, AreTomo3 16-patch local deformation geometry, raw-detector 2D astigmatic Thon-ring fitting out to `3.6 Å`, and **Klein-4 ($V_4$) coset-factored pre-division 3D Fourier-space `I1` symmetrization**—reaches:

- **`4.50 Å`** conservative unmasked capsid-shell Gold-Standard FSC `0.143` (`FSC 0.5 = 7.92 Å`)
- **`4.43 Å`** Chen et al. (2013) high-resolution phase-randomized solvent-masked FSC `0.143` (`FSC 0.5 = 7.73 Å`)
- **`4.51 Å`** external **Map-to-Model FSC `0.143`** against the 180-chain X-ray crystal structure `1DWN` (`0.01 Å` agreement with independent half-map FSC; `25.89 Å` for inverted `mirror_Z` chirality)
- Unmistakable **`β`-sheet `4.7 Å` diffraction peak** (`+0.274` Chen at `4.68 Å`, `+0.182` Shell at `4.57 Å`), cleanly dropping to `0.003` at `4.27 Å`
- **`9 min 12 s`** total refinement runtime on `6` Apple Silicon CPU threads (`< 2 GB` patch RAM)

---

## Unified Four-Tier Experimental Summary

| Tier | Target & Open CZI Dataset | Pixel Size (Nyquist) | Symmetry & ASUs | Headline Verified Metrics | Key Physical Bottlenecks Solved | Detailed Report |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **Tier 1** | **CryoSplat v0.7** Whole-Cell & Lysate 3DGS (`10301`, `10440`, `rawtilt`) | `15.68 Å/vox` | `55k–64k` splats (`96 B` GPU payload) | **`30.17–39.29 dB`** (`+5.14` to `+5.37 dB` vs. v0.6), `r = 0.986–0.992`, `8,916` / `3,693` noise flecks pruned | Volumetric AO + structure-tensor coherence + curvature; morphological noise-confetti pruning | [Tier 1 Report](docs/reports/tier1_cryosplat_v07.md) |
| **Tier 2** | **Ab-Initio 2D-Tilt Cellular Reconstruction** (`CZI 10301 lam1_pos4`) | `15.68 Å/px` (`31.4 Å`) | Whole slab (`31` train / `4` held-out tilts) | **`Mem CNR = +1.87`** (beats 35t WBP oracle `+1.81`), `Ribo SNR = +0.652 (100%)`, **`Ribo Z/X = 0.91`** (vs. `0.67` oracle) | Even/Odd CryoCARE + 3D Wiener consensus; k-NN bilayer manifold prior; disciplined omission of `H2` Z-CTF | [Tier 1 & 2 Sheet](docs/reports/tier1_cryosplat_v07.md) |
| **Tier 3** | **Lane A Eukaryotic Mini-M STA** (`CZI 10301`, *C. reinhardtii* lamella) | `3.92 Å/px` (`7.84 Å`) | 80S: `C1 (452)` · ATP: `C2-Z (1,608)` | **80S Ribosome:** **`15.3 Å`** Chen / `15.9 Å` 3rd lobe (**5 Thon lobes to `12.5 Å`**; `4UG0` `r = +0.826`, `18.3 Å` vs. `64.6 Å` mirror) · **ATP Synthase V-Dimer:** **`20.0 Å`** Chen | Caught deposited **`−70.6 Å` (`−4.50 vox`) X-origin bug**, `12,015 Å` high-tilt CTFFIND4 failures, and `±17 Å` constant-matrix `.xf` drift | [Tier 3 Report](docs/reports/tier3_lane_a_insitu_sta.md) |
| **Tier 4** | **Sub-5 Å *In-Situ* Viral Capsid** (`CZI 10455`, *E. coli* PP7 VLP) | `1.500 Å/px` (`3.00 Å`) | `I1` (`693 × 60 = 41,580`) | **`4.43 Å`** Chen / **`4.50 Å`** Shell / **`4.51 Å`** vs. `1DWN` (`25.89 Å` mirror), **`β`-sheet `4.7 Å` peak** | Zero-warp raw Falcon 4i + AreTomo3 16-patch `.aln` + **Klein-4 Fourier `I1`** + `+450 Å` early-tilt Thon fix | [Tier 4 Report](docs/reports/tier4_sub5_pp7_capsid.md) |

### Visual Gallery Across Tiers 1–3

<details>
<summary><strong>Click to view Tier 1 (CryoSplat v0.7), Tier 2 (Ab-Initio 2D-Tilt Reconstruction), and Tier 3 (15.3 Å 80S Ribosome & 20.0 Å ATP Synthase Dimer)</strong></summary>

#### Tier 1: CryoSplat v0.6 Soft Cloud vs. v0.7 Sculpted Volumetric AO
![CryoSplat v0.6 vs v0.7](docs/figures/cryosplat_v06_vs_v07_sheet.png)

#### Tier 2: Ab-Initio Raw 2D-Tilt Reconstruction (`512×512 @ 15.68 Å/px`)
![Phase 2 Ab-Initio Cellular Reconstruction](docs/figures/ab_results_sheet_512_phase2.png)

#### Tier 3: Lane A *In-Situ* 80S Cytosolic Ribosome (`15.3 Å`) & Mitochondrial ATP Synthase V-Dimer (`20.0 Å`)
![Lane A In-Situ Sub-Tilt Averaging](docs/figures/lane_a_insitu_sta_comparison_sheet.png)

</details>

---

## Repository Structure

```text
auto-cryoet/
├── docs/
│   ├── technical_monograph.md         # Complete publication-grade technical monograph (29 verified refs)
│   ├── figures/                       # All 4 high-resolution comparison sheets
│   └── reports/                       # Focused per-tier verification reports
├── pipeline/                          # Tier 1: CryoSplat v0.7 volumetric 3DGS, Dark Matter & MedGemma bridge
│   ├── vol2splat.py                   # 24-float (96 B) Sculpted AO + coherence + curvature splat fitter
│   ├── find_dark_matter.py            # Unsupervised anomaly screening & cross-validation
│   ├── medgemma_bridge.py             # Local MedGemma / Copick bridge
│   ├── fetch_cryoet.py                # CZI CryoET Data Portal fetcher
│   ├── fetch_v02_assets.py            # CZI 10301 lamella + annotation fetcher
│   └── pdb_to_glb.py                  # Headless Blender molecular mesh builder
├── unity/                             # Tier 1: Unity 6 URP GPU Bitonic-sorted Sculpted AO Splat Explorer
│   ├── Assets/CryoSplat/              # CryoSplat.shader, SplatSort.compute, CryoSplatExplorer.cs, Editor setup
│   └── Packages/manifest.json
├── data/
│   └── czi_10301/annotations/         # Lightweight orientedpoint .ndjson picks (80S ribosome & ATP synthase)
├── experiments/
│   ├── tilt_ab/                       # Tier 2: Phase 2 Ab-Initio 2D-Tilt Cellular Reconstruction (15.68 Å/px)
│   │   ├── fetch_and_align_tilts.py
│   │   ├── probe_phase2_physics.py    # Even/Odd CryoCARE N2N + 3D Wiener + H2 Z-CTF gate
│   │   ├── run_tilt_512_phase2.py     # k-NN bilayer manifold + Charbonnier + tilt calib (p2a_shift)
│   │   ├── export_rawtilt_to_cryosplat.py
│   │   └── ab_metrics_512_phase2.json # Verified held-out 4-tilt & 3D biology metrics
│   ├── sta_l1/                        # Tier 3: Lane A Eukaryotic Mini-M STA (CZI 10301 @ 3.92 Å/px)
│   │   ├── fetch_l1_tilts.py          # Parallel OME-Zarr L1 streamer & cubic-spline IMOD aligner
│   │   ├── fit_thon_rings_l1.py       # 35-tilt 2D Thon-ring fitter (repairs 12,015 Å CTFFIND4 errors)
│   │   ├── run_subtilt_sta_v2.py      # Gold-Standard Mini-M refinement engine
│   │   ├── polish_v3_sta.py           # z_sign=+1 3D-CTF + empirical C2-Z symmetrized final polish
│   │   ├── validate_and_render_sta.py # Global SO(3) 4UG0/6ZPO docking, chirality & AO rendering
│   │   └── *_metrics.json / *.npz     # Verified FSC curves, Thon fits & converged parameters
│   └── sta_sub5_pp7/                  # Tier 4: Sub-5 Å In-Situ PP7 Viral Capsid (CZI 10455 @ 1.500 Å/px)
│       ├── fetch_l0_10455.py          # Disk-backed memmap L0 raw Falcon 4i OME-Zarr streamer
│       ├── fit_2d_ctf_10455.py        # Raw-detector 2D astigmatic Thon fitter (15–3.6 Å)
│       ├── icosahedral_sym.py         # Exact 60-element I1/I2/I3/I4 group generators & Klein-4 cosets
│       ├── verify_geom_and_sym_bin2.py# AreTomo3 16-patch geometry & bin2 Nyquist verification
│       ├── run_sub5_pp7_l0.py         # Full L0 Klein-4 Fourier I1 Mini-M engine (9m 12s CPU)
│       ├── validate_and_render_sub5_pp7.py # Global SO(3) 1DWN docking, chirality & trilinear AO render
│       └── pp7_*_metrics.json / *.npz # Verified shell/Chen FSC curves, CTF fits & refined parameters
└── scripts/                           # Standalone physics unit tests & CZI dataset survey utilities
    ├── diagnose_sta_physics.py        # Synthetic 3D asymmetric phantom unit test (r=0.9946, exact 7.84 Å Nyquist)
    ├── preflight_10455.py             # CZI 10455 metadata & alignment fetcher
    ├── survey_czi_highres.py          # High-resolution CZI CryoET portal scanner
    └── check_top4_ctf.py              # CTF passband quality checker
```

*Note: Multi-gigabyte raw 2D tilt stacks (`*.npy`), reconstructed 3D volumes (`*.mrc`), and external PDB structures (`*.cif`) are intentionally excluded via `.gitignore`. All lightweight alignment files, particle annotations (`.ndjson`), CTF fits, converged refinement checkpoints (`.npz`), and exact FSC metrics (`.json`) are committed directly so every result can be audited or reproduced cleanly from public CZI CryoET Data Portal and RCSB PDB endpoints.*

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/barber5/auto-cryoet.git
cd auto-cryoet
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Exact Forward/Inverse Physics (Synthetic Nyquist Unit Test)

Before touching experimental data, verify that the Central Slice + 3D-CTF + sub-pixel Fourier shift kernel recovers an asymmetric 3D phantom to exact Nyquist (`r = 0.9946`, `FSC 0.143 = 7.84 Å`):

```bash
python3 scripts/diagnose_sta_physics.py
```

### 3. Reproduce Tier 4 — `4.43 Å` *In-Situ* PP7 Viral Capsid (`CZI 10455`)

```bash
# Stream raw unwarped Falcon 4i L0 tilt frames (31 x 4096 x 4096 @ 1.500 Å/px, ~2.08 GB)
python3 experiments/sta_sub5_pp7/fetch_l0_10455.py

# Fit 2D astigmatic Thon rings directly on raw detector frames (15–3.6 Å)
python3 experiments/sta_sub5_pp7/fit_2d_ctf_10455.py

# Verify AreTomo3 16-patch geometry & Klein-4 Fourier I1 on bin2 (6.45 Å vs 6.00 Å Nyquist)
python3 experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py

# Run full L0 Gold-Standard Mini-M refinement (~9 min on 6 Apple Silicon CPU threads)
python3 experiments/sta_sub5_pp7/run_sub5_pp7_l0.py

# Download external crystal structure 1DWN biological assembly & run chirality + Map-to-Model FSC validation
mkdir -p data/pdb
curl -fsSL https://files.rcsb.org/download/1DWN-assembly1.cif.gz | gunzip > data/pdb/1DWN-assembly1.cif
python3 experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py
```

### 4. Reproduce Tier 3 — *In-Situ* Eukaryotic 80S Ribosome (`15.3 Å`) & ATP Synthase Dimer (`20.0 Å`) (`CZI 10301`)

```bash
# Stream Level-1 tilt frames (35 x 2048 x 2048 @ 3.92 Å/px) & fit 35-tilt 2D Thon rings
python3 experiments/sta_l1/fetch_l1_tilts.py
python3 experiments/sta_l1/fit_thon_rings_l1.py

# Run pure-PyTorch Gold-Standard Mini-M STA + C2-Z / 3D-CTF v3 polish
python3 experiments/sta_l1/run_subtilt_sta_v2.py
python3 experiments/sta_l1/polish_v3_sta.py

# Validate external chirality & Map-to-Model FSC against RCSB PDB 4UG0 & 6ZPO
mkdir -p data/pdb
curl -fsSL https://files.rcsb.org/download/4UG0.cif -o data/pdb/4UG0.cif
curl -fsSL https://files.rcsb.org/download/6ZPO.cif -o data/pdb/6ZPO.cif
python3 experiments/sta_l1/validate_and_render_sta.py
```

### 5. Reproduce Tier 2 (Ab-Initio Cellular 2D-Tilt) & Tier 1 (`CryoSplat v0.7`)

```bash
# Tier 2: Fetch aligned 512x512 tilts (CZI 10301), run Even/Odd CryoCARE+Wiener & Phase 2 p2a_shift
python3 experiments/tilt_ab/fetch_and_align_tilts.py
python3 experiments/tilt_ab/probe_phase2_physics.py
python3 experiments/tilt_ab/run_tilt_512_phase2.py
python3 experiments/tilt_ab/export_rawtilt_to_cryosplat.py

# Tier 1: Fit CryoSplat v0.7 96-byte Sculpted AO volumetric Gaussian splats
python3 pipeline/fetch_cryoet.py
python3 pipeline/fetch_v02_assets.py
python3 pipeline/vol2splat.py --splats 65000
python3 pipeline/find_dark_matter.py
```

---

## Open Datasets & External Standards

- **CZI CryoET Data Portal — Dataset `10301`** (*Chlamydomonas reinhardtii* cryo-plasmaFIB lamellae, `EMPIAR-11756`, Khavnekar et al. 2023): [Dataset 10301](https://cryoetdataportal.czscience.com/datasets/10301)
- **CZI CryoET Data Portal — Dataset `10440`** (CZII CryoET Object Identification Challenge benchmark volumes, Ermel et al. 2024): [Dataset 10440](https://cryoetdataportal.czscience.com/datasets/10440)
- **CZI CryoET Data Portal — Dataset `10455`** (*In-situ* PP7 virus-like particles in *E. coli*, `CZCDP-10336`, Ali et al. 2026): [Dataset 10455](https://cryoetdataportal.czscience.com/datasets/10455)
- **RCSB PDB Atomic Validators:** `4UG0` (Human 80S Ribosome, Khatter et al. 2015), `6ZPO` (Bovine F1Fo ATP Synthase, Spikes et al. 2020), `1DWN` (PP7 Bacteriophage Capsid, Tars et al. 2000).

---

## Citation

If you build on this code, methodology, or monograph, please cite this repository alongside the original open datasets and foundational cryo-ET literature listed in [`docs/technical_monograph.md`](docs/technical_monograph.md#7-references):

```bibtex
@misc{barber2026autocryoet,
  title  = {auto-cryoet: First-Principles Autonomous In-Situ Cryo-Electron Tomography from Sculpted Volumetric Gaussian Splatting to Sub-5 {\AA} Cellular Structural Biology},
  author = {Barber, Rick},
  year   = {2026},
  url    = {https://github.com/barber5/auto-cryoet}
}
```
