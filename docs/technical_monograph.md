# Direct Pure-PyTorch Sub-Tilt Reconstruction and Volumetric Rendering for *In-Situ* Cryo-Electron Tomography: From Sculpted 3D Gaussian Splatting to Sub-5 Å Local Refinement on Public Benchmarks

**Technical Monograph · Computational Structural Biology & Inspectable Scientific Computing**  
**Repository:** `github.com/barber5/auto-cryoet` (`CZI CryoET Data Portal` Datasets `10301`, `10440`, `10455`)  
**External Atomic Standards:** RCSB PDB `4UG0` (80S Ribosome), `6ZPO` (F1Fo ATP Synthase), `1DWN` (PP7 Capsid)

---

## Abstract

Converting noisy, radiation-sensitive two-dimensional electron projections of frozen-hydrated cells into three-dimensional macromolecular density maps is one of the most demanding inverse problems in experimental biology. Historically, high-resolution cryo-electron microscopy (cryo-EM) and cryo-electron tomography (cryo-ET) have depended on deeply specialized software stacks—such as IMOD, AreTomo, CTFFIND4, RELION, Warp, and M—whose black-box conventions can obscure calibration discrepancies. Inspired by the *CryoAnalysisBench* and GPT-6.2 Astra paradigm introduced by Ligo Biosciences and OpenAI (December 2026), which showed that first-principles numerical reconstruction code gated against held-out metrics can match expert single-particle cryo-EM resolution without executing RELION locally, we investigate how far an inspectable, **pure-PyTorch** numerical implementation can be carried in **cellular *in-situ* cryo-ET** when operating directly on public Chan Zuckerberg Initiative (CZI) CryoET Data Portal tilt images and portal-deposited upstream alignments and particle poses.

Across a four-tier experimental program (executing **zero local RELION, Warp, or M binaries** during sub-tilt reconstruction and local refinement, while transparently consuming portal-deposited `IMOD`/`AreTomo3` tilt alignments and `PyTom`/`octopi`/`RELION` starting coordinates), we span two orders of magnitude in spatial scale:

1. **Tier 1 — Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`):** Upgrading a 3D Gaussian splat payload to `96 B` GPU-aligned volumetric ambient occlusion (AO), structure-tensor coherence, and curvature attributes yields pre-pruning in-sample volumetric fits of `30.17 dB` (`r = 0.9856`) on *Chlamydomonas reinhardtii* lamellae (`CZI 10301`) and `39.29 dB` (`r = 0.9918`) on purified lysate (`CZI 10440`). Direct post-pruning rescoring of exported v0.7 vs. v0.6 splat binaries confirms volumetric gains of **`+3.50 dB` raw / `+3.63 dB` affine** (`25.02 / 29.21 dB`, `r = 0.9819` vs. `21.52 / 25.58 dB`, `r = 0.9577`) on `cell_10301` and **`+8.69 dB` raw / `+4.71 dB` affine** (`36.07 / 36.52 dB`, `r = 0.9835` vs. `27.38 / 31.81 dB`, `r = 0.9504`) on `lysate_10440`, while separating volumetric approximation fidelity from AO shading perception.
2. **Tier 2 — Ab-Initio Cellular Tomogram Reconstruction from Raw 2D Tilts (`15.68 Å/px`):** Combining an Even/Odd tilt-to-tilt CryoCARE + 3D Wiener initialization (`H1c`, composite score `5.058`) with k-NN bilayer-manifold restraints, Charbonnier projection loss, and per-tilt shift/gain calibration across `31` training tilts (`CZI 10301`, evaluated on `4` training-excluded validation tilts `[2, 11, 23, 32]`) produces a top-ranked 3DGS splat variant **`p2a_shift`** (score `4.955`) that improves mid-band FRC (`0.549 → 0.570`) and membrane contrast-to-noise ratio (`+1.87` vs. `+1.81` official 35-tilt WBP, while official WBP retains higher membrane AUC `0.895` vs. `0.874`), achieves `8/8` positive local box contrast at annotated ribosome centers (`SNR = +0.652`, Z/X isotropy `0.91` vs. `0.67` WBP), and resurfaces into `64,616` splats (`r = 0.9876` post-pruning).
3. **Tier 3 — *In-Situ* Eukaryotic Sub-Tilt Averaging (`3.92 Å/px`, Nyquist `7.84 Å`):** Running our pure-PyTorch "Mini-M" local sub-tilt solver on a single *C. reinhardtii* lamella (`CZI 10301 lam1_pos4`) exposes a class-specific `−4.50 vox` (`−70.6 Å`) X-coordinate offset in deposited `cytosolic_ribosome` annotations, up to `12,015 Å` mean defocus discrepancies in high-tilt CTFFIND4 estimates, and `±17 Å` residual per-tilt particle motion. Correcting these resolves the **80S cytosolic ribosome** (`N = 452`, `C1`) to **`15.27 Å`** Chen-corrected envelope FSC `0.143` (`19.13 Å` first / `15.88 Å` 3rd-lobe spherical; five coherent Thon lobes tracked to `12.5 Å`; external `4UG0` `r = +0.826`, Map-to-Model `FSC 0.143 = 18.32 Å` vs. `64.6 Å` mirrored) and the **mitochondrial F1Fo ATP synthase V-dimer + curved crista bilayer** (`N = 804`, empirically detected `C2-Z` → `1,608` ASUs) to **`24.87 Å` first crossing and `19.98 Å` second Thon-lobe crossing** Chen-corrected (`26.22 Å` first / `20.14 Å` second-lobe spherical).
4. **Tier 4 — Sub-5 Å Local Sub-Tilt Refinement of the *In-Situ* PP7 Viral Capsid (`1.500 Å/px`, Nyquist `3.00 Å`):** Combining zero-interpolation raw Falcon 4i extraction, portal-deposited AreTomo3 16-patch local deformation geometry and octopi/RELION starting orientations (`CZI 10455 / 25aug25a_Position_101`, `Ann 101`, `N = 693 × 60 = 41,580` ASUs), raw-detector 2D astigmatic Thon-ring fitting, and **Klein-4 ($V_4 < I_1$) right-coset-factored pre-division 3D Fourier-space `I1` symmetrization**, four local Mini-M refinement rounds (`9 min 12 s` reported L0 stage time on 6 Apple Silicon CPU threads after preprocessing) improve capsid-shell FSC `0.143` from **`6.90 Å`** (deposited poses, `FSC(4.68 Å) = +0.023`) to **`4.50 Å`** (`+0.172`), while shuffling orientations within each half collapses agreement to **`20.50 Å`** (`−0.026`). Across explicit masks, half-map FSC `0.143` crosses at **`6.34 Å`** first (rising back above `0.143` to **`4.56 Å`**) with **no real-space mask (whole box)**, **`4.50 Å`** with a **soft hollow capsid-shell mask**, and **`4.435 Å`** (`4.43 Å`) with a **Chen-corrected protein envelope**. Symmetry-only external registration of the 180-chain X-ray structure `1DWN` (without density fitting) against the unsharpened mean map reaches **`4.48 Å`** at `FSC 0.143` and **`8.60 Å`** at conventional map–model `FSC 0.5` (`25.89 Å` / `27.03 Å` inverted hand), with both halves independently favoring the original hand.

Together, these results provide a transparent, independently replayed engineering demonstration of custom pure-PyTorch sub-tilt refinement on well-characterized cryo-ET benchmarks—while carefully delineating upstream provenance requirements, mask definitions, and the prospective confirmation protocol needed for end-to-end pipeline independence.

---

## 1. Introduction & Scientific Motivation

### 1.1 From Single-Particle Cryo-EM to *In-Situ* Cellular Cryo-Electron Tomography

Cryo-electron microscopy (cryo-EM) has transformed structural biology by enabling near-atomic 3D reconstructions of macromolecular complexes flash-frozen in vitreous ice without crystallization [1, 2]. In conventional **single-particle analysis (SPA)**, biochemists purify a protein complex to homogeneity, apply it in a thin (`~20–50 nm`) aqueous film across an EM grid, and collect thousands of dose-fractionated 2D movies containing hundreds of thousands of randomly oriented copies of the same molecule. Because the ice is thin, the sample is compositionally clean, and each particle receives a full `~40–60 e⁻/Å²` electron dose in a single exposure, modern SPA routinely reaches `1.5–3.0 Å` resolution.

**Cellular *in-situ* cryo-electron tomography (cryo-ET)** tackles a fundamentally harder physical regime: imaging macromolecular machines *inside intact, crowded, vitrified cells*—often thinned to `100–250 nm` lamellae via cryo-focused ion beam (cryo-FIB) milling—without destroying their native membranes, organelles, or protein-protein neighborhoods [3, 4]. Rather than capturing one snapshot per view, the microscope tilts the specimen incrementally (typically `−60°` to `+60°` in `3°` steps using a dose-symmetric acquisition scheme [5]), recording a 2D **tilt series** of `31–41` projections of the exact same cellular slab.

For researchers coming from machine learning, computer vision, or computational physics, five intertwined physical constraints distinguish *in-situ* cryo-ET from standard 3D tomographic reconstruction:

1. **Severe Electron-Dose Fractionation and Radiation Damage:** Biological molecules break chemical bonds under a `300 kV` electron beam. A total budget of `~100–145 e⁻/Å²` must be split across `31–41` tilts (`~3–4 e⁻/Å²` per tilt), producing raw images with signal-to-noise ratios (SNRs) far below `0.1`. High-resolution structural details (`< 5 Å`) are destroyed first, decaying exponentially with cumulative dose according to the Grant–Grigorieff critical exposure curve [6].
2. **The Missing Wedge:** Because a planar cellular slab becomes effectively infinitely thick to electrons as tilt angle approaches `±90°`, practical cryo-ET tilts stop around `±45°–±60°`. By the Fourier Central Slice Theorem, unmeasured projection angles leave an unmeasured double-wedge in 3D Fourier space, smearing reconstructed volumes along the beam axis (`Z`) and distorting membranes and particles.
3. **Oscillatory Contrast Transfer Function (CTF) and 3D Defocus Gradients:** Frozen biological specimens are weak phase objects. To generate phase contrast, the microscope is intentionally defocused by `2–4 µm`, multiplying each 2D Fourier projection by an oscillatory sine-like **Contrast Transfer Function (CTF)** that flips phase signs repeatedly across spatial frequency and hits exact zero crossings (Thon-ring minima) [7]. Moreover, in a tilted `200 nm` cellular slab, particles at opposite ends of the field of view or at different depths along the beam axis sit at *different* defoci—requiring per-particle **3D-CTF** modeling [8].
4. **Non-Rigid Specimen Motion and Alignment Residuals:** Under electron irradiation, vitrified cellular lamellae bend, dome, and drift dynamically between tilts by tens of Ångströms [9, 10]. Global tilt alignments leave residual per-tilt and per-particle local displacements that smear out sub-nanometer information unless modeled locally across space and tilt index.
5. **The Sub-Tilt Reconstruction Bottleneck:** Conventional cryo-ET workflows first warp raw 2D tilt frames into a 3D tomogram via weighted back-projection (WBP), then crop 3D subvolumes ("subtomograms") to average identical macromolecules. Every real-space interpolation, tilt-alignment residual, and flat-CTF approximation attenuates high-frequency signal. Modern frameworks such as **Warp** [11], **M** [10], and **RELION-5** [12] recover near-atomic *in-situ* detail by bypassing reconstructed tomograms and refining particle poses, local 3D-CTF parameters, and space-time image deformations *directly against raw 2D tilt-series images* ("sub-tilt averaging").

### 1.2 Inspiration from *CryoAnalysisBench* and GPT-6.2 Astra

In December 2026, Ligo Biosciences and OpenAI introduced **CryoAnalysisBench** and demonstrated **GPT-6.2 Astra** across `100` structural biology benchmark tasks (`50` map reconstruction, `30` atomic model building, `10` end-to-end, `10` local resolution) [13, 14]. Rather than invoking monolithic legacy pipelines via opaque CLI wrappers, Astra wrote custom GPU-native numerical reconstruction code, inspected intermediate visual diagnostics, and systematically tested physical hypotheses against held-out data—producing `2×` as many high-scoring maps in half the mean time (`4.4 h` vs. `8.8 h` with RELION) and matching the deposited `2.10 Å` 20S proteasome map (`2.03 Å`) while revealing that specialized domain priors (Coot stereochemistry, boosting model-building reward `0.76 → 0.90`) remain complementary where geometric constraints are tight.

### 1.3 Scope, Upstream Provenance, and Four-Tier Program Architecture

This monograph translates the **first-principles pure-PyTorch solver + explicit diagnostic falsification** approach into cellular *in-situ* cryo-ET across four progressive tiers. To keep scientific claims strictly bounded, we distinguish clearly throughout between **local solver execution** and **consumed upstream portal metadata**:

- **Zero legacy cryo-EM binaries executed locally:** All volumetric Gaussian splat optimization (Tier 1), 2D-tilt cellular reconstruction (Tier 2), direct 2D Thon-ring fitting, 3D Fourier Wiener slice assembly, Klein-4 icosahedral Fourier symmetrization, and local Mini-M sub-tilt refinement (Tiers 3–4) are implemented and executed strictly in standalone Python/PyTorch/NumPy/SciPy (with Unity 6 HLSL shaders for Tier 1 visualization).
- **Portal-deposited upstream alignments and starting poses consumed:** Because our focus is direct sub-tilt reconstruction and local refinement on open benchmarks rather than end-to-end de novo particle picking or movie frame motion correction, Tiers 2–4 consume open CZI CryoET Data Portal tilt alignments (`IMOD` `.xf` for `10301`; `AreTomo3` `.aln` for `10455`) and deposited particle annotations (`PyTom` / subtomogram-refined coordinates for `10301`; `octopi 1.2.0` + `RELION 5.0`-classified and refined starting poses in `Ann 101` for `10455`). Consequently, our Tier 4 result specifically demonstrates **high-resolution custom sub-tilt reconstruction and local refinement** (`6.90 Å → 4.50 Å` capsid-shell FSC `0.143`) rather than end-to-end independence from upstream picking/classification.

```mermaid
flowchart TD
    Raw["CZI CryoET Portal Inputs: Public Tilts + Portal Alignments & Starting Poses"] --> T1
    Raw --> T2
    Raw --> T3
    Raw --> T4

    subgraph S1["Tier 1: Interactive 3D Cellular Visualization"]
        T1["CryoSplat v0.7 (96 B GPU Splat Payload: AO, Coherence, Curvature)"]
        T1R["Post-Pruning Payload Gain: +3.50 to +8.69 dB Raw vs v0.6"]
        T1 --> T1R
    end

    subgraph S2["Tier 2: Ab-Initio Cellular 2D-Tilt Reconstruction (15.68 A/px)"]
        T2["Even/Odd Tilt CryoCARE + Wiener (H1c) -> k-NN Bilayer 3DGS + Tilt Calib"]
        T2G["4 Training-Excluded Validation Tilts + 3D Contrast Metrics"]
        T2R["Top 3DGS Variant p2a_shift (4.955 vs H1c 5.058; Mem CNR +1.87)"]
        T2 --> T2G
        T2G -->|"Reject H2 Z-CTF at 15.68 A/px"| T2
        T2G -->|"Accept"| T2R
    end

    T2R -.->|"Resurfaced Ab-Initio Splats (r=0.988)"| T1

    subgraph S3["Tier 3: Lane A Eukaryotic Mini-M STA (3.92 A/px, CZI 10301)"]
        T3["Direct 2D Thon Fit + Affine Tilt Warps + Local 3D-CTF + C2-Z Sym"]
        T3G["Half-Map FSC + 4UG0 / 6ZPO External Docking"]
        T3R["80S Ribo 15.3 A; ATP Dimer 24.9 A 1st / 20.0 A 2nd Lobe"]
        T3 --> T3G
        T3G -->|"Expose -70.6 A X-Offset, CTF & Motion Residuals"| T3
        T3G -->|"Accept"| T3R
    end

    subgraph S4["Tier 4: Sub-5 A Local Mini-M Refinement (1.500 A/px, CZI 10455)"]
        T4["Raw Falcon 4i + AreTomo3 16-Patch + Klein-4 (V4 < I1) Fourier Sym"]
        T4G["3 Explicit Masks + Orientation-Shuffle Control + Symmetry-Only 1DWN"]
        T4R["6.90 -> 4.50 A Shell (4.435 A Chen; 6.34/4.56 A Whole-Box; 4.48 A vs 1DWN)"]
        T4 --> T4G
        T4G -->|"Fix Missing-Cone Dilution & +450 A Defocus"| T4
        T4G -->|"Accept"| T4R
    end
```

---

## 2. Datasets, Instrument Parameters & Validation Standards

All experimental data were streamed directly from the **Chan Zuckerberg Initiative (CZI) CryoET Data Portal** [16] in standard OME-Zarr and MRC/metadata formats, and validated post-hoc against experimentally determined atomic structures deposited in the **RCSB Protein Data Bank (PDB)**. Table 1 summarizes all biological datasets, consumed upstream provenance, and external atomic references across the four tiers.

### Table 1: Experimental Cryo-ET Datasets, Upstream Provenance, and External Atomic Standards

| Identifier & Run | Biological System | Instrument & Detector | Acquisition Geometry & Upstream Alignment | Voxel / Pixel Grids Used | Particle Cohorts & Starting Poses | Primary Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CZI `10301`** (`EMPIAR-11756`) `01122021_BrnoKrios_arctis_lam1_pos4` [17] | *Chlamydomonas reinhardtii* intact cellular cryo-plasmaFIB lamella | FEI Titan Krios (`300 kV`, `Cs = 2.7 mm`), Selectris X energy filter, Falcon IV (`TEM Tomography 5`) | `35` dose-symmetric tilts (`−52.01°` to `+49.99°`, `3.0°` step, tilt axis `−85.0°`, `143.38 e⁻/Å²` over `41` nominal frames, quality `5/5`); portal `IMOD` `.xf` + `CTFFIND4` | `scale1` WBP: `256×512×512 @ 15.68 Å/vox`; `L1`: `35×2048×2048 @ 3.92 Å/px` (Nyquist `7.84 Å`) | `452` `cytosolic_ribosome` (`PyTom` picks, `C1`); `804` `atp_synthase` (portal subtomogram picks, `C2-Z` → `1,608` ASUs) | Tiers 1, 2, 3 (`cell_10301`, `rawtilt_10301`, Lane A STA) |
| **CZI `10440`** (CZII Object ID Challenge) [16] | Purified macromolecular lysate / phantom tomogram | Cryo-TEM tomogram benchmark volume | Standard portal denoised & raw benchmark tomograms | Volume rendered at portal native scale | Multi-species complexes (`55,610` post-pruned splats) | Tier 1 (`lysate_10440` CryoSplat v0.7 evaluation) |
| **CZI `10455`** (`CZCDP-10336`) `25aug25a_Position_101` [18] | *Escherichia coli* BL21(DE3) expressing *Pseudomonas* phage PP7 virus-like particles | Titan Krios G4 (`300 kV`, `Cs = 2.7 mm`), Selectris X energy filter, Falcon 4i (`Tomo5`) | `31` dose-symmetric tilts (`−45.01°` to `+44.99°`, `3.0°` step, `120.0 e⁻/Å²`, `~2.6–2.8 µm` defocus, quality `5/5`); portal `AreTomo3` `LOCAL` `16`-patch `.aln` (`ROT = −96.4106°`, `dfHand = −1`) | Raw unwarped `L0`: `31×4096×4096 @ 1.500 Å/px` (Nyquist `3.00 Å`); `bin2` verification: `3.00 Å/px` | `Ann 101` (`octopi 1.2.0` + `RELION 5.0` 2D/3D classified & refined starting poses): `N = 693` VLPs (`I1` 60-fold → **`41,580` ASUs**); `15` central tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) | Tier 4 (Sub-5 Å local sub-tilt refinement of PP7 capsid) |
| **PDB `4UG0`** [19] | Human 80S cytosolic ribosome (`218,531` heavy atoms) | Single-particle cryo-EM (`3.6 Å`) | External atomic reference | Rasterized to `112³ @ 3.92 Å/vox` | `C1` | Post-hoc docking, chirality & Map-to-Model FSC for Tier 3 |
| **PDB `6ZPO`** [20] | Bovine mitochondrial F1Fo ATP synthase (`39,323` heavy atoms) | Single-particle cryo-EM | External atomic monomer reference | Rasterized to `112³ @ 3.92 Å/vox` | Monomer docked into `C2-Z` dimer | Cross-kingdom structural comparison for Tier 3 |
| **PDB `1DWN`** (`assembly1`) [21] | *Pseudomonas* phage PP7 `T = 3` icosahedral capsid (`180` chains, `174,240` heavy atoms, `r ∈ [107.9, 153.5] Å`) | X-ray crystallography (`3.7 Å`) | External atomic reference | Rasterized to `256³ @ 1.500 Å/vox` | `I1` (`T = 3`, `60` trimers) | Symmetry-only & docked external chirality / Map-to-Model FSC for Tier 4 |

### 2.1 Data Partitioning, Half-Set Provenance, and Validation Controls

Rigorous resolution reporting in cryo-EM requires distinguishing genuine signal recovery from overfitting, mask correlation, and upstream half-set coupling [15, 27]. We document our exact data-partitioning protocol and its limitations transparently:

- **Tier 2 (2D-Tilt Cellular Reconstruction):** Four tilt indices (`[2, 11, 23, 32]`) were excluded from all 31-tilt training, Even/Odd CryoCARE denoising, Wiener initialization, and shift/gain optimization, and used as a 4-tilt validation set for variant comparison via 2D Fourier Ring Correlation (`FRC`). We note explicitly that indices `2` and `32` were previously queried during the coarse initial geometry sign check (`fetch_and_align_tilts.py`, testing `±` tilt-axis sign and alignment convention against the official 35-tilt tomogram); they are therefore **training-excluded validation tilts** rather than strictly untouched test tilts. Zero MemBrain masks or official WBP voxels entered any Tier 2 optimization objective.
- **Tiers 3 & 4 (Half-Set Splitting & Provenance Boundary):** Particle records were split into even (`Half-A`) and odd (`Half-B`) subsets by row parity *after* importing the portal-deposited annotations. During local refinement, every per-tilt affine warp, rigid 3D shift, local defocus adjustment, `SO(3)` search, and Fourier-space symmetry accumulation ran strictly inside each half-set against its own independent half-map reference. However, three provenance caveats apply to strict end-to-end Gold-Standard independence: (i) for `CZI 10455 Ann 101`, upstream `RELION 5.0` starting orientations were imported without upstream `_rlnRandomSubset` half-set labels (which are absent from portal `.ndjson` files), and median angular change during local refinement was `0.25°` (`max = 0.85°`); (ii) mutual half-set FSC was used to gate refinement rounds and hyperparameter choices; and (iii) in `99.2%` of valid PP7 projections (`10,264` patches across `15` tilts), an opposite-half particle center lies within one `256`-pixel box width (`384 Å`), creating shared detector pixels in the outer box corners. To test whether the `4.4–4.5 Å` PP7 signal could arise from shared background or pose bias rather than genuine particle-specific structure, we pair half-map FSC with two decisive orthogonal controls: a **within-half orientation-shuffle negative control** (`20.50 Å`) and **symmetry-only external `1DWN` crystal registration without density fitting** (`4.48 Å` original vs. `25.89 Å` inverted hand, independently confirmed in both halves).

---

## 3. Mathematical Formulation & Computational Methods

### 3.1 Physical Forward Model of Cryo-ET Projections

Let $V(\mathbf{r}) \in \mathbb{R}$ denote the 3D electrostatic scattering potential of a macromolecule (or cellular slab) in its canonical coordinate frame $\mathbf{r} = (x, y, z)^\top$, with 3D Fourier transform $\hat{V}(\mathbf{k}) = \mathcal{F}_{3\text{D}}[V](\mathbf{k})$. Under the weak-phase object approximation and the **Fourier Central Slice Theorem**, a noise-free, CTF-modulated 2D projection $I_{p,t}(\mathbf{u})$ of particle $p$ in tilt frame $t$ is governed in 2D spatial frequency $\mathbf{k}_\perp = (k_x, k_y)^\top$ by

$$\hat{I}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}(\mathbf{k}_\perp)\, D_t(\|\mathbf{k}_\perp\|)\, e^{-2\pi i\, \mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}\, \hat{V}\!\left(R_{p,t}^\top \begin{bmatrix} \mathbf{k}_\perp \\ 0 \end{bmatrix}\right) + \hat{\epsilon}_{p,t}(\mathbf{k}_\perp),$$

where $R_{p,t} \in \text{SO}(3)$ maps the particle's canonical frame to the detector frame of tilt $t$, $\mathbf{s}_{p,t} \in \mathbb{R}^2$ is the sub-pixel detector shift induced by rigid 3D particle displacement and local tilt deformation, and $\hat{\epsilon}_{p,t}$ is additive frequency-dependent shot and structural background noise.

#### Relativistic Astigmatic 3D-CTF
For an electron microscope operating at accelerating voltage $U = 300\text{ kV}$ and spherical aberration $C_s = 2.7\text{ mm}$, the relativistically corrected de Broglie wavelength is $\lambda = 0.019687\text{ Å}$. Letting $k = \|\mathbf{k}_\perp\|$ and azimuth $\phi = \text{atan2}(k_y, k_x)$, the astigmatic objective defocus at tilt $t$ with major/minor defoci $(\Delta z_{1,t}, \Delta z_{2,t})$ and astigmatism azimuth $\alpha_t$ is augmented by each particle's beam-axis depth $z_{\text{beam}}(p,t)$ and local refinement residual $\delta \Delta z_{p,t}$:

$$\Delta z_{p,t}(\phi) = \frac{\Delta z_{1,t} + \Delta z_{2,t}}{2} + \frac{\Delta z_{1,t} - \Delta z_{2,t}}{2}\cos\!\big(2(\phi - \alpha_t)\big) + s_z\, z_{\text{beam}}(p,t) + \delta \Delta z_{p,t},$$

where $s_z \in \{+1, -1\}$ is the microscope/alignment defocus-handedness sign (empirically verified via half-map FSC rather than assumed: `s_z = +1` for `CZI 10301` IMOD geometry and `s_z = −1` matching AreTomo3 `dfHand = −1` for `CZI 10455`). The wave aberration phase $\chi_{p,t}(\mathbf{k}_\perp)$ and contrast transfer function (with amplitude contrast fraction `w = 0.07–0.10`) are

$$\chi_{p,t}(\mathbf{k}_\perp) = -\pi \lambda\, \Delta z_{p,t}(\phi)\, k^2 + \frac{\pi}{2}\, C_s \lambda^3 k^4,$$

$$\text{CTF}_{p,t}(\mathbf{k}_\perp) = -\sqrt{1 - w^2}\,\sin\chi_{p,t}(\mathbf{k}_\perp) - w\,\cos\chi_{p,t}(\mathbf{k}_\perp).$$

#### Grant–Grigorieff Cumulative Exposure-Dose Envelope
To weight each tilt $t$ optimally according to cumulative radiation damage $d_t$ (in $\text{e}^-/\text{Å}^2$, ordered by dose-symmetric acquisition index rather than tilt angle [5]), we apply the empirical Grant–Grigorieff critical exposure envelope [6]:

$$N_{\text{crit}}(k) = 0.245\, k^{-1.665} + 2.81, \qquad D_t(k) = \exp\!\left(-\frac{d_t}{2\, N_{\text{crit}}(k)}\right).$$

At `k = 1/(4.5 Å)`, `N_crit ≈ 5.8 e⁻/Å²`, meaning tilts with cumulative dose `> 60 e⁻/Å²` contribute `< 0.6%` of sub-5 Å amplitude while adding full shot noise. Restricting Tier 4 `L0` refinement to the `15` lowest-dose central tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) therefore preserves `> 99%` of sub-5 Å physical signal while cutting compute and memory requirements in half.

### 3.2 Direct 2D Astigmatic Thon-Ring Verification and Fitting

Rather than trusting upstream CTF metadata blindly, we implemented standalone raw-detector 2D Thon-ring fitters (`fit_thon_rings_l1.py` for Tier 3 and `fit_2d_ctf_10455.py` for Tier 4) modeled on the core physics of CTFFIND4 [7]. For each tilt image, we compute tile-averaged 2D log power spectral densities (PSDs) across the central cellular slab, subtract a smooth radial background $B(k)$ via rolling annular median/polynomial fitting, and maximize the zero-mean normalized cross-correlation (NCC) between the background-subtracted 2D PSD and $|\text{CTF}(\mathbf{k}_\perp; \Delta z_1, \Delta z_2, \alpha)|^2$ over the target spatial-frequency passband (`30–10 Å` for `L1`; `15–3.6 Å` for `L0`). This diagnoses convention mismatches (such as `α` vs. `90° − α` astigmatism axes), large high-tilt metadata discrepancies (up to `12,015 Å` mean defocus difference in `CZI 10301`), and subtle `~+450 Å` early-tilt defocus plane offsets (`CZI 10455`) that invert phase across `5.5–3.6 Å`.

### 3.3 Tier 1: Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`)

Standard 3D Gaussian Splatting (3DGS) [22] excels at view synthesis via translucent additive/alpha-blended ellipsoids, but applied naively to noisy cellular tomograms it produces a "cloudy" fog that obscures organelle boundaries and macromolecular silhouettes. In `CryoSplat v0.7`, we upgraded the volumetric splat extraction pipeline (`vol2splat.py`) and custom Unity HLSL renderer (`SplatSort.compute`, `CryoSplat.shader`, `CryoSplatExplorer.cs`) around ChimeraX-style [23] **Sculpted Volumetric Ambient Occlusion**:

- **Expanded `96 B` GPU-Aligned Splat Payload:** Each anisotropic 3D Gaussian primitive was upgraded from `20` floats (`80 B`) to `24` floats (`96 B`, 16-byte GPU-aligned), appending three precomputed local descriptors sampled from the normalized volume after Gaussian fitting: directional **volumetric ambient occlusion (`ao`)**, **3D structure-tensor coherence (`coherence`)**, and local **isosurface curvature (`curvature`)**.
- **Morphological Low-Coherence Pruning:** After fitting, isolated low-amplitude / low-coherence background flecks (`amp < 0.070` or `coherence < 0.28` with `amp < 0.34`) are pruned before binary export. Because `vol2splat.py` logs its headline optimization PSNR/Pearson `r` immediately *prior* to pruning, Section 4.1 explicitly reports **both** the pre-pruning in-sample optimization score and an independent **post-pruning rescore of the final exported v0.7 vs. v0.6 splat binaries** against the normalized volumes. The biological vs. vitreous-ice identity of pruned flecks is purely morphological pending independent ground-truth labeling.
- **Cross-Validated Dark Matter Screening:** Unsupervised morphological outlier picks (`find_dark_matter.py`, `medgemma_bridge.py`) are cross-checked against local descriptor support to separate candidate unannotated density clusters from isolated noise.

### 3.4 Tier 2: Ab-Initio Raw 2D-Tilt Reconstruction (`512×512 @ 15.68 Å/px`)

To test differentiable 3D Gaussian reconstruction directly from raw 2D tilts without MemBrain or official WBP supervision, we implemented a two-stage solver (`probe_phase2_physics.py`, `run_tilt_512_phase2.py`):

1. **Even/Odd Tilt-to-Tilt Initialization Consensus (`H1c`):** The `31` training tilts are split into alternating `Even` (`16` tilts) and `Odd` (`15` tilts) subsets. We compute both a 3D Even/Odd Wiener-filtered back-projection (`H1a`, empirical Even/Odd 3D FSC `0.143 = 85.1 Å`) and a 3D **CryoCARE** convolutional denoiser (`H1b`, `CryoCARE3DNet(ch=8)` trained on `32` lamella-slab tiles mapping Even ↔ Odd volumes [24]). Because alternating entire tilt angles pairs slightly different angular transfer functions, this constitutes a **tilt-to-tilt restoration** experiment (whereas splitting movie frames within each tilt angle supplies matched-angle noise pairs). Fusing `H1a` and `H1b` yields `H1c`.
2. **Differentiable 2D-Tilt 3DGS Refinement (`P2A`–`P2C`):** Starting from a 200k-primitive 3D Gaussian field seeded on `H1c`, we optimize directly against the `31` training tilts using a **Charbonnier SNR-weighted 2D projection loss**, a **k-NN bilayer-manifold tangent smoothing restraint**, and **per-tilt affine shift and gain calibration** (`H3`). Note that `run_tilt_512_phase2.py` selects among the four final 3DGS splat variants (`p2a_noshift`, `p2a_shift`, `p2b_joint`, `p2c_sharp`); as audited in Section 4.2, evaluating the exact same composite score on the voxel initialization `H1c` itself scores higher overall due to `H1c`'s stronger high-band `FRC_hi`, highlighting the trade-off between voxel high-frequency preservation and 3DGS membrane continuity.

### 3.5 Tiers 3 & 4: Pure-PyTorch "Mini-M" Sub-Tilt Averaging & Klein-4 Fourier Symmetry

To bridge from `15.68 Å` whole-cell visualization to `15 Å` eukaryotic complexes (Tier 3) and `< 5 Å` viral local refinement (Tier 4), we built a pure-PyTorch multi-particle sub-tilt reconstruction and local refinement engine conceptually aligned with Warp/M [10, 11] and RELION-5 [12].

#### Zero-Interpolation Raw-Detector Extraction & AreTomo3 16-Patch Geometry
Every real-space tilt-stack pre-warping step convolves the image with an interpolation kernel that damps frequencies near Nyquist (`3–5 Å`). For Tier 4 (`CZI 10455 @ 1.500 Å/px`), we eliminated tilt-stack pre-warping entirely: particle patches (`256×256` at `1.500 Å/px` = `384 Å`) are cropped **directly from the raw unwarped `4096×4096` Falcon 4i frames** using exact analytical 3D-to-2D projection incorporating portal-deposited AreTomo3 `.aln` global tilt-axis rotation (`ROT = −96.4106°`), global shifts, and **16-patch local deformation vectors** [25]. Sub-pixel alignment is performed strictly by exact Fourier phase shifts $e^{-2\pi i\,\mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}$.

#### Shell-Adaptive 3D Fourier Wiener Reconstruction
Given per-particle Fourier patches $\hat{I}_{p,t}(\mathbf{k}_\perp)$, effective combined transfer weight $W_{p,t}(\mathbf{k}_\perp) = \omega_{p}\,\text{CTF}_{p,t}(\mathbf{k}_\perp)\,D_t(\|\mathbf{k}_\perp\|)$ (where $\omega_p$ is an optional per-particle outlier weight), and trilinear Fourier insertion onto the 3D reciprocal lattice $\mathbf{k} = R_{p,t}^\top[\mathbf{k}_\perp, 0]^\top$, we accumulate complex numerator $F(\mathbf{k})$ and squared-weight denominator $W_2(\mathbf{k})$:

$$F(\mathbf{k}) = \sum_{p,t} W_{p,t}(\mathbf{k}_\perp)\, e^{+2\pi i\,\mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}\, \hat{I}_{p,t}(\mathbf{k}_\perp), \qquad W_2(\mathbf{k}) = \sum_{p,t} W_{p,t}^2(\mathbf{k}_\perp).$$

Rather than using a flat scalar Wiener damping constant $\tau$ (which severely over-damps high spatial frequencies where $W_2(\mathbf{k})$ drops by orders of magnitude due to $D_t^2(k)$), we compute a **shell-adaptive Wiener regularizer** $\tau(k) = \gamma\,\overline{W_2}(k)$ scaled to the mean squared transfer weight in each spherical shell $k$, recovering the 3D spectrum via

$$\hat{V}(\mathbf{k}) = \frac{F(\mathbf{k})}{W_2(\mathbf{k}) + \tau(\|\mathbf{k}\|)}.$$

#### Pre-Division 3D Fourier-Space Symmetry & Klein-4 ($V_4 < I_1$) Right-Coset Factorization
A pivotal numerical issue arose in Tier 4 when reconstructing icosahedral (`I1`, 60-fold) PP7 capsids from `CZI 10455 Ann 101`. Upstream subtomogram classification canonicalizes every particle's orientation into a **single asymmetric unit (ASU) triangle** of the `I1` icosahedral group (empirically verified: `row2 = R^T e_z` fills the exact theoretical triangle `tilt ≤ 31.64°` vs. `31.72°` theoretical [26]). Consequently, in `C1` space, `~85%` of the 3D reciprocal sphere sits inside an unmeasured missing cone. Performing Wiener division *first* and then averaging the 60 symmetry copies in real space ("post-division symmetrization") averages each measured high-frequency voxel against `~5` noisy zero-filled missing-cone voxels, collapsing SNR.

The exact solution is **pre-division 3D Fourier-space symmetrization**: summing both numerator $F(\mathbf{k})$ and denominator $W_2(\mathbf{k})$ across all $g \in G$ ($|G| = 60$ for $I_1$) *before* dividing:

$$\hat{V}_G(\mathbf{k}) = \frac{\sum_{g \in G} F(g\mathbf{k})}{\sum_{g \in G} W_2(g\mathbf{k}) + \tau_G(\|\mathbf{k}\|)}.$$

Computing 60 full 3D trilinear resamplings on a `256³` complex grid per half-map is computationally heavy. Observing that the standard Heymann–Belnap `I1` rotational icosahedral group ($I_1 \cong A_5$) [26] contains the diagonal **Klein four-group** as a subgroup (specifically a non-normal subgroup, since $A_5$ is simple, with normalizer of order `12` in $I_1$),

$$V_4 = \big\{\text{diag}(+1,+1,+1),\; \text{diag}(+1,-1,-1),\; \text{diag}(-1,+1,-1),\; \text{diag}(-1,-1,+1)\big\} < I_1,$$

Lagrange's theorem nevertheless partitions $I_1$ into `15` exact disjoint right cosets of $V_4$:

$$I_1 = \bigsqcup_{j=1}^{15} V_4\, g_j.$$

Because every element of $V_4$ is an **exact zero-interpolation axis sign flip** on the discrete 3D FFT grid—and Friedel symmetry $\hat{V}(-\mathbf{k}) = \hat{V}^*(\mathbf{k})$ pairs upper and lower hemispheres exactly—we first apply the `4` exact $V_4$ flips to the raw $(F, W_2)$ grids with zero interpolation error, and then perform only `15` trilinear coset resamplings instead of `60`. Independent verification on a Hermitian 3D Fourier grid confirmed that this factored implementation matches a direct 60-operation sum to a relative error of `2.5 × 10⁻⁷`, reducing 3D trilinear resampling count `4×` (`60 → 15`) and eliminating missing-cone dilution.

#### Multi-Scale Local Mini-M Refinement Loop
Inside each parity-split half-set (`Half-A` and `Half-B`), each refinement round projects the current half-map $\hat{V}_{\text{half}}$ into each particle's 2D tilt frame $\hat{P}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}\,D_t\,\hat{V}_{\text{half}}(R_{p,t}^\top[\mathbf{k}_\perp,0]^\top)$ and updates four physical parameter blocks sequentially:

1. **Per-Tilt 2D Affine Image Warp (`M`-style):** Sub-pixel cross-correlation peak shifts $\Delta \mathbf{u}_{p,t}$ across all particles $p$ in tilt $t$ are fit with a ridge-regularized 2D affine deformation model $\mathbf{w}_t(x,y) = A_t [x, y]^\top + \mathbf{b}_t$ (`6` parameters per tilt), absorbing residual linear per-tilt alignment/magnification/doming distortion without overfitting single particles.
2. **Incremental Rigid 3D Particle Shift $(\Delta X_p, \Delta Y_p, \Delta Z_p)$:** Residual post-warp 2D shifts across all tilts $t$ for particle $p$ are inverted by dose-weighted least squares into a physically consistent 3D translation update in tomogram space.
3. **Local Per-Tilt and Per-Particle Defocus Refinement ($\delta \Delta z_t$, $\delta \Delta z_p$):** Direct line search maximizing the CTF-weighted phase-correlation inner product $\sum_{\mathbf{k}_\perp} \text{Re}\!\big[\hat{I}_{p,t}^*(\mathbf{k}_\perp)\,\hat{P}_{p,t}(\mathbf{k}_\perp; \Delta z + \delta)\big]$ across the high-resolution passband.
4. **Vectorized Geodesic `SO(3)` Angular Refinement + Outlier Weighting:** Multi-scale Fibonacci/axis-angle search perturbations (`±10° → ±0.55°` in Tier 3; `±0.60° → ±0.25°` in Tier 4) evaluated in vectorized PyTorch batches, paired with per-particle score-based soft down-weighting $\omega_p$.

#### Explicit Mask Hierarchy, Noise Substitution, and External Map–Model Validation
Because real-space masks strongly influence FSC curves, we report three explicit mask tiers for PP7: **(i) whole-box truly unmasked** (zero real-space masking), **(ii) geometric radial mask** (spherical mask for Tier 3; smooth hollow capsid shell `r ∈ [88, 161] Å` for hollow PP7 VLPs), and **(iii) protein-envelope mask corrected via Chen et al. (2013) high-resolution phase-randomized noise substitution** [27]:

$$\text{FSC}_{\text{true}}(k) = \frac{\text{FSC}_{t}(k) - \text{FSC}_{n}(k)}{1 - \text{FSC}_{n}(k)} \quad \text{for } k > k_{\text{rand}},$$

where $\text{FSC}_t$ is the masked half-map FSC and $\text{FSC}_n$ is the masked FSC after randomizing Fourier phases of both half-maps independently beyond $k_{\text{rand}}$. Final display maps are filtered with the **Rosenthal–Henderson** $C_{\text{ref}}$ weight [1],

$$C_{\text{ref}}(k) = \sqrt{\frac{2\,\text{FSC}_{\text{true}}(k)}{1 + \text{FSC}_{\text{true}}(k)}},$$

combined with gentle Guinier B-factor sharpening (`−35` to `−80 Å²`). For external crystal validation of PP7, we report both global docked validation and a **zero-density-fitting symmetry-only registration** of `1DWN` against the *unsharpened* half-maps and mean map at both **`FSC = 0.143`** (high-frequency phase correlation) and conventional **map–model `FSC = 0.5`** (where map-to-model SNR ≈ 1) [1].

---

## 4. Experimental Results

### 4.1 Tier 1: CryoSplat v0.7 Sculpted Volumetric AO Rendering

Upgrading `CryoSplat` from translucent `80 B` additive splats (`v0.6`) to `96 B` Sculpted Volumetric AO + structure-tensor coherence + curvature splats (`v0.7`) improves both volumetric density fidelity and visual separation of organelle membranes and macromolecular complexes across intact cellular lamellae (`cell_10301`), purified lysates (`lysate_10440`), and resurfaced ab-initio 2D-tilt reconstructions (`rawtilt_10301`). Because `vol2splat.py` records its optimization PSNR prior to morphological fleck pruning and AO sampling, Table 2 explicitly separates **pre-pruning in-sample approximation** from **direct post-pruning rescoring of the exported v0.7 vs. v0.6 splat binaries** against the normalized volumes.

![CryoSplat v0.6 Soft Cloud vs. v0.7 Sculpted AO + Phase 2 3D Comparison](figures/cryosplat_v06_vs_v07_sheet.png)

*Figure 1: Identical-viewpoint 3D rendering comparison between `CryoSplat v0.6` translucent soft-cloud splats (left column) and `CryoSplat v0.7` Sculpted Volumetric AO + morphological fleck pruning (right column), including the resurfaced ab-initio `rawtilt_10301` reconstruction powered by Phase 2 `p2a_shift`.*

### Table 2: CryoSplat v0.7 Pre-Pruning Optimization Fit vs. Direct Post-Pruning Exported Payload Rescore

| Scene (`StreamingAssets`) | Source Dataset | Final Splats (`v0.7` / `v0.6`) | Pre-Pruning Fit (`v0.7` PSNR / `r`) | **Post-Pruning Exported `v0.7` (Raw / Affine PSNR, `r`)** | **Exported `v0.6` Baseline (Raw / Affine PSNR, `r`)** | **Post-Pruning Gain (`v0.7 − v0.6`)** | Morphological Flecks Pruned |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cell_10301`** | `CZI 10301` (`C. reinhardtii`) | `64,150` / `64,901` | `30.17 dB` / `0.9856` | **`25.02` / `29.21 dB`**, `r = 0.9819` | `21.52` / `25.58 dB`, `r = 0.9577` | **`+3.50 dB` raw (`+3.63 dB` aff)** | `8,916` low-coherence flecks |
| **`lysate_10440`** | `CZI 10440` (purified lysate) | `55,610` / `63,871` | `39.29 dB` / `0.9918` | **`36.07` / `36.52 dB`**, `r = 0.9835` | `27.38` / `31.81 dB`, `r = 0.9504` | **`+8.69 dB` raw (`+4.71 dB` aff)** | `3,693` low-coherence flecks |
| **`rawtilt_10301`** | `CZI 10301` ab-initio (`p2a_shift`) | `64,616` / `49,078` | `31.06 dB` / `0.9894` | **`25.97` / `30.58 dB`**, `r = 0.9876` | `16.83` / `17.16 dB`, `r = 0.6773`* | Seamless ab-initio resurface | Zero MemBrain / WBP pasting |

*Note (rawtilt\_10301): The v0.6 binary represented the earlier hybrid reconstruction rather than the `p2a_shift` target volume; v0.7 rescored against `p2a_shift` confirms `r = 0.9876` post-pruning fidelity. Volumetric PSNR measures density-field approximation, separate from perceived AO shading clarity, and pruned flecks are defined by low local coherence/amplitude rather than independent biological labels.*

### 4.2 Tier 2: Ab-Initio Cellular Tomogram Reconstruction from Raw 2D Tilts (`15.68 Å/px`)

On `CZI 10301 lam1_pos4` (`512×512 @ 15.68 Å/px`, `31` training tilts, `4` training-excluded validation tilts `[2, 11, 23, 32]`), Figure 2 displays mitochondrial XY and lamella XZ cross-sections and Table 3 reports the complete quantitative matrix including composite `gate_score` values across *both* the voxel initialization `H1c` and all four final 3DGS splat variants.

![Phase 2 Ab-Initio Raw 2D-Tilt Reconstruction: Mito XY & Lamella XZ Contact Sheet](figures/ab_results_sheet_512_phase2.png)

*Figure 2: Comparison of 31-tilt cellular reconstructions on `CZI 10301 lam1_pos4` (`15.68 Å/px`) across mitochondrial XY and missing-wedge XZ views, showing reduced Z-axis elongation (`Ribo Z/X = 0.91` vs. `0.67` WBP) and higher membrane CNR (`+1.87` vs. `+1.81`) in top 3DGS variant `Phase2_p2a_shift`.*

### Table 3: Tier 2 Validation Matrix (`CZI 10301`, `31` Training Tilts, `4` Training-Excluded Validation Tilts)

| Method | `FRC mid` | `FRC hi` | `FRC ult` | `Mem AUC` | `Mem CNR` | `ATP Box+` | `Ribo Box Contrast (8/8)` | `Ribo Z/X` | Composite `gate_score` & Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Reference: Official 35-Tilt WBP + G(1.2)* | *0.8714* | *0.7493* | *0.5300* | ***0.8946*** | *+1.814* | *46.5%* | *+0.407 (8/8)* | *0.67* | Upper WBP reference (all 35 tilts; highest Mem AUC) |
| 31-Tilt WBP (raw, slab-masked) | 0.5126 | 0.1695 | 0.0898 | 0.7429 | +0.872 | 43.9% | +0.153 (7/8) | 0.69 | Raw baseline |
| 31-Tilt WBP + Gauss(1.25) | 0.5212 | 0.1493 | 0.0711 | 0.8749 | +1.574 | 44.5% | +0.346 (6/8) | 0.79 | Filtered baseline (`4.578`) |
| v0.6 Hybrid 200k → 2D-Tilt (+CTF) | 0.5589 | 0.2007 | 0.0652 | 0.8499 | +1.467 | 51.0% | +0.617 (7/8) | 0.78 | Prior 3DGS best (`4.804`) |
| **H1a:** 31t Even/Odd 3D Wiener (`FSC = 85.1 Å`) | 0.523 | 0.157 | 0.090 | **0.891** | +1.68 | 43.9% | +0.395 (6/8) | 0.83 | Voxel init component |
| **H1b:** 31t Even↔Odd CryoCARE Tilt-to-Tilt | 0.551 | **0.263** | **0.116** | 0.811 | +1.46 | **55.2%** | +0.519 (8/8) | 0.93 | Voxel init component |
| **H1c:** Fused Even/Odd Wiener + CryoCARE | 0.5491 | **0.2536** | **0.1151** | **0.8795** | +1.757 | 48.2% | +0.501 (8/8) | 0.86 | **Highest overall score (`5.058`)**; voxel init |
| **H2:** 5-Slab Z-Beam 3D-CTF (`±` sign) | 0.549 | 0.195 | 0.063 | — | — | — | — | — | **Omitted** (`±0.0002` opposing) |
| **P2A:** H1c Init + k-NN Bilayer + Charbonnier | **0.5705** | 0.1927 | 0.0500 | 0.8732 | **+1.878** | 43.1% | +0.634 (8/8) | 0.91 | Splat variant (`4.936`) |
| **P2A+H3 (`p2a_shift`):** + Per-Tilt Shift/Gain | **0.5696** | 0.1933 | 0.0515 | 0.8744 | **+1.868** | 44.2% | **+0.652 (8/8)** | **0.91** | **Top 3DGS splat variant (`4.955`)** |
| **P2B (`p2b_joint`):** + 3D Even/Odd Amp Anchor | 0.5699 | 0.1935 | 0.0515 | 0.8743 | +1.880 | 43.7% | +0.645 (8/8) | 0.90 | Splat variant (`4.948`) |
| **P2C (`p2c_sharp`):** Sheet-Only Lap + 0.41 Passband | 0.5651 | 0.1855 | 0.0654 | 0.8737 | +1.849 | 42.8% | +0.645 (8/8) | **0.95** | Splat variant (`4.948`) |

> [!NOTE]
> **Critical Tier 2 Metric Qualifications:** Three important distinctions emerge from auditing `run_tilt_512_phase2.py`: (1) Under the script's composite `gate_score`, the voxel initialization **`H1c` scores `5.058`** ahead of the top-ranked final 3DGS splat variant **`p2a_shift` (`4.955`)**, because `H1c` retains higher high-band `FRC_hi` (`0.2536` vs. `0.1933`), whereas `p2a_shift` improves mid-band `FRC_mid` (`0.549 → 0.570`), membrane contrast (`CNR +1.76 → +1.87`, exceeding official 35-tilt WBP's `+1.81` while official WBP retains higher membrane AUC `0.895` vs. `0.874`), and ribosome Z/X isotropy (`0.91`); (2) `"8/8"` ribosome box contrast measures whether each of the `8` evaluable annotated ribosome centers in the crop is brighter than its surrounding box—it is a local contrast check at known coordinates rather than a blind particle detector and supplies no false-positive rate; and (3) `H2` (5-slab Z-beam 3D-CTF) was cleanly omitted at `15.68 Å/px` (`±0.0002` opposing shifts) because a `±100 nm` slab defocus gradient shifts the first CTF zero by `< 1.5 Å`, unresolvable at `31.4 Å` Nyquist.

### 4.3 Tier 3: Lane A — *In-Situ* Eukaryotic Sub-Tilt Averaging (`CZI 10301`, `3.92 Å/px`)

To push past `30 Å` tomographic resolution inside `CZI 10301 lam1_pos4`, we streamed full Level-1 2D tilt frames (`35 × 2048 × 2048 @ 3.92 Å/px`, Nyquist `7.84 Å`, cubic-spline IMOD alignment verified at `smooth_r = 0.99837` vs. the 512 stack). Before analyzing experimental particles, we ran a standalone synthetic asymmetric 3D phantom roundtrip (`scripts/diagnose_sta_physics.py`), recovering Pearson **`r = 0.99457`** and **`FSC 0.143 = FSC 0.5 = 7.84 Å`** (exact Nyquist, independently reproduced), verifying the Central Slice + 3D-CTF + Fourier shift kernel.

#### Five Diagnostic Observations Driving the `45.5 Å → 15.3 Å` Improvement
When our naive v1 Mini-M prototype stalled at `45.5 Å` (ribosome) and `30.1 Å` (ATP synthase), systematic diagnostics identified five actionable bottlenecks:

1. **Class-Specific `−70.6 Å` (`−4.50 vox`) X-Coordinate Offset + PyTom Quantization in `cytosolic_ribosome`:** Cross-correlating particle subvolumes against the tomogram and `atp_synthase` coordinate frame revealed a class-specific `−4.50` `scale1`-voxel (`−70.6 Å` / `−18 px` at L1) X-coordinate discrepancy in the deposited `cytosolic_ribosome` picks relative to the tomogram / `atp_synthase` frame (exact upstream origin pending independent coordinate-transform or depositor confirmation), compounded by a coarse `15°–30°` PyTom [28] angular grid. Applying the `+4.50 vox` X-offset jumped unrefined baseline FSC from `45.6 Å → 29.2 Å` (`FSC 0.5: 141.8 Å → 37.4 Å`).
2. **High-Tilt Defocus Discrepancies & Per-Target CTF Selection:** Direct 2D periodograms of our L1 tilts exhibited experimental Thon rings out to `10 Å` (`r = +0.772` in `20–10 Å`), revealing mean defocus differences up to `12,015 Å` relative to deposited `ctfphaseflip_ctffind4.txt` on high tilts (`+26°..+59°`, `r_meta = −0.040`) and recovering a smooth defocus ramp (`32,000 → 37,500 Å`) with `~+30°` astigmatism (`fit_thon_rings_l1.py`). Gated strictly by half-map FSC, the final v3 **80S ribosome** selected our 2D Thon fit (`ThonFit35`), whereas the final v3 **ATP synthase** selected the deposited `CTFFIND4` table.
3. **`12.7 Å` RMS Residual Per-Tilt Particle Motion:** While portal IMOD `.xf` translations vary by tilt, its in-plane rotation matrix is constant across all `35` tilts, leaving **`±4.3 px` (`±17 Å`)** of smooth residual per-tilt particle displacement (`dx_rms = 8.7 Å`, `dy_rms = 9.2 Å`; attributing this residual specifically to beam-induced drift versus stage/alignment error requires independent physical measurement). Independent half-set M-style 2D affine tilt warps (`6` params/tilt) plus incremental rigid 3D shifts collapsed this residual motion.
4. **CTF Delocalization Clipping & Flat Wiener Over-Damping:** Expanding from `box = 96 px` (`376 Å`, clipping `~15 px` CTF fringes around the `280 Å` ribosome) to `box = 112 px` (`439 Å`) and introducing shell-adaptive $\tau(k)$ restored high-frequency shells.
5. **Empirical `C2-Z` Dimer Symmetry Detection on ATP Synthase:** Cross-correlating independent Half-A and Half-B maps empirically detected **`C2-Z`** twofold dimer symmetry centered at `(dx = 0, dy = 0)` (`Half-A vs. rot180_Z(Half-B) = +0.2156` vs. `+0.2117` identity; `X/Y ≈ +0.015`). Enforcing `C2-Z` strictly inside each half-set doubled effective ASUs (`804 → 1,608`) and increased broadband FSC area by `+0.0443`.

![Lane A In-Situ Sub-Tilt Averaging Comparison Sheet on CZI 10301](figures/lane_a_insitu_sta_comparison_sheet.png)

*Figure 3: Pure-PyTorch Mini-M `v3` in-situ reconstructions on `CZI 10301 lam1_pos4` (`3.92 Å/px`). Top row: 80S cytosolic ribosome (`15.27 Å` Chen / `19.13 Å` 1st & `15.88 Å` 3rd-lobe spherical) compared against globally docked human `4UG0` (`r = +0.826`, `Map-to-Model FSC 0.143 = 18.32 Å`) with five coherent Thon-ring lobes tracked to `12.5 Å`. Bottom row: mitochondrial F1Fo ATP synthase V-dimer (`24.87 Å` 1st crossing / `19.98 Å` 2nd Thon-lobe crossing Chen) sitting atop its curved crista lipid bilayer.*

### Table 4: Tier 3 Verified Half-Map Results (`CZI 10301 lam1_pos4`, `3.92 Å/px`, Nyquist `7.84 Å`)

| Macromolecular Complex | Particles (`Sym` / `ASUs`, CTF Used) | Naive v1 STA | **v3 Spherical FSC `0.143` (1st / Later Lobe)** | **v3 Chen Envelope FSC `0.143` (1st / Later Lobe)** | **Chen FSC `0.5`** | External Atomic Comparison |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **80S Cytosolic Ribosome** | `452` (`C1` / `452`, `ThonFit35`) | `45.5 Å` | `19.13 Å` / **`15.88 Å`** (3rd lobe) | **`15.27 Å`** / — | **`20.30 Å`** | **`4UG0.cif`**: `original r = +0.8255` (`FSC 0.143 = 18.32 Å`, `FSC 0.5 = 28.96 Å`) vs. `mirror_Z r = +0.6677` (`FSC 0.143 = 64.6 Å`) |
| **Mitochondrial F1Fo ATP Synthase V-Dimer** | `804` (`C2-Z` / `1,608`, `CTFFIND4`) | `30.1 Å` | **`26.22 Å`** / **`20.14 Å`** (2nd lobe) | **`24.87 Å`** / **`19.98 Å`** (2nd lobe) | **`26.56 Å`** | Empirical half-set `C2-Z` (`+0.2156` vs. `+0.2117` identity); mammalian bovine monomer `6ZPO` fits poorly (`r = +0.563`, `FSC 0.143 = 78.46 Å` — reflecting chlorophycean Type-II algal dimer divergence [29])* |

*Note (ATP chirality check): An earlier shortcut in `validate_and_render_sta.py` skipped the `mirror_Z` branch when `make_c2_dimer=True`, returning the original-hand score twice in `atomic_validation_summary.json`; this bug has been corrected in the repository so both chiralities are evaluated explicitly.*

Two physical features stand out: (i) because all `35` tilts share `~3.45 µm` defocus (CTF zeros at `26.2`, `18.5`, `15.1`, and `13.1 Å`), the 80S ribosome half-map FSC and external `4UG0` Map-to-Model FSC both track **five consecutive coherent Thon lobes** (`31.4 → 23.1 → 16.9 → 14.2 → 12.5 Å`), and (ii) for ATP synthase, the Chen-corrected curve first crosses `0.143` at **`24.87 Å`** before rebounding cleanly through the second Thon lobe to **`19.98 Å`**—both crossings are reported explicitly so readers see the exact Thon-modulated resolution profile.

### 4.4 Tier 4: Sub-5 Å Local Sub-Tilt Refinement of the *In-Situ* PP7 Viral Capsid (`CZI 10455`, `1.500 Å/px`)

To test whether our pure-PyTorch Mini-M solver achieves true **sub-5 Å resolution** on a high-resolution cellular benchmark, we evaluated a single tilt series from the CZI *In-Situ* Characterization Standard (`CZI 10455 / 25aug25a_Position_101`, *E. coli* expressing *Pseudomonas* phage PP7 VLPs [18], raw unwarped Falcon 4i `31 × 4096 × 4096 @ 1.500 Å/px`, Nyquist `3.00 Å`, `Ann 101`: `N = 693 × I1 = 41,580` ASUs, `10,264` valid projected patches across the `15` lowest-dose tilts `−21°..+21°` / `1.9–56 e⁻/Å²`). Ali et al. (2026) [18] reported `3.8 Å` from two plunge-frozen tomograms of this PP7 standard, establishing a strong physical benchmark for a single-series `4.4–4.5 Å` reconstruction.

#### Primary Engineering Result, Negative Controls, and Explicit Three-Mask Audit
The central engineering validation is shown in **Table 5** and **Table 6**: on the exact same `15` raw tilt images, verified CTF, and `I1` Fourier symmetry, our four-round local pure-PyTorch Mini-M refinement (`549.3 s` = `9 min 12 s` reported L0 stage time on `6` Apple Silicon CPU threads after preprocessing) improves soft hollow capsid-shell `FSC 0.143` from **`6.90 Å`** (`FSC(4.68 Å) = +0.023`, deposited `Ann 101` poses with zero shifts, defocus offsets, or particle weights) to **`4.50 Å`** (`FSC(4.68 Å) = +0.172`). Shuffling the final orientations among particles strictly within each half-set—preserving the exact orientation distribution and every other fitted parameter while breaking particle-to-image correspondence—collapses capsid-shell `FSC 0.143` to **`20.50 Å`** (`FSC(4.68 Å) = −0.026`).

### Table 5: Tier 4 Controlled Replay & Explicit Three-Mask Half-Map FSC Audit (`CZI 10455 / Position_101`, `15` Tilts)

| Experimental Condition / Mask Tier | Mask Definition | First `FSC 0.143` Crossing | Final `>0.143` Lobe | `FSC 0.5` Crossing | `FSC` at `4.68 Å` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Control A: Deposited `Ann 101` poses** (zero shifts/offsets/weights) | Soft hollow capsid shell (`r ∈ [88, 161] Å`) | `6.90 Å` | — | — | `+0.023` |
| **Control B: Shuffled final orientations** (within each half-set) | Soft hollow capsid shell (`r ∈ [88, 161] Å`) | `20.50 Å` | — | — | `−0.026` |
| **Published Final — Whole Box (Truly Unmasked)** | **No real-space mask (`256³` full box)** | **`6.34 Å`** | **`4.56 Å`** | **`8.35 Å`** | `+0.120` |
| **Published Final — Capsid-Shell Masked** | Soft hollow capsid shell (`r ∈ [88, 161] Å`) | **`4.501 Å`** | — | **`7.921 Å`** | **`+0.172`** |
| **Published Final — Chen-Corrected Protein Envelope** | Phase-randomization-corrected envelope [27] | **`4.435 Å`** | — | **`7.729 Å`** | **`+0.274`** |

![Sub-5 Å In-Situ PP7 Viral Capsid Reconstruction & Close-Up](figures/sub5_pp7_capsid_comparison_sheet.png)

*Figure 4: Pure-PyTorch Mini-M sub-5 Å in-situ reconstruction of the `T = 3` PP7 viral capsid inside intact E. coli (`CZI 10455`, `1.500 Å/px`). Row 1: Whole-capsid ChimeraX AO surface (`4.435 Å` Chen / `4.501 Å` capsid-shell masked / `6.34 Å` first & `4.56 Å` final whole-box unmasked) alongside external crystal structure `1DWN` and half-map + map–model FSC curves highlighting reproducible signal in the `4.7 Å` spatial-frequency band. Row 2: `105 Å` capsomer dimer close-up (trilinear ChimeraX AO) alongside `1DWN`.*

### Table 6: Tier 4 Step-by-Step Local Refinement Trajectory (`CZI 10455 / Position_101`, `Ann 101`, `N = 693`)

| Stage | Pixel Grid (Nyquist) | Capsid-Shell `FSC 0.143` | `FSC 0.5` | `hi-FSC (9–4 Å)` | Key Physical Upgrade |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Raw `bin2` `C1` baseline | `3.00 Å` (`6.00 Å`) | `24.59 Å` | — | — | Exact raw Falcon 4i extraction + AreTomo3 16-patch `.aln` (`+13–17%` tilted SNR) |
| 2. Real-space `I1` post-division (`bin2_verified_geom.json`) | `3.00 Å` (`6.00 Å`) | `10.80 Å` | — | — | Exposed `85%` `C1` missing-cone dilution from single-ASU orientation distribution |
| 3. Pre-division Klein-4 Fourier `I1` + `z_sign = −1` (`bin2` ablation*) | `3.00 Å` (`6.00 Å`) | `7.32 Å` | — | — | Eliminated missing-cone dilution; confirmed AreTomo3 `dfHand = −1` |
| 4. + Raw-Detector 2D Thon Fit (`15–3.6 Å`, `bin2` ablation*) | `3.00 Å` (`6.00 Å`) | `6.45 Å` | — | — | Caught `~+450 Å` early-tilt defocus bias; approached `6.00 Å` Nyquist |
| 5. Full `L0` baseline (`zero_shifts` / `bin2_shifts`) | `1.50 Å` (`3.00 Å`) | `6.90 Å` / `6.37 Å` | `7.97 Å` | `+0.1783` | Warm-start on raw unwarped `4096²` frames (`15` central tilts, `1.9–56 e⁻/Å²`) |
| 6. **L0 Mini-M Round 1** (2D warp + 3D shift) | `1.50 Å` (`3.00 Å`) | `5.19 Å` | `7.93 Å` | `+0.2784` | Collapsed residual motion down to `0.18 Å` (`hi: +0.178 → +0.278`) |
| 7. **L0 Mini-M Round 2** (Tilt + particle defocus) | `1.50 Å` (`3.00 Å`) | `5.08 Å` | `7.91 Å` | `+0.3054` | Per-particle defocus (`p_df RMS = 101 Å`) drove `fsc(4.5 Å) = +0.163` |
| 8. **L0 Mini-M Round 3** (`±0.60°` SO(3)) | `1.50 Å` (`3.00 Å`) | `5.08 Å` | `7.89 Å` | **`+0.3208`** | Tightened orientational coherence (`fsc(4.5 Å) = +0.173`) |
| 9. **L0 Mini-M Round 4** (`±0.25°` SO(3) + weights) | `1.50 Å` (`3.00 Å`) | **`4.501 Å` Shell / `4.435 Å` Chen** | **`7.92 Å` / `7.73 Å`** | `+0.3177` | Final refined map (`9m 12s` L0 stage CPU); whole-box unmasked `6.34 / 4.56 Å` |

*Note (bin2 ablations): Committed `bin2_verified_geom.json` records Stage 2 (`10.798 Å` CTFFIND); Stages 3–4 were interactive `bin2` ablations prior to the committed full-L0 `run_sub5_pp7_l0.py` run.*

#### High-Resolution `4.7 Å` Signal Band & Symmetry-Only External Crystal Validation (`1DWN`)
Across `4.99–4.27 Å` (Table 7), both capsid-shell and Chen-corrected half-map FSCs rise into a pronounced peak centered at `4.74–4.57 Å` (`+0.274` Chen at `4.68 Å`, `+0.182` Shell at `4.57 Å`, `+0.159` whole-box unmasked at `4.57 Å`) before plunging cleanly to zero at `4.27 Å` (`+0.003` Shell, `−0.007` whole-box). While FSC demonstrates reproducible signal in the `4.7 Å` spatial-frequency band characteristic of `β`-sheet inter-strand spacing, assigning specific `β`-strands or `α`-helices definitively requires local inspection of independent half-map densities overlaid with a registered atomic backbone, explicit contour level, and scale bar.

### Table 7: High-Resolution Shell-by-Shell Half-Map FSC Profile (`pp7_l0_ann101_I1`, `4.99–4.27 Å`)

| Spatial Frequency (`Å⁻¹`) | Resolution (`Å`) | Whole-Box Unmasked FSC | Capsid-Shell Masked FSC | Chen-Corrected Envelope FSC | Interpretation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.2005` | `4.99 Å` | `+0.0461` | `0.1457` | `0.1961` | Entry into sub-5 Å spatial-frequency band |
| `0.2109` | **`4.74 Å`** | `+0.1365` | **`0.1812`** | **`0.2682`** | **`4.7 Å` frequency-band rebound** |
| `0.2135` | **`4.68 Å`** | `+0.1197` | `0.1720` | **`0.2742`** | **Peak Chen FSC (`+0.274`)** |
| `0.2162` | `4.63 Å` | `+0.1277` | `0.1697` | `0.2423` | Sustained sub-5 Å coherence |
| `0.2188` | **`4.57 Å`** | **`+0.1586`** | **`0.1824`** | `0.2030` | **Peak Shell (`+0.182`) & whole-box (`+0.159`)** |
| `0.2214` | `4.52 Å` | `+0.1001` | `0.1633` | `0.1888` | Above `0.143` (Shell crossing `4.501 Å`) |
| `0.2240` | `4.47 Å` | `+0.1063` | `0.1002` | `0.1584` | Above Chen `0.143` (Chen crossing `4.435 Å`) |
| `0.2266` | `4.41 Å` | `+0.0632` | `0.0986` | `0.1324` | Clean falloff beyond `4.435 Å` |
| `0.2344` | `4.27 Å` | `−0.0067` | **`0.0032`** | `0.0151` | Clean noise baseline (zero overfitting) |

To validate against an external ground truth **without any density-based orientation or translation fitting**, registering the 180-chain X-ray crystal assembly `1DWN-assembly1.cif` [21] to the reconstruction frame using *strictly its published icosahedral symmetry operators* and comparing against the **unsharpened** half-maps and mean map yields decisive, independent confirmation (Table 8): both Half-A (`4.49 Å`) and Half-B (`4.60 Å`) separately favor the original right-handed chirality, the unsharpened mean map reaches **`4.48 Å` at `FSC 0.143`** (`FSC(4.68 Å) = +0.224`) and **`8.60 Å` at conventional map–model `FSC 0.5`** (vs. `25.89 Å` / `27.03 Å` inverted hand). Reporting both `0.143` and `0.5`—and avoiding over-precise claims of `0.01 Å` agreement when Fourier shell spacing near `4.5 Å` is `~0.053 Å`—reflects rigorous cryo-EM map–model validation practice [1].

### Table 8: External `1DWN` Crystal Validation Without Density Fitting (Unsharpened PP7 Maps, Radial Shell)

| Unsharpened PP7 Density vs. Symmetry-Registered `1DWN` | Map–Model `FSC 0.143` | Conventional Map–Model `FSC 0.5` | `FSC` at `4.68 Å` |
| :--- | :---: | :---: | :---: |
| **Half-A, original hand** | **`4.49 Å`** | `8.62 Å` | `+0.179` |
| **Half-B, original hand** | **`4.60 Å`** | `8.68 Å` | `+0.168` |
| **Mean map, original hand** | **`4.48 Å`** | **`8.60 Å`** | **`+0.224`** |
| **Mean map, inverted hand (`mirror_Z`)** | `25.89 Å` | `27.03 Å` | `+0.099` |

*(Global docked validation on the FSC-filtered display map similarly yielded `4.51 Å` at `FSC 0.143`, `8.65 Å` at `FSC 0.5`, `r = +0.5127` vs. `25.89 Å` / `r = +0.3060` mirrored.)*

### 4.5 Cross-Tier Synthesis

### Table 9: Unified Summary Across All Four Experimental Tiers

| Tier | Target & Dataset | Pixel Size (Nyquist) | Symmetry & ASUs | Local Solver Scope & Reported Timing | Headline Verified Metrics | Key Bottleneck Addressed |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **Tier 1** | Whole-cell & lysate splats (`10301`, `10440`, `rawtilt`) | `15.68 Å/vox` | `55k–64k` splats (`96 B` payload) | Pure-PyTorch fitter + Unity 6 HLSL | Post-pruning gain **`+3.50` to `+8.69 dB` raw** vs. v0.6 (`r = 0.982–0.988`) | Volumetric AO + coherence payload; morphological fleck pruning |
| **Tier 2** | Cellular lamella 2D tilts (`CZI 10301`) | `15.68 Å/px` (`31.4 Å`) | Whole slab (`31` train / `4` val) | Pure-PyTorch 3DGS + CryoCARE | `H1c` init `5.058`; top 3DGS **`p2a_shift` `4.955`** (`Mem CNR +1.87`, `Ribo Z/X 0.91`) | Tilt-to-tilt CryoCARE+Wiener init; k-NN bilayer prior; omitted `H2` |
| **Tier 3** | *In-situ* 80S ribosome & ATP synthase (`CZI 10301`) | `3.92 Å/px` (`7.84 Å`) | `C1 (452)` & `C2-Z (1,608)` | Pure-PyTorch Mini-M (portal IMOD + picks) | **80S:** `15.27 Å` (`4UG0 18.3 Å`); **ATP:** `24.87 Å` 1st / `19.98 Å` 2nd lobe | Class-specific `−70.6 Å` X-offset, CTF mismatches, `±17 Å` residual motion |
| **Tier 4** | *In-situ* PP7 viral capsid (`CZI 10455`) | `1.50 Å/px` (`3.00 Å`) | `I1` (`693 × 60 = 41,580`) | Pure-PyTorch Mini-M (portal AreTomo3 + `Ann 101`; **`9m 12s`** L0 stage CPU) | **`6.90 → 4.501 Å`** Shell (`4.435 Å` Chen; `6.34 / 4.56 Å` whole-box; **`4.48 Å / 8.60 Å`** vs. `1DWN`; `20.50 Å` shuffled) | Raw Falcon 4i + AreTomo3 16-patch + **Klein-4 (`V_4 < I_1`) Fourier sym** + `+450 Å` Thon fix |

---

## 5. Discussion

### 5.1 Inspectable First-Principles Solvers vs. End-to-End Pipeline Independence

Our four-tier study—and the rigorous independent computational review that replayed our Tier 3 and Tier 4 checkpoints—clarifies exactly what a custom pure-PyTorch sub-tilt solver achieves today and where further rigor is required:

1. **Inspectable Physics Code Exposes Upstream Calibration Discrepancies:** Writing every coordinate transform, Thon-ring periodogram, Fourier slice operator, and symmetry coset explicitly in PyTorch turned silent metadata issues into measurable signals—uncovering the `−70.6 Å` class-specific ribosome X-offset and `12,015 Å` high-tilt CTFFIND4 discrepancies on `CZI 10301`, the `85%` C1 missing-cone dilution from single-ASU canonicalization, and the `~+450 Å` early-tilt defocus bias on `CZI 10455`.
2. **Custom Local Sub-Tilt Refinement Delivers Genuine Sub-5 Å Signal:** Replaying our Tier 4 checkpoints from public tilt images independently confirmed that local sub-tilt refinement improves PP7 capsid-shell `FSC 0.143` from `6.90 Å` to `4.501 Å` (`4.435 Å` Chen-corrected envelope; `6.34 Å` first / `4.56 Å` final whole-box unmasked), collapses to `20.50 Å` under within-half orientation shuffling, and agrees with symmetry-registered external crystal `1DWN` (`4.48 Å` at `FSC 0.143`, `8.60 Å` at `FSC 0.5`, independently in both halves).
3. **Why "Without Local Executables" Differs from "End-to-End Independence":** Consuming portal-deposited `octopi`/`RELION 5.0` particle classifications and refined starting orientations (`0.25°` median angular change during local refinement) plus `AreTomo3` local alignments means our Tier 4 demonstration validates the **custom sub-tilt reconstruction and local refinement engine**, not an end-to-end replacement for particle picking, 2D/3D classification, or tilt-series alignment. Likewise, claiming autonomous discovery requires archiving complete agent execution logs, interventions, and wall-clock totals beyond the `9 min 12 s` reported L0 stage runtime.

### 5.2 Methodological Insights: Pre-Division Fourier Symmetry and Zero-Warp Extraction

Two numerical lessons from Tiers 3 and 4 generalize directly to modern differentiable cryo-ET solvers:

- **Pre-Division Fourier Symmetrization Eliminates Missing-Cone Dilution:** When upstream classification folds symmetric particles into one ASU triangle (`~15%` of the sphere for `I1`), dividing by $W_2(\mathbf{k}) + \tau$ before symmetrizing averages real high-frequency density against `85%` missing-cone emptiness (`10.80 Å` vs. `7.32 Å`). Pre-division accumulation factored across exact axis-flip subgroups ($V_4 < I_1$ via its `15` right cosets, verified to `2.5 × 10⁻⁷` relative error against a direct 60-operation sum) eliminates missing-cone dilution while cutting 3D trilinear resamplings fourfold.
- **Zero-Warp Raw-Detector Extraction Preserves Sub-5 Å Signal:** Cropping directly from raw unwarped `4096×4096` Falcon 4i frames (`L0`) and applying AreTomo3 16-patch coordinates plus exact Fourier phase shifts avoids real-space interpolation attenuation near Nyquist.

### 5.3 Honest Failure Analysis & Current Physical Limitations

- **Upstream Half-Set Provenance & Shared Detector Pixels (Tier 4):** Splitting half-sets by row parity *after* importing RELION-refined poses, using mutual half-set FSC to gate refinement steps, and having `99.2%` of valid PP7 projections share detector pixels within one `256`-pixel box width with an opposite-half neighbor mean that half-map FSC alone cannot certify full end-to-end statistical independence—making the orientation-shuffle control and symmetry-only external crystal test indispensable.
- **Single-Lamella Asymmetric Particle-Count Ceiling (Tier 3):** With `452` `C1` cytosolic ribosomes at `~3.45 µm` defocus and `3.92 Å/px`, electron-counting SNR drops below `0.143` past the fifth Thon lobe (`12.5 Å`). Breaking `< 8 Å` on eukaryotic ribosomes requires pooling thousands of `L0` (`1.96 Å/px`) particles across multiple lamellae spanning diverse defocus values.
- **Remaining Gap Between Single-Series `4.4–4.5 Å` and Multi-Tomogram `3.8 Å` (Tier 4):** Ali et al. (2026) achieved `3.8 Å` from two plunge-frozen tomograms [18]. Reaching `< 3.8 Å` in pure PyTorch requires: (i) multi-tomogram pooling (`> 150,000` ASUs), (ii) raw Falcon 4i movie frame motion tracking rather than motion-corrected tilt frames, (iii) continuous 2D/3D B-spline space-time deformation fields replacing `6`-parameter affine per-tilt warps, (iv) higher-order optical aberrations (axial coma, trefoil, anisotropic magnification) and Ewald-sphere curvature correction, and (v) GPU execution (`CUDA`/`MPS`).
- **Tier 2 Voxel vs. Splat Trade-Off & Evaluation Scope:** Under our composite score, the voxel initialization `H1c` (`5.058`) outscored the top 3DGS splat variant `p2a_shift` (`4.955`) due to `H1c`'s stronger high-band `FRC_hi`; official 35-tilt WBP retained higher membrane AUC (`0.8946` vs. `0.8744`); and our `8/8` ribosome check measured local contrast at annotated centers rather than blind particle detection.

### 5.4 Decisive Prospective Confirmation Experiment & Roadmap

To elevate this inspectable engineering demonstration into a rigorous prospective methods claim—and extend toward `< 3.5 Å` *in-situ* structural biology and multimodal spatial omics—the clearest next experiment is:

1. **Frozen-Settings Prospective Benchmark on a Previously Unused Tilt Series:** Freeze the code, masks, stopping rule, and frequency thresholds, and run on one previously unused `CZI 10455` tilt series. Record the exact source of upstream poses and either **preserve original Gold-Standard `_rlnRandomSubset` half-set assignments** from the start or determine orientations from a common low-pass reference with strictly independent half-set refinement (holding out selection decisions from the test FSC). Compare the exact same particle cohort head-to-head against a conventional pipeline (`RELION-5` / `Warp-M`), reporting: deposited-pose baseline, whole-box unmasked, shell-masked, Chen-corrected envelope, and map–model (`0.5` and `0.143`) FSCs, plus **local independent Half-A and Half-B densities around a preselected secondary-structure feature (`β`-strand pair or `α`-helix)** with registered backbone overlay, contour level, and scale bar, alongside publicly released unsharpened half-maps, exact masks, and checksums.
2. **Bridging *In-Situ* Structural Biology and Spatial Omics:** Embedding validated high-resolution *in-situ* density maps (`15.3 Å` 80S ribosomes, curved-crista ATP synthase dimers, `< 4.5 Å` PP7 capsids) back into `CryoSplat v0.7`'s real-time Sculpted AO cellular splat landscapes enables interactive multiscale atlases connecting macromolecular conformations and membrane geometry with spatial transcriptomics and proteomics neighborhoods.

---

## 6. Reproducibility & Code/Data Artifact Index

All code, verified metrics JSONs, lightweight alignment/CTF/annotation files, converged `.npz` checkpoints, and standalone tier reports are version-controlled at `github.com/barber5/auto-cryoet`.

### Tier 1 — CryoSplat v0.7 Sculpted AO Renderer & Pipeline
- **Pipeline & Analysis:** [vol2splat.py](../pipeline/vol2splat.py), [find_dark_matter.py](../pipeline/find_dark_matter.py), [medgemma_bridge.py](../pipeline/medgemma_bridge.py)
- **Unity GPU Shaders & Runtime:** [SplatSort.compute](../unity/Assets/CryoSplat/Shaders/SplatSort.compute), [CryoSplat.shader](../unity/Assets/CryoSplat/Shaders/CryoSplat.shader), [CryoSplatExplorer.cs](../unity/Assets/CryoSplat/Scripts/CryoSplatExplorer.cs)
- **Visual Verification Report:** [tier1_cryosplat_v07.md](../docs/reports/tier1_cryosplat_v07.md)

### Tier 2 — Phase 2 Ab-Initio Cellular 2D-Tilt Reconstruction (`CZI 10301`, `15.68 Å/px`)
- **Scripts:** [fetch_and_align_tilts.py](../experiments/tilt_ab/fetch_and_align_tilts.py), [probe_phase2_physics.py](../experiments/tilt_ab/probe_phase2_physics.py), [run_tilt_512_phase2.py](../experiments/tilt_ab/run_tilt_512_phase2.py), [export_rawtilt_to_cryosplat.py](../experiments/tilt_ab/export_rawtilt_to_cryosplat.py)
- **Metadata & Metrics:** [tiltseries_metadata.json](../experiments/tilt_ab/tiltseries_metadata.json), [ab_metrics_512_phase2.json](../experiments/tilt_ab/ab_metrics_512_phase2.json)

### Tier 3 — Lane A Eukaryotic Mini-M Sub-Tilt Averaging (`CZI 10301`, `3.92 Å/px`)
- **Scripts & Unit Test:** [diagnose_sta_physics.py](../scripts/diagnose_sta_physics.py) (runs synthetic Nyquist unit test standalone), [fetch_l1_tilts.py](../experiments/sta_l1/fetch_l1_tilts.py), [fit_thon_rings_l1.py](../experiments/sta_l1/fit_thon_rings_l1.py), [run_subtilt_sta_v2.py](../experiments/sta_l1/run_subtilt_sta_v2.py), [polish_v3_sta.py](../experiments/sta_l1/polish_v3_sta.py), [validate_and_render_sta.py](../experiments/sta_l1/validate_and_render_sta.py)
- **Metrics & Checkpoints:** [sta_l1_v3_cytosolic_ribosome_metrics.json](../experiments/sta_l1/sta_l1_v3_cytosolic_ribosome_metrics.json), [sta_l1_v3_atp_synthase_metrics.json](../experiments/sta_l1/sta_l1_v3_atp_synthase_metrics.json), [thon_fitted_ctf_35.json](../experiments/sta_l1/thon_fitted_ctf_35.json), [atomic_validation_summary.json](../experiments/sta_l1/atomic_validation_summary.json), [tier3_lane_a_insitu_sta.md](../docs/reports/tier3_lane_a_insitu_sta.md)

### Tier 4 — Sub-5 Å *In-Situ* PP7 Viral Capsid (`CZI 10455`, `1.500 Å/px`)
- **Scripts & Controls:** [fetch_l0_10455.py](../experiments/sta_sub5_pp7/fetch_l0_10455.py), [fit_2d_ctf_10455.py](../experiments/sta_sub5_pp7/fit_2d_ctf_10455.py), [icosahedral_sym.py](../experiments/sta_sub5_pp7/icosahedral_sym.py), [verify_geom_and_sym_bin2.py](../experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py), [run_sub5_pp7_l0.py](../experiments/sta_sub5_pp7/run_sub5_pp7_l0.py), [validate_and_render_sub5_pp7.py](../experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py), [run_validation_controls.py](../scripts/run_validation_controls.py)
- **Metrics & Checkpoints:** [pp7_l0_ann101_I1_metrics.json](../experiments/sta_sub5_pp7/pp7_l0_ann101_I1_metrics.json), [pp7_ann_101_meta.json](../experiments/sta_sub5_pp7/pp7_ann_101_meta.json), [verified_ctf_31.json](../experiments/sta_sub5_pp7/verified_ctf_31.json), [pp7_atomic_validation.json](../experiments/sta_sub5_pp7/pp7_atomic_validation.json), [tier4_sub5_pp7_capsid.md](../docs/reports/tier4_sub5_pp7_capsid.md)

---

## 7. References

1. **Rosenthal, P. B., & Henderson, R.** (2003). Optimal determination of particle orientation, absolute hand, and contrast loss in single-particle electron cryomicroscopy. *Journal of Molecular Biology*, 333(4), 721–745. [https://doi.org/10.1016/j.jmb.2003.07.013](https://doi.org/10.1016/j.jmb.2003.07.013)
2. **Scheres, S. H. W.** (2012). RELION: Implementation of a Bayesian approach to cryo-EM structure determination. *Journal of Structural Biology*, 180(3), 519–530. [https://doi.org/10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
3. **Mastronarde, D. N., & Held, S. R.** (2017). Automated tilt series alignment and tomographic reconstruction in IMOD. *Journal of Structural Biology*, 197(2), 102–113. [https://doi.org/10.1016/j.jsb.2016.07.011](https://doi.org/10.1016/j.jsb.2016.07.011)
4. **Khavnekar, S., Kelley, R., Waltz, F., Wietrzynski, W., Zhang, X., Obr, M., Tagiltsev, G., Beck, F., Wan, W., Briggs, J., Engel, B., Plitzko, J., & Kotecha, A.** (2023). *In situ* cryo-ET dataset of *Chlamydomonas reinhardtii* prepared using cryo-plasmaFIB milling. *Microscopy and Microanalysis*, 29(S1), 961–963 (EMPIAR-11756). [https://doi.org/10.1093/micmic/ozad067.480](https://doi.org/10.1093/micmic/ozad067.480) · Dataset: [https://doi.org/10.6019/EMPIAR-11756](https://doi.org/10.6019/EMPIAR-11756)
5. **Hagen, W. J. H., Wan, W., & Briggs, J. A. G.** (2017). Implementation of a cryo-electron tomography tilt-scheme optimized for high resolution subtomogram averaging. *Journal of Structural Biology*, 197(2), 191–198. [https://doi.org/10.1016/j.jsb.2016.06.007](https://doi.org/10.1016/j.jsb.2016.06.007)
6. **Grant, T., & Grigorieff, N.** (2015). Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6. *eLife*, 4, e06980. [https://doi.org/10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)
7. **Rohou, A., & Grigorieff, N.** (2015). CTFFIND4: Fast and accurate defocus estimation from electron micrographs. *Journal of Structural Biology*, 192(2), 216–221. [https://doi.org/10.1016/j.jsb.2015.08.008](https://doi.org/10.1016/j.jsb.2015.08.008)
8. **Turoňová, B., Schur, F. K. M., Wan, W., & Briggs, J. A. G.** (2017). Efficient 3D-CTF correction for cryo-electron tomography using NovaCTF improves subtomogram averaging resolution to 3.4 Å. *Journal of Structural Biology*, 199(3), 187–195. [https://doi.org/10.1016/j.jsb.2017.07.007](https://doi.org/10.1016/j.jsb.2017.07.007)
9. **Brilot, A. F., Chen, J. Z., Cheng, A., Pan, J., Harrison, S. C., Potter, C. S., Carragher, B., Henderson, R., & Grigorieff, N.** (2012). Beam-induced motion of vitrified specimen on holey carbon film. *Journal of Structural Biology*, 177(3), 630–637. [https://doi.org/10.1016/j.jsb.2012.02.003](https://doi.org/10.1016/j.jsb.2012.02.003)
10. **Tegunov, D., Xue, L., Dienemann, C., Cramer, P., & Mahamid, J.** (2021). Multi-particle cryo-EM refinement with M visualizes ribosome-antibiotic complex at 3.5 Å in cells. *Nature Methods*, 18(2), 186–193. [https://doi.org/10.1038/s41592-020-01054-7](https://doi.org/10.1038/s41592-020-01054-7)
11. **Tegunov, D., & Cramer, P.** (2019). Real-time cryo-electron microscopy data preprocessing with Warp. *Nature Methods*, 16(11), 1146–1152. [https://doi.org/10.1038/s41592-019-0580-y](https://doi.org/10.1038/s41592-019-0580-y)
12. **Burt, A., Toader, B., Warshamanage, R., von Kügelgen, A., Pyle, E., Zivanov, J., Kimanius, D., Bharat, T. A. M., & Scheres, S. H. W.** (2024). An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio*, 14(11), 1788–1804. [https://doi.org/10.1002/2211-5463.13873](https://doi.org/10.1002/2211-5463.13873)
13. **Ligo Biosciences & OpenAI** (2026). *CryoAnalysisBench: Reconstructing Molecular Structures with AI (GPT-6.2 Astra)*. Technical Paper: [https://papers.ligo.bio/cryoanalysisbench](https://papers.ligo.bio/cryoanalysisbench) · Leaderboard: [https://leaderboards.ligo.bio](https://leaderboards.ligo.bio)
14. **OpenAI & Ligo Biosciences** (2026). *Reconstructing molecular structures with AI*. Research Blog: [https://openai.com/index/reconstructing-molecular-structures-with-ai/](https://openai.com/index/reconstructing-molecular-structures-with-ai/)
15. **Scheres, S. H. W., & Chen, S.** (2012). Prevention of overfitting in cryo-EM structure determination. *Nature Methods*, 9(9), 853–854. [https://doi.org/10.1038/nmeth.2115](https://doi.org/10.1038/nmeth.2115)
16. **Ermel, U. H., Cheng, A., Ni, J. X., et al.** (2024). A data portal for providing standardized annotations for cryo-electron tomography. *Nature Methods*, 21, 2200–2202. [https://doi.org/10.1038/s41592-024-02495-3](https://doi.org/10.1038/s41592-024-02495-3) · Portal: [https://cryoetdataportal.czscience.com](https://cryoetdataportal.czscience.com)
17. **CZI CryoET Data Portal — Dataset `10301`** (*Chlamydomonas reinhardtii* cryo-plasmaFIB lamellae, `EMPIAR-11756`). [https://cryoetdataportal.czscience.com/datasets/10301](https://cryoetdataportal.czscience.com/datasets/10301)
18. **Ali, M., Hutchings, J., Dutta, T., Jean, N., Greenan, G., Montabana, E. A., Schwartz, J., Finn, M. G., Haury, M., Agard, D. A., Carragher, B., Kopylov, M., & Paraan, M.** (2026). Characterization Standard for In-situ Cryo-electron Tomography. *bioRxiv* / *PMC13228412*. [https://doi.org/10.64898/2026.05.20.726049](https://doi.org/10.64898/2026.05.20.726049) · PMC: [https://pmc.ncbi.nlm.nih.gov/articles/PMC13228412/](https://pmc.ncbi.nlm.nih.gov/articles/PMC13228412/) · Portal Dataset `10455` (`CZCDP-10336`): [https://cryoetdataportal.czscience.com/datasets/10455](https://cryoetdataportal.czscience.com/datasets/10455)
19. **Khatter, H., Myasnikov, A. G., Natchiar, S. K., & Klaholz, B. P.** (2015). Structure of the human 80S ribosome (PDB `4UG0`). *Nature*, 520, 640–645. [https://doi.org/10.1038/nature14427](https://doi.org/10.1038/nature14427)
20. **Spikes, T. E., Montgomery, M. G., & Walker, J. E.** (2020). Structure of the dimeric ATP synthase from bovine mitochondria (PDB `6ZPO`). *Proceedings of the National Academy of Sciences (PNAS)*, 117(38), 23519–23526. [https://doi.org/10.1073/pnas.2013998117](https://doi.org/10.1073/pnas.2013998117)
21. **Tars, K., Fridborg, K., Bundule, M., & Liljas, L.** (2000). The three-dimensional structure of bacteriophage PP7 from *Pseudomonas aeruginosa* at 3.7 Å resolution (PDB `1DWN`). *Virology*, 272(2), 331–337. [https://doi.org/10.1006/viro.2000.0373](https://doi.org/10.1006/viro.2000.0373)
22. **Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G.** (2023). 3D Gaussian Splatting for real-time radiance field rendering. *ACM Transactions on Graphics (SIGGRAPH)*, 42(4), 1–14. [https://doi.org/10.1145/3592433](https://doi.org/10.1145/3592433)
23. **Pettersen, E. F., Goddard, T. D., Huang, C. C., Meng, E. C., Couch, G. S., Croll, T. I., Morris, J. H., & Ferrin, T. E.** (2021). UCSF ChimeraX: Structure visualization for researchers, educators, and developers. *Protein Science*, 30(1), 70–82. [https://doi.org/10.1002/pro.3943](https://doi.org/10.1002/pro.3943)
24. **Buchholz, T.-O., Jordan, M., Pigino, G., & Jug, F.** (2019). Cryo-CARE: Content-aware image restoration for cryo-transmission electron microscopy data. *IEEE 16th International Symposium on Biomedical Imaging (ISBI)*, 502–506. [https://doi.org/10.1109/ISBI.2019.8759519](https://doi.org/10.1109/ISBI.2019.8759519)
25. **Zheng, S., Wolff, G., Greenan, G., Chen, Z., Faas, F. G. A., Bárcena, M., Koster, A. J., Cheng, Y., & Agard, D. A.** (2022). AreTomo: An integrated software package for automated marker-free, motion-corrected cryo-electron tomographic alignment and reconstruction. *Journal of Structural Biology: X*, 6, 100068. [https://doi.org/10.1016/j.yjsbx.2022.100068](https://doi.org/10.1016/j.yjsbx.2022.100068)
26. **Heymann, J. B., Chagoyen, M., & Belnap, D. M.** (2005). Common conventions for interchange and archiving of three-dimensional electron microscopy information in structural biology. *Journal of Structural Biology*, 151(2), 196–207. [https://doi.org/10.1016/j.jsb.2005.06.001](https://doi.org/10.1016/j.jsb.2005.06.001)
27. **Chen, S., McMullan, G., Faruqi, A. R., Murshudov, G. N., Short, J. M., Scheres, S. H. W., & Henderson, R.** (2013). High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single particle electron cryomicroscopy. *Ultramicroscopy*, 135, 24–35. [https://doi.org/10.1016/j.ultramic.2013.06.004](https://doi.org/10.1016/j.ultramic.2013.06.004)
28. **Hrabe, T., Chen, Y., Pfeffer, S., Kuhn Cuellar, L., Mangold, A.-V., & Förster, F.** (2012). PyTom: A Python-based framework for structure identification in electron cryotomography. *Journal of Structural Biology*, 178(2), 177–188. [https://doi.org/10.1016/j.jsb.2011.12.003](https://doi.org/10.1016/j.jsb.2011.12.003)
29. **Murphy, B. J., Klusch, N., Langer, J., Mills, D. J., Yildiz, Ö., & Kühlbrandt, W.** (2019). Rotary substates of mitochondrial ATP synthase reveal the basis of flexible F1–Fo coupling. *Science*, 364(6446), eaaw9128. [https://doi.org/10.1126/science.aaw9128](https://doi.org/10.1126/science.aaw9128)
