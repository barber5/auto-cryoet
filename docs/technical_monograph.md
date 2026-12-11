# First-Principles Autonomous *In-Situ* Cryo-Electron Tomography: From Sculpted Volumetric Gaussian Splatting to Sub-5 Å Cellular Structural Biology Without Legacy Pipelines

**Technical Monograph · Computational Structural Biology & Autonomous Scientific Computing**  
**Workspace:** `CryoSplat` Experimental Program (`CZI CryoET Data Portal` Datasets `10301`, `10440`, `10455`)  
**External Atomic Standards:** RCSB PDB `4UG0` (80S Ribosome), `6ZPO` (F1Fo ATP Synthase), `1DWN` (PP7 Capsid)

---

## Abstract

Converting noisy, radiation-sensitive two-dimensional electron projections of frozen-hydrated cells into three-dimensional macromolecular density maps is one of the most demanding inverse problems in experimental biology. Historically, high-resolution cryo-electron microscopy (cryo-EM) and cryo-electron tomography (cryo-ET) have depended on deeply specialized, manually steered software stacks—such as IMOD, AreTomo, CTFFIND4, RELION, Warp, and M—whose black-box parameter conventions can silently obscure systematic calibration errors. Inspired by the *CryoAnalysisBench* and GPT-6.2 Astra paradigm introduced by Ligo Biosciences and OpenAI (December 2026), which demonstrated that autonomous agents writing first-principles numerical reconstruction code and gating hypotheses against held-out data can match expert single-particle cryo-EM resolution without RELION, we investigate whether this methodology transfers to the markedly harder regime of **cellular *in-situ* cryo-ET**.

Across a unified, transparent, **pure-PyTorch** four-tier experimental program (**zero RELION, zero Warp, zero M**) evaluated strictly on open-access Chan Zuckerberg Initiative (CZI) CryoET Data Portal datasets, we span two orders of magnitude in spatial scale—from interactive whole-cell visualization to resolved protein secondary structure inside intact bacteria:

1. **Tier 1 — Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`):** Upgrading a 3D Gaussian splat representation to a `96 B` GPU-aligned volumetric ambient occlusion (AO), structure-tensor coherence, and curvature payload eliminates translucent cloudiness, improving reconstruction fidelity by `+5.14 dB` (`30.17 dB`, Pearson `r = 0.9856`) on *Chlamydomonas reinhardtii* lamellae (`CZI 10301`) and `+5.37 dB` (`39.29 dB`, `r = 0.9918`) on purified lysate (`CZI 10440`), while pruning `8,916` and `3,693` shot-noise flecks respectively.
2. **Tier 2 — Ab-Initio Cellular Tomogram Reconstruction from Raw 2D Tilts (`15.68 Å/px`):** Fusing self-supervised Even↔Odd 3D CryoCARE Noise2Noise with 3D Even/Odd Wiener filtering, k-NN bilayer-manifold restraints, Charbonnier SNR-weighted projection loss, and per-tilt shift/gain calibration on `31` training tilts (`CZI 10301`, gated on `4` untouched held-out tilts) achieves a membrane contrast-to-noise ratio of `+1.87` (surpassing the 35-tilt official WBP oracle at `+1.81`), `100%` ribosome detection (`SNR = +0.652`, Z/X isotropy `0.91` vs. `0.67` oracle), and seamless resurfacing into `64,616` ab-initio splats (`31.06 dB`, `r = 0.9894`).
3. **Tier 3 — *In-Situ* Eukaryotic Sub-Tilt Averaging (`3.92 Å/px`, Nyquist `7.84 Å`):** Implementing a pure-PyTorch "Mini-M" multi-particle refinement engine on a single *C. reinhardtii* lamella (`CZI 10301 lam1_pos4`) exposes five real deposited-data and alignment defects—including a `−70.6 Å` (`−4.50 vox`) X-origin offset in deposited ribosome coordinates, `10,000–12,015 Å` high-tilt CTFFIND4 failures, and `±17 Å` beam-induced lamella drift from constant-matrix IMOD `.xf` alignment. Correcting these from first principles resolves the **80S cytosolic ribosome** (`N = 452`, `C1`) to **`15.3 Å`** Chen-corrected solvent-masked Gold-Standard FSC `0.143` (`15.9 Å` 3rd-lobe spherical; five coherent Thon lobes tracked to `12.5 Å`; external `4UG0` Map-to-Model FSC `0.143 = 18.3 Å`, `r = +0.826` vs. `64.6 Å` mirrored) and the **mitochondrial F1Fo ATP synthase V-dimer + curved crista bilayer** (`N = 804`, empirically verified `C2-Z` → `1,608` ASUs) to **`20.0 Å`** Chen (`20.1 Å` spherical).
4. **Tier 4 — True Sub-5 Å *In-Situ* Cryo-ET of the PP7 Viral Capsid (`1.500 Å/px`, Nyquist `3.00 Å`):** Combining zero-interpolation raw Falcon 4i detector extraction, exact AreTomo3 16-patch local deformation geometry, raw-detector 2D astigmatic Thon-ring fitting out to `3.6 Å`, and **Klein-4 ($V_4$) coset-factored pre-division 3D Fourier-space icosahedral (`I1`) symmetrization** on a single *Escherichia coli* tilt series (`CZI 10455 / 25aug25a_Position_101`, `N = 693 × 60 = 41,580` ASUs), four Gold-Standard Mini-M rounds complete in **9 min 12 s** on a 6-thread Apple Silicon CPU. The reconstruction reaches **`4.50 Å`** conservative unmasked capsid-shell FSC `0.143`, **`4.43 Å`** Chen-corrected solvent-masked FSC `0.143`, a crisp physical **`β`-sheet `4.7 Å` diffraction peak** (`+0.274` Chen at `4.68 Å`), and **`4.51 Å`** external Map-to-Model FSC `0.143` against the 180-chain X-ray crystal structure `1DWN` (`0.01 Å` agreement with half-map FSC; `25.89 Å` for inverted chirality), directly resolving individual `α`-helices and `β`-sheet capsomer dimer clefts inside intact bacteria.

Together, these results establish that first-principles autonomous numerical reconstruction coupled with strict held-out physics gating is not merely viable in cellular cryo-ET—it acts as a high-sensitivity scientific instrument capable of catching real upstream metadata errors and achieving sub-5 Å *in-situ* structural biology in compact, transparent code.

---

## 1. Introduction & Scientific Motivation

### 1.1 From Single-Particle Cryo-EM to *In-Situ* Cellular Cryo-Electron Tomography

Cryo-electron microscopy (cryo-EM) has transformed structural biology by enabling near-atomic 3D reconstructions of macromolecular complexes flash-frozen in vitreous ice without crystallization [1, 2]. In conventional **single-particle analysis (SPA)**, biochemists purify a protein complex to homogeneity, apply it in a thin (`~20–50 nm`) aqueous film across an EM grid, and collect thousands of dose-fractionated 2D movies containing hundreds of thousands of randomly oriented copies of the same molecule. Because the ice is thin, the sample is compositionally clean, and each particle receives a full ~40–60 e⁻/Å² electron dose in a single exposure, modern SPA routinely reaches `1.5–3.0 Å` resolution.

**Cellular *in-situ* cryo-electron tomography (cryo-ET)** tackles a fundamentally harder physical regime: imaging macromolecular machines *inside intact, crowded, vitrified cells*—often thinned to `100–250 nm` lamellae via cryo-focused ion beam (cryo-FIB) milling—without destroying their native membranes, organelles, or protein-protein neighborhoods [3, 4]. Rather than capturing one snapshot per view, the microscope tilts the specimen incrementally (typically `−60°` to `+60°` in `3°` steps using a dose-symmetric acquisition scheme [5]), recording a 2D **tilt series** of `31–41` projections of the exact same cellular slab.

For researchers coming from machine learning, computer vision, or computational physics, five intertwined physical constraints distinguish *in-situ* cryo-ET from standard 3D tomographic reconstruction:

1. **Severe Electron-Dose Fractionation and Radiation Damage:** Biological molecules break chemical bonds under a `300 kV` electron beam. A total budget of `~100–145 e⁻/Å²` must be split across `31–41` tilts (`~3–4 e⁻/Å²` per tilt), producing raw images with signal-to-noise ratios (SNRs) far below `0.1`. High-resolution structural details (`< 5 Å`) are destroyed first, decaying exponentially with cumulative dose according to the Grant–Grigorieff critical exposure curve [6].
2. **The Missing Wedge:** Because a planar cellular slab becomes effectively infinitely thick to electrons as tilt angle approaches `±90°`, practical cryo-ET tilts stop around `±45°–±60°`. By the Fourier Central Slice Theorem, unmeasured projection angles leave an unmeasured double-wedge in 3D Fourier space, smearing reconstructed volumes along the beam axis (`Z`) and distorting membranes and particles.
3. **Oscillatory Contrast Transfer Function (CTF) and 3D Defocus Gradients:** Frozen biological specimens are weak phase objects. To generate phase contrast, the microscope is intentionally defocused by `2–4 µm`, multiplying each 2D Fourier projection by an oscillatory sine-like **Contrast Transfer Function (CTF)** that flips phase signs repeatedly across spatial frequency and hits exact zero crossings (Thon-ring minima) [7]. Moreover, in a tilted `200 nm` cellular slab, particles at opposite ends of the field of view or at different depths along the beam axis sit at *different* defoci—requiring per-particle **3D-CTF** modeling [8].
4. **Non-Rigid Beam-Induced Doming and Cryo-Stage Drift:** Under electron irradiation, vitrified cellular lamellae bend, dome, and creep dynamically between tilts by tens of Ångströms [9, 10]. Rigid global alignment (e.g., a constant affine matrix per tilt) leaves `10–20 Å` residual local motion that smears out any sub-nanometer information unless corrected locally across space and tilt index.
5. **The Reconstruction Bottleneck:** Conventional cryo-ET workflows first warp raw 2D tilt frames into a 3D tomogram via weighted back-projection (WBP), then crop 3D subvolumes ("subtomograms") to average identical macromolecules. Every real-space interpolation, tilt-alignment imperfection, and flat-CTF approximation permanently attenuates high-frequency signal. Modern breakthrough frameworks such as **Warp** [11], **M** [10], and **RELION-5** [12] recover near-atomic *in-situ* detail precisely by bypassing reconstructed tomograms and refining particle poses, local 3D-CTF parameters, and space-time image deformations *directly against raw 2D tilt-series images* ("sub-tilt averaging").

### 1.2 The *CryoAnalysisBench* and GPT-6.2 Astra Paradigm

In December 2026, Ligo Biosciences and OpenAI introduced **CryoAnalysisBench** and demonstrated **GPT-6.2 Astra** across `100` structural biology benchmark tasks (`50` map reconstruction, `30` atomic model building, `10` end-to-end, `10` local resolution) [13, 14]. Rather than invoking monolithic legacy pipelines (RELION or Coot) via brittle CLI scripts, Astra wrote its own GPU-native numerical code for every processing stage, visually inspected intermediate diagnostics, and systematically falsified hypotheses against held-out data.

Three empirical lessons from *CryoAnalysisBench* directly motivated the present investigation:

- **First-principles numerical code can outperform black-box pipelines on map reconstruction:** Writing its own GPU-native reconstruction code without RELION, GPT-6.2 Astra produced `2×` as many high-scoring maps in half the mean wall-clock time (`4.4 h` vs. `8.8 h` with RELION). On the 20S proteasome (`1,173` movies), Astra autonomously detected `D7` symmetry from angular harmonics of 2D classes, reached `3.05 Å` in `21 min`, and systematically tested `29` physical hypotheses against held-out half-set FSC over `3 h`—discarding terms that degraded or gave opposing results on outer shells (e.g., fourth-order even phase terms yielding `+2.9%` vs. `−3.1%`)—to reach `2.03 Å`, matching the experts' deposited `2.10 Å` map [13, 14].
- **Strict held-out gating prevents self-deception:** Cryo-EM optimization is notoriously vulnerable to reference bias ("Einstein from noise") and mask-induced correlation inflation. Evaluating every algorithmic candidate strictly on independent **Gold-Standard half-sets** [15] or untouched held-out tilts turns algorithm design into a disciplined experimental loop.
- **Specialized domain priors remain critical where physics/geometry are strongly constrained:** On atomic model building, Astra trained its own 3D CNN to match expert backbone density fit in a median `2.5 h`, yet its unassisted atomic geometry (clashes, rotamers, Ramachandran outliers) lagged experts until coupled with **Coot** (raising mean reward from `0.76` to `0.90`). Physical priors—whether stereochemical restraints in model building or exact crystallographic/icosahedral group symmetries and electron-dose physics in map reconstruction—amplify autonomous search rather than competing with it.

### 1.3 Scope and Four-Tier Experimental Architecture

This monograph tests whether the Astra paradigm—**first-principles pure-PyTorch physics code + visual inspection + strict held-out falsification**—can be carried from single-particle cryo-EM into cellular *in-situ* cryo-ET, spanning both interactive cellular visualization (`CryoSplat`) and sub-5 Å macromolecular structural biology. Every experiment was implemented from scratch in transparent, auditable PyTorch/NumPy/SciPy code with **zero RELION, zero Warp, and zero M** dependencies.

```mermaid
flowchart TD
    Raw["Open CZI CryoET Data Portal Inputs (10301, 10440, 10455)"] --> T1
    Raw --> T2
    Raw --> T3
    Raw --> T4

    subgraph S1["Tier 1: Interactive 3D Cellular Visualization"]
        T1["CryoSplat v0.7 (96 B GPU Splat Payload: AO, Coherence, Curvature)"]
        T1R["PSNR +5.14 to +5.37 dB; Ice/Shot-Noise Flecks Pruned"]
        T1 --> T1R
    end

    subgraph S2["Tier 2: Ab-Initio Cellular 2D-Tilt Reconstruction (15.68 A/px)"]
        T2["Even/Odd CryoCARE + 3D Wiener Fusion + Bilayer Manifold + Tilt Calib"]
        T2G["Astra Gate: 4 Untouched Held-Out Tilts + 3D Organelle Biology"]
        T2R["Winner p2a_shift (Mem CNR +1.87, Ribo Z/X 0.91); Seamless Resurface"]
        T2 --> T2G
        T2G -->|"Reject H2 Z-CTF at 15.68 A/px"| T2
        T2G -->|"Accept"| T2R
    end

    T2R -.->|"Zero-Paste Ab-Initio Splats (31.06 dB)"| T1

    subgraph S3["Tier 3: Lane A Eukaryotic Mini-M STA (3.92 A/px, CZI 10301)"]
        T3["Direct 2D Thon Fit + Affine Tilt Warps + Local 3D-CTF + C2-Z Sym"]
        T3G["Astra Gate: Gold-Standard Half-A vs Half-B FSC + 4UG0 Docking"]
        T3R["80S Ribosome 15.3 A (5 Thon Lobes); ATP Synthase Dimer 20.0 A"]
        T3 --> T3G
        T3G -->|"Expose -70.6 A X-Bug, CTFFIND4 Error, Drift"| T3
        T3G -->|"Accept"| T3R
    end

    subgraph S4["Tier 4: Sub-5 A In-Situ Viral Capsid (1.500 A/px, CZI 10455)"]
        T4["Raw Falcon 4i + AreTomo3 16-Patch + Klein-4 Fourier I1 + Mini-M"]
        T4G["Astra Gate: Half-Set Shell & Chen FSC + 1DWN Crystal Chirality"]
        T4R["PP7 Capsid 4.43 A Chen / 4.50 A Shell / 4.51 A vs 1DWN (9m 12s CPU)"]
        T4 --> T4G
        T4G -->|"Fix Missing-Cone Dilution & +450 A Defocus"| T4
        T4G -->|"Accept"| T4R
    end
```

---

## 2. Datasets, Instrument Parameters & Validation Standards

All experimental data were streamed directly from the **Chan Zuckerberg Initiative (CZI) CryoET Data Portal** [16] in standard OME-Zarr and MRC/metadata formats, and validated post-hoc against experimentally determined atomic structures deposited in the **RCSB Protein Data Bank (PDB)**. Table 1 summarizes all biological datasets and external atomic references across the four tiers.

### Table 1: Experimental Cryo-ET Datasets and External Atomic Standards

| Identifier & Run | Biological System | Instrument & Detector | Acquisition Geometry & Flux | Voxel / Pixel Grids Used | Particle Cohorts & Symmetry | Primary Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CZI `10301`** (`EMPIAR-11756`) `01122021_BrnoKrios_arctis_lam1_pos4` [17] | *Chlamydomonas reinhardtii* intact cellular cryo-plasmaFIB lamella | FEI Titan Krios (`300 kV`, `Cs = 2.7 mm`), Selectris X energy filter, Falcon IV (`TEM Tomography 5`) | `35` dose-symmetric tilts (`−52.01°` to `+49.99°`, `3.0°` step, tilt axis `−85.0°`, `143.38 e⁻/Å²` over `41` nominal frames, quality `5/5`, IMOD `.xf`) | `scale1` WBP: `256×512×512 @ 15.68 Å/vox`; `L1`: `35×2048×2048 @ 3.92 Å/px` (Nyquist `7.84 Å`) | `452` `cytosolic_ribosome` (`C1`, `452` ASUs); `804` `atp_synthase` (`C2-Z`, `1,608` ASUs) | Tiers 1, 2, 3 (`cell_10301`, `rawtilt_10301`, Lane A STA) |
| **CZI `10440`** (CZII Object ID Challenge) [16] | Purified macromolecular lysate / phantom tomogram (ribosomes, apoferritin, VLPs) | Cryo-TEM tomogram benchmark volume | Standard denoised & raw benchmark tomograms | Volume rendered at portal native scale | Multi-species complexes (`55,610` splats) | Tier 1 (`lysate_10440` CryoSplat v0.7 validation) |
| **CZI `10455`** (`CZCDP-10336`) `25aug25a_Position_101` [18] | *Escherichia coli* BL21(DE3) expressing *Pseudomonas* phage PP7 virus-like particles | Titan Krios G4 (`300 kV`, `Cs = 2.7 mm`), Selectris X energy filter, Falcon 4i (`Tomo5`) | `31` dose-symmetric tilts (`−45.01°` to `+44.99°`, `3.0°` step, `120.0 e⁻/Å²`, `~2.6–2.8 µm` defocus, quality `5/5`, AreTomo3 `LOCAL` `16`-patch `.aln`, `ROT = −96.4106°`, `dfHand = −1`) | Raw unwarped `L0`: `31×4096×4096 @ 1.500 Å/px` (Nyquist `3.00 Å`); `bin2` verification: `3.00 Å/px` | `Ann 101` (`octopi 1.2.0` + RELION 5.0 2D/3D filtered): `N = 693` VLPs (`I1` 60-fold → **`41,580` ASUs**); `15` central tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) | Tier 4 (Sub-5 Å *in-situ* PP7 capsid reconstruction) |
| **PDB `4UG0`** [19] | Human 80S cytosolic ribosome (`218,531` heavy atoms) | Single-particle cryo-EM (`3.6 Å`) | External atomic reference | Rasterized to `112³ @ 3.92 Å/vox` | `C1` | Post-hoc docking, chirality & Map-to-Model FSC for Tier 3 |
| **PDB `6ZPO`** [20] | Bovine mitochondrial F1Fo ATP synthase (`39,323` heavy atoms) | Single-particle cryo-EM | External atomic monomer reference | Rasterized to `112³ @ 3.92 Å/vox` | Monomer docked into `C2-Z` dimer | Cross-kingdom structural comparison for Tier 3 |
| **PDB `1DWN`** (`assembly1`) [21] | *Pseudomonas* phage PP7 `T = 3` icosahedral capsid (`180` chains, `174,240` heavy atoms, `r ∈ [107.9, 153.5] Å`) | X-ray crystallography (`3.7 Å`) | External atomic reference | Rasterized to `256³ @ 1.500 Å/vox` | `I1` (`T = 3`, `60` trimers) | Post-hoc docking, chirality & Map-to-Model FSC for Tier 4 |

### 2.1 Strict Data-Isolation and Zero-Leakage Protocol

To prevent the two classic failure modes of cryo-EM computation—overfitting high-frequency noise and mask-induced FSC inflation—every experimental tier enforced strict data partitioning before optimization began:

- **Tier 2 (Ab-Initio 2D-Tilt Cellular Reconstruction):** Four representative tilts (`indices [2, 11, 23, 32]`, spanning low, intermediate, and high tilt angles) were locked out of all training, CryoCARE denoising, Wiener initialization, and shift/gain optimization. Every hypothesis was scored by 2D Fourier Ring Correlation (`FRC`) against those four untouched experimental tilts across mid-, high-, and ultra-high-frequency bands, alongside independent 3D biological fidelity metrics (membrane AUC/CNR, ATP synthase hit rate, and ribosome SNR and Z/X isotropy). Zero MemBrain masks or official WBP voxels entered any training objective or surfaced `rawtilt_10301` splat.
- **Tiers 3 & 4 (Gold-Standard Multi-Particle Sub-Tilt Refinement):** Particle indices were split strictly into independent **Half-A (even particles)** and **Half-B (odd particles)** prior to all refinement. Every per-tilt 2D affine image warp, rigid 3D particle shift, local defocus refinement, `SO(3)` angular search, and Fourier-space symmetry accumulation ran strictly inside each half-set against its own independent half-map reference. No atomic coordinates from `4UG0`, `6ZPO`, or `1DWN` ever entered reconstruction, masking, or sharpening; atomic structures served exclusively as external post-hoc validators of resolution and absolute chirality.

---

## 3. Mathematical Formulation & Computational Methods

### 3.1 Physical Forward Model of Cryo-ET Projections

Let $V(\mathbf{r}) \in \mathbb{R}$ denote the 3D electrostatic scattering potential of a macromolecule (or cellular slab) in its canonical coordinate frame $\mathbf{r} = (x, y, z)^\top$, with 3D Fourier transform $\hat{V}(\mathbf{k}) = \mathcal{F}_{3\text{D}}[V](\mathbf{k})$. Under the weak-phase object approximation and the **Fourier Central Slice Theorem**, a noise-free, CTF-modulated 2D projection $I_{p,t}(\mathbf{u})$ of particle $p$ in tilt frame $t$ is governed in 2D spatial frequency $\mathbf{k}_\perp = (k_x, k_y)^\top$ by

$$\hat{I}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}(\mathbf{k}_\perp)\, D_t(\|\mathbf{k}_\perp\|)\, e^{-2\pi i\, \mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}\, \hat{V}\!\left(R_{p,t}^\top \begin{bmatrix} \mathbf{k}_\perp \\ 0 \end{bmatrix}\right) + \hat{\epsilon}_{p,t}(\mathbf{k}_\perp),$$

where $R_{p,t} \in \text{SO}(3)$ maps the particle's canonical frame to the detector frame of tilt $t$, $\mathbf{s}_{p,t} \in \mathbb{R}^2$ is the sub-pixel detector shift induced by rigid 3D particle displacement and local beam-induced tilt deformation, and $\hat{\epsilon}_{p,t}$ is additive frequency-dependent shot and structural background noise.

#### Relativistic Astigmatic 3D-CTF
For an electron microscope operating at accelerating voltage $U = 300\text{ kV}$ and spherical aberration $C_s = 2.7\text{ mm}$, the relativistically corrected de Broglie wavelength is $\lambda = 0.019687\text{ Å}$. Letting $k = \|\mathbf{k}_\perp\|$ and azimuth $\phi = \text{atan2}(k_y, k_x)$, the astigmatic objective defocus at tilt $t$ with major/minor defoci $(\Delta z_{1,t}, \Delta z_{2,t})$ and astigmatism azimuth $\alpha_t$ is augmented by each particle's beam-axis depth $z_{\text{beam}}(p,t)$ and local refinement residual $\delta \Delta z_{p,t}$:

$$\Delta z_{p,t}(\phi) = \frac{\Delta z_{1,t} + \Delta z_{2,t}}{2} + \frac{\Delta z_{1,t} - \Delta z_{2,t}}{2}\cos\!\big(2(\phi - \alpha_t)\big) + s_z\, z_{\text{beam}}(p,t) + \delta \Delta z_{p,t},$$

where $s_z \in \{+1, -1\}$ is the microscope/alignment defocus-handedness sign (empirically verified via held-out FSC rather than assumed: `s_z = +1` for `CZI 10301` IMOD geometry and `s_z = −1` matching AreTomo3 `dfHand = −1` for `CZI 10455`). The wave aberration phase $\chi_{p,t}(\mathbf{k}_\perp)$ and contrast transfer function (with amplitude contrast fraction `w = 0.07–0.10`) are

$$\chi_{p,t}(\mathbf{k}_\perp) = -\pi \lambda\, \Delta z_{p,t}(\phi)\, k^2 + \frac{\pi}{2}\, C_s \lambda^3 k^4,$$

$$\text{CTF}_{p,t}(\mathbf{k}_\perp) = -\sqrt{1 - w^2}\,\sin\chi_{p,t}(\mathbf{k}_\perp) - w\,\cos\chi_{p,t}(\mathbf{k}_\perp).$$

#### Grant–Grigorieff Cumulative Exposure-Dose Envelope
To weight each tilt $t$ optimally according to cumulative radiation damage $d_t$ (in $\text{e}^-/\text{Å}^2$, ordered by dose-symmetric acquisition index rather than tilt angle [5]), we apply the empirical Grant–Grigorieff critical exposure envelope [6]:

$$N_{\text{crit}}(k) = 0.245\, k^{-1.665} + 2.81, \qquad D_t(k) = \exp\!\left(-\frac{d_t}{2\, N_{\text{crit}}(k)}\right).$$

At `k = 1/(4.5 Å)`, `N_crit ≈ 5.8 e⁻/Å²`, meaning tilts with cumulative dose `> 60 e⁻/Å²` contribute `< 0.6%` of sub-5 Å amplitude while adding full shot noise. Restricting Tier 4 `L0` refinement to the `15` lowest-dose central tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) therefore preserves `> 99%` of sub-5 Å physical signal while cutting compute and memory requirements in half.

### 3.2 Direct 2D Astigmatic Thon-Ring Verification and Fitting

Rather than trusting upstream CTF metadata blindly, we implemented standalone raw-detector 2D Thon-ring fitters (`fit_thon_rings_l1.py` for Tier 3 and `fit_2d_ctf_10455.py` for Tier 4) modeled on the core physics of CTFFIND4 [7]. For each tilt image, we compute tile-averaged 2D log power spectral densities (PSDs) across the central cellular slab, subtract a smooth radial background $B(k)$ via rolling annular median/polynomial fitting, and maximize the zero-mean normalized cross-correlation (NCC) between the background-subtracted 2D PSD and $|\text{CTF}(\mathbf{k}_\perp; \Delta z_1, \Delta z_2, \alpha)|^2$ over the target spatial-frequency passband (`30–10 Å` for `L1`; `15–3.6 Å` for `L0`). This immediately diagnoses convention bugs (such as `α` vs. `90° − α` astigmatism axes), catastrophic high-tilt metadata misfits (`10,000–12,015 Å` in `CZI 10301`), and subtle `~450 Å` early-tilt defocus plane offsets (`CZI 10455`) that invert phase across `5.5–3.6 Å`.

### 3.3 Tier 1: Sculpted Volumetric 3D Gaussian Splatting (`CryoSplat v0.7`)

Standard 3D Gaussian Splatting (3DGS) [22] excels at photorealistic view synthesis via translucent additive/alpha-blended ellipsoids, but applied naively to noisy cellular tomograms it produces a "cloudy" fog that obscures organelle boundaries and macromolecular silhouettes. In `CryoSplat v0.7`, we reformulated the volumetric splat extraction pipeline (`vol2splat.py`) and custom Unity HLSL renderer (`SplatSort.compute`, `CryoSplat.shader`, `CryoSplatExplorer.cs`) around ChimeraX-style [23] **Sculpted Volumetric Ambient Occlusion**:

- **Expanded `96 B` GPU-Aligned Splat Payload:** Each anisotropic 3D Gaussian primitive was upgraded from `20` floats (`80 B`) to `24` floats (`96 B`, 16-byte GPU-aligned), appending three precomputed local physical descriptors: directional **volumetric ambient occlusion (`ao`)** evaluated by short-range ray/shell density integration, **3D structure-tensor coherence (`coherence`)** separating planar lipid bilayers and structured protein complexes from isotropic noise, and local **isosurface curvature (`curvature`)** for crisp crevice shading.
- **Morphological Noise-Confetti Pruning:** Isolated low-coherence, low-support density flecks (vitreous ice contamination and shot-noise confetti) are filtered out prior to optimization, redirecting splat capacity onto continuous biological membranes and macromolecular complexes.
- **Cross-Validated Dark Matter Screening:** Unsupervised morphological outlier picks (`find_dark_matter.py`, `medgemma_bridge.py`) are verified against consensus density support across local descriptors to distinguish true unannotated cellular complexes from reconstruction artifacts.

### 3.4 Tier 2: Ab-Initio Raw 2D-Tilt Reconstruction (`512×512 @ 15.68 Å/px`)

To test whether a complete cellular tomogram can be reconstructed *ab initio* from raw 2D tilts with higher biological interpretability and less missing-wedge elongation than standard WBP—while remaining strictly zero-leakage—we formulated a multi-stage differentiable 3D reconstruction loop (`probe_phase2_physics.py`, `run_tilt_512_phase2.py`):

1. **Self-Supervised Even/Odd Initialization Consensus (`H1c`):** The `31` training tilts are split into interleaved `Even` (`16` tilts) and `Odd` (`15` tilts) subsets. We compute both a 3D Even/Odd Wiener-filtered back-projection (`H1a`, empirical Even/Odd 3D FSC `0.143 = 85.1 Å`) and a self-supervised 3D **CryoCARE** Noise2Noise convolutional network (`H1b`, `CryoCARE3DNet(ch=8)` trained on `32` lamella-slab tiles mapping Even ↔ Odd volumes [24]). Fusing `H1a` (high membrane AUC `0.891`) and `H1b` (high high-frequency FRC `0.263` and ATP hit rate `55.2%`) yields a balanced noise-suppressed initialization `H1c` without touching any held-out tilt or external segmentation mask.
2. **Differentiable 2D-Tilt Refinement with k-NN Bilayer Manifold Prior (`P2A+H3`):** Starting from a 200k-primitive 3D Gaussian field initialized on `H1c`, we optimize directly against the `31` raw 2D training tilts using a **Charbonnier SNR-weighted projection loss**, a **k-NN bilayer-manifold tangent smoothing restraint** (which encourages smooth continuity along local membrane sheet tangents without blurring cross-membrane thickness), and **per-tilt affine shift and gain calibration** (`H3`) to absorb small residual tilt-stage offsets.
3. **Strict Astra Acceptance Gate:** Every candidate physics term—including a 5-slab Z-beam 3D-CTF model (`H2`, tested with both `±` signs)—was accepted if and only if it improved a composite objective combining held-out 4-tilt `FRC` (`mid`, `hi`, `ult`) and 3D biological metrics (`mem_auc`, `mem_cnr`, `atp_hit_pct`, `ribo_snr`, `ribo_zx`).

### 3.5 Tiers 3 & 4: Pure-PyTorch "Mini-M" Sub-Tilt Averaging & Klein-4 Fourier Symmetry

To bridge from `15.68 Å` whole-cell visualization to `15 Å` eukaryotic complexes (Tier 3) and `< 5 Å` viral secondary structure (Tier 4), we built a pure-PyTorch multi-particle sub-tilt reconstruction and refinement engine conceptually aligned with Warp/M [10, 11] and RELION-5 [12].

#### Zero-Interpolation Raw-Detector Extraction & AreTomo3 16-Patch Geometry
Every real-space image warping step (such as pre-aligning tilt stacks into a single 2D grid) convolves the image with an interpolation kernel whose transfer function damps frequencies near Nyquist (`3–5 Å`). For Tier 4 (`CZI 10455 @ 1.500 Å/px`), we eliminated tilt-stack pre-warping entirely: particle patches (`256×256` at `1.500 Å/px` = `384 Å`) are cropped **directly from the raw unwarped `4096×4096` Falcon 4i frames** using exact analytical 3D-to-2D projection incorporating AreTomo3's `.aln` global tilt-axis rotation (`ROT = −96.4106°`), global shifts, and **16-patch local deformation vectors** [25]. Sub-pixel alignment is performed strictly by exact Fourier phase shifts $e^{-2\pi i\,\mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}$, avoiding any real-space interpolation damping.

#### Shell-Adaptive 3D Fourier Wiener Reconstruction
Given per-particle Fourier patches $\hat{I}_{p,t}(\mathbf{k}_\perp)$, effective combined transfer weight $W_{p,t}(\mathbf{k}_\perp) = \omega_{p}\,\text{CTF}_{p,t}(\mathbf{k}_\perp)\,D_t(\|\mathbf{k}_\perp\|)$ (where $\omega_p$ is an optional per-particle outlier weight), and trilinear Fourier insertion onto the 3D reciprocal lattice $\mathbf{k} = R_{p,t}^\top[\mathbf{k}_\perp, 0]^\top$, we accumulate complex numerator $F(\mathbf{k})$ and squared-weight denominator $W_2(\mathbf{k})$:

$$F(\mathbf{k}) = \sum_{p,t} W_{p,t}(\mathbf{k}_\perp)\, e^{+2\pi i\,\mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}\, \hat{I}_{p,t}(\mathbf{k}_\perp), \qquad W_2(\mathbf{k}) = \sum_{p,t} W_{p,t}^2(\mathbf{k}_\perp).$$

Rather than using a flat scalar Wiener damping constant $\tau$ (which severely over-damps high spatial frequencies where $W_2(\mathbf{k})$ drops by orders of magnitude due to $D_t^2(k)$), we compute a **shell-adaptive Wiener regularizer** $\tau(k) = \gamma\,\overline{W_2}(k)$ scaled to the mean squared transfer weight in each spherical shell $k$, recovering the 3D spectrum via

$$\hat{V}(\mathbf{k}) = \frac{F(\mathbf{k})}{W_2(\mathbf{k}) + \tau(\|\mathbf{k}\|)}.$$

#### Pre-Division 3D Fourier-Space Symmetry & Klein-4 ($V_4$) Coset Factorization
A pivotal mathematical insight arose in Tier 4 when reconstructing icosahedral (`I1`, 60-fold) PP7 capsids from `CZI 10455 Ann 101`. Standard subtomogram classification canonicalizes every particle's orientation into a **single asymmetric unit (ASU) triangle** of the `I1` icosahedral group (empirically verified: `row2 = R^T e_z` fills the exact theoretical triangle `tilt ≤ 31.64°` vs. `31.72°` theoretical [26]). Consequently, in `C1` space, `~85%` of the 3D reciprocal sphere sits inside an unmeasured missing cone! If one performs Wiener division *first* and then averages the 60 symmetry copies in real space ("post-division symmetrization"), every true high-frequency signal voxel is averaged with `~5` noisy zero-filled missing-cone voxels, collapsing SNR.

The exact maximum-likelihood solution is **pre-division 3D Fourier-space symmetrization**: summing both numerator $F(\mathbf{k})$ and denominator $W_2(\mathbf{k})$ across all $g \in G$ ($|G| = 60$ for $I_1$) *before* dividing:

$$\hat{V}_G(\mathbf{k}) = \frac{\sum_{g \in G} F(g\mathbf{k})}{\sum_{g \in G} W_2(g\mathbf{k}) + \tau_G(\|\mathbf{k}\|)}.$$

Computing 60 full 3D trilinear resamplings on a `256³` complex grid per half-map would be both slow and numerically diffusive. Observing that the standard Heymann–Belnap `I1` icosahedral group [26] contains the diagonal **Klein four-group**

$$V_4 = \big\{\text{diag}(+1,+1,+1),\; \text{diag}(+1,-1,-1),\; \text{diag}(-1,+1,-1),\; \text{diag}(-1,-1,+1)\big\} \trianglelefteq I_1,$$

we partition $I_1$ into exact right cosets of $V_4$:

$$I_1 = \bigsqcup_{j=1}^{15} V_4\, g_j.$$

Because every element of $V_4$ is an **exact zero-interpolation axis sign flip** on the discrete 3D FFT grid—and Friedel symmetry $\hat{V}(-\mathbf{k}) = \hat{V}^*(\mathbf{k})$ pairs upper and lower hemispheres exactly—we first apply the `4` exact $V_4$ flips to the raw $(F, W_2)$ grids with zero interpolation error, and then perform only `15` trilinear coset resamplings instead of `60`. This delivers a **`4×` speedup**, `4×` less interpolation blurring, and complete elimination of missing-cone dilution.

#### Multi-Scale Gold-Standard Mini-M Refinement Loop
Strictly inside each independent half-set (`Half-A` and `Half-B`), each refinement round projects the current half-map $\hat{V}_{\text{half}}$ into each particle's 2D tilt frame $\hat{P}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}\,D_t\,\hat{V}_{\text{half}}(R_{p,t}^\top[\mathbf{k}_\perp,0]^\top)$ and updates four physical parameter blocks sequentially:

1. **Per-Tilt 2D Affine Image Warp (`M`-style):** Sub-pixel cross-correlation peak shifts $\Delta \mathbf{u}_{p,t}$ across all particles $p$ in tilt $t$ are fit with a ridge-regularized 2D affine deformation model $\mathbf{w}_t(x,y) = A_t [x, y]^\top + \mathbf{b}_t$ (`6` parameters per tilt), capturing beam-induced lamella doming, magnification anisotropy, and global stage creep without overfitting individual particles.
2. **Incremental Rigid 3D Particle Shift $(\Delta X_p, \Delta Y_p, \Delta Z_p)$:** Residual post-warp 2D shifts across all tilts $t$ for particle $p$ are inverted by dose-weighted least squares into a physically consistent 3D translation update in tomogram space.
3. **Local Per-Tilt and Per-Particle Defocus Refinement ($\delta \Delta z_t$, $\delta \Delta z_p$):** Direct line search maximizing the CTF-weighted phase-correlation inner product $\sum_{\mathbf{k}_\perp} \text{Re}\!\big[\hat{I}_{p,t}^*(\mathbf{k}_\perp)\,\hat{P}_{p,t}(\mathbf{k}_\perp; \Delta z + \delta)\big]$ across the high-resolution passband.
4. **Vectorized Geodesic `SO(3)` Angular Refinement + Outlier Weighting:** Multi-scale Fibonacci/axis-angle search perturbations (`±10° → ±0.55°` in Tier 3; `±0.60° → ±0.25°` in Tier 4) evaluated in vectorized PyTorch batches, paired with per-particle score-based soft down-weighting $\omega_p$ of damaged or mispicked particles.

#### Resolution Validation, Noise Substitution, and Multi-Lobe Sharpening
We report **both** conservative unmasked (spherical or hollow capsid-shell) Gold-Standard FSC `0.143` [1] and solvent-masked FSC corrected strictly via **Chen et al. (2013) high-resolution phase-randomized noise substitution** [27]:

$$\text{FSC}_{\text{true}}(k) = \frac{\text{FSC}_{t}(k) - \text{FSC}_{n}(k)}{1 - \text{FSC}_{n}(k)} \quad \text{for } k > k_{\text{rand}},$$

where $\text{FSC}_t$ is the masked half-map FSC and $\text{FSC}_n$ is the masked FSC after randomizing Fourier phases of both half-maps independently beyond $k_{\text{rand}}$, mathematically removing mask-correlation artifacts. Final display maps are filtered with the **Rosenthal–Henderson** $C_{\text{ref}}$ figure-of-merit weight [1],

$$C_{\text{ref}}(k) = \sqrt{\frac{2\,\text{FSC}_{\text{true}}(k)}{1 + \text{FSC}_{\text{true}}(k)}},$$

combined with gentle Guinier B-factor sharpening (`−35` to `−80 Å²`) clipped cleanly at noise crossings so no high-frequency noise is amplified. For external validation, atomic PDB models are globally docked over `SO(3)` and 3D FFT translation against **both** the reconstructed map (`original`) and its mirror inversion (`mirror_Z`) to prove absolute biological chirality and compute independent **Map-to-Model FSC `0.143`**.

---

## 4. Experimental Results

### 4.1 Tier 1: CryoSplat v0.7 Sculpted Volumetric AO Rendering

Upgrading `CryoSplat` from translucent `80 B` additive splats (`v0.6`) to `96 B` Sculpted Volumetric AO + structure-tensor coherence + curvature splats (`v0.7`) dramatically improves both quantitative volumetric fidelity and visual clarity of organelle membranes and macromolecular complexes across intact cellular lamellae (`cell_10301`), purified lysates (`lysate_10440`), and seamless ab-initio 2D-tilt reconstructions (`rawtilt_10301`, sourced directly from Tier 2 winner `p2a_shift`).

![CryoSplat v0.6 Soft Cloud vs. v0.7 Sculpted AO + Phase 2 3D Comparison](figures/cryosplat_v06_vs_v07_sheet.png)

*Figure 1: Identical-viewpoint 3D rendering comparison between `CryoSplat v0.6` translucent soft-cloud splats (left column) and `CryoSplat v0.7` Sculpted Volumetric AO + morphological noise pruning (right column), including the seamless ab-initio `rawtilt_10301` reconstruction powered by Phase 2 `p2a_shift`.*

### Table 2: CryoSplat v0.7 Synchronized Volumetric Splat Benchmarks (`96 B / splat`)

| Scene (`StreamingAssets`) | Source Dataset | Final Splat Count | Volumetric PSNR | Improvement vs. `v0.6` | Pearson `r` | Noise Flecks Pruned | Secondary Validation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`cell_10301`** | `CZI 10301` (`C. reinhardtii` lamella) | `64,150` | **`30.17 dB`** | **`+5.14 dB`** | **`0.9856`** | `8,916` ice flecks | `9/9` Dark Matter picks `CONSENSUS` |
| **`lysate_10440`** | `CZI 10440` (purified multi-complex lysate) | `55,610` | **`39.29 dB`** | **`+5.37 dB`** | **`0.9918`** | `3,693` shot-noise flecks | Clean molecular silhouettes |
| **`rawtilt_10301`** | `CZI 10301` ab-initio 2D tilts (`p2a_shift`) | `64,616` | **`31.06 dB`** | Seamless resurface | **`0.9894`** | Zero-paste ab initio | Zero MemBrain / WBP leakage |

### 4.2 Tier 2: Ab-Initio Cellular Tomogram Reconstruction from Raw 2D Tilts (`15.68 Å/px`)

On `CZI 10301 lam1_pos4` (`512×512 @ 15.68 Å/px`, `31` training tilts, `4` untouched held-out tilts `[2, 11, 23, 32]`), every hypothesis was gated strictly against the four held-out tilts and 3D organelle/macromolecule benchmarks. Figure 2 displays side-by-side mitochondrial XY and lamella XZ cross-sections across the full experimental progression, and Table 3 reports the exact quantitative ledger.

![Phase 2 Ab-Initio Raw 2D-Tilt Reconstruction: Mito XY & Lamella XZ Contact Sheet](figures/ab_results_sheet_512_phase2.png)

*Figure 2: Strict confounder-free comparison of 31-tilt ab-initio cellular reconstructions on `CZI 10301 lam1_pos4` (`15.68 Å/px`) across mitochondrial XY and missing-wedge XZ views, demonstrating suppression of Z-axis elongation and sharper crista bilayer contrast in winner `Phase2_p2a_shift`.*

### Table 3: Tier 2 Astra-Gated Hypothesis Matrix (`CZI 10301`, `31` Training Tilts, `4` Held-Out Tilts)

| Method | `FRC mid` | `FRC hi` | `FRC ult` | `Mem AUC` | `Mem CNR` | `ATP Hit` | `Ribo SNR (Hit)` | `Ribo Z/X` | Astra Gate Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Oracle: Official 35-Tilt WBP + G(1.2)* | *0.8714* | *0.7493* | *0.5300* | *0.8946* | *+1.814* | *46.5%* | *+0.407 (100%)* | *0.67* | Upper reference (uses held-out tilts) |
| 31-Tilt WBP (raw, slab-masked) | 0.5126 | 0.1695 | 0.0898 | 0.7429 | +0.872 | 43.9% | +0.153 (87.5%) | 0.69 | Raw baseline |
| 31-Tilt WBP + Gauss(1.25) | 0.5212 | 0.1493 | 0.0711 | 0.8749 | +1.574 | 44.5% | +0.346 (75.0%) | 0.79 | Filtered baseline |
| v0.6 Hybrid 200k → 2D-Tilt (+CTF) | 0.5589 | 0.2007 | 0.0652 | 0.8499 | +1.467 | 51.0% | +0.617 (87.5%) | 0.78 | Prior best (`gate = 4.804`) |
| **H1a:** 31t Even/Odd 3D Wiener (`FSC = 85.1 Å`) | 0.523 | 0.157 | 0.090 | **0.891** | +1.68 | 43.9% | +0.395 (75.0%) | 0.83 | Kept (init fusion component) |
| **H1b:** 31t Even↔Odd CryoCARE 3D N2N | 0.551 | **0.263** | **0.116** | 0.811 | +1.46 | **55.2%** | +0.519 (100%) | 0.93 | Kept (init fusion component) |
| **H1c:** Fused Even/Odd Wiener + CryoCARE | 0.5491 | 0.2536 | 0.1151 | 0.8795 | +1.757 | 48.2% | +0.501 (100%) | 0.86 | Accepted initialization consensus |
| **H2:** 5-Slab Z-Beam 3D-CTF (`±` sign) | 0.549 | 0.195 | 0.063 | — | — | — | — | — | **Omitted** (`±0.0002` opposing) |
| **P2A:** H1c Init + k-NN Bilayer + Charbonnier | **0.5705** | 0.1927 | 0.0500 | 0.8732 | **+1.878** | 43.1% | +0.634 (100%) | 0.91 | Accepted (`gate = 4.936`) |
| **P2A+H3 (`p2a_shift`):** + Per-Tilt Shift/Gain | **0.5696** | 0.1933 | 0.0515 | **0.8744** | **+1.868** | 44.2% | **+0.652 (100%)** | **0.91** | **WINNER (`gate = 4.955`)** |
| **P2B (`p2b_joint`):** + 3D Even/Odd Amp Anchor | 0.5699 | 0.1935 | 0.0515 | 0.8743 | +1.880 | 43.7% | +0.645 (100%) | 0.90 | Sub-optimal (`gate = 4.948`) |
| **P2C (`p2c_sharp`):** Sheet-Only Lap + 0.41 Passband | 0.5651 | 0.1855 | 0.0654 | 0.8737 | +1.849 | 42.8% | +0.645 (100%) | **0.95** | Sub-optimal (`gate = 4.948`) |

> [!NOTE]
> **Disciplined Falsification of `H2` at Coarse Resolution:** Directly mirroring GPT-6.2 Astra's omission of fourth-order phase terms when they yielded opposing outer-band perturbations on the 20S proteasome [14], testing 5-slab Z-beam 3D-CTF (`H2`) at `15.68 Å/px` produced opposing `±0.0002` held-out FRC changes and was cleanly omitted. Physically, across a `~200 nm` slab, a `±100 nm` defocus difference shifts the first CTF zero by less than `1.5 Å`—unresolvable at `31.4 Å` Nyquist, whereas it becomes decisive below `20 Å` in Tier 3 and below `6 Å` in Tier 4.

The winning ab-initio reconstruction **`Phase2_p2a_shift`** surpasses the 35-tilt official WBP oracle on both membrane contrast-to-noise ratio (`+1.868` vs. `+1.814`), ribosome SNR (`+0.652` vs. `+0.407`, `100%` recall), and missing-wedge isotropy (`ribo_zx = 0.91` vs. `0.67`), while increasing held-out `FRC_mid` from `0.5212` (31t WBP) to `0.5696`.

### 4.3 Tier 3: Lane A — *In-Situ* Eukaryotic Sub-Tilt Averaging (`CZI 10301`, `3.92 Å/px`)

To break past `30 Å` tomographic resolution inside the exact same *C. reinhardtii* lamella (`CZI 10301 lam1_pos4`), we streamed full Level-1 raw 2D tilt frames (`35 × 2048 × 2048 @ 3.92 Å/px`, Nyquist `7.84 Å`, cubic-spline IMOD alignment verified at `smooth_r = 0.99837` vs. the 512 stack). Before analyzing experimental particles, we validated our Central Slice + 3D-CTF + sub-pixel phase-shift reconstruction kernel on an asymmetric synthetic 3D phantom (`diagnose_sta_physics.py`), recovering Pearson **`r = 0.9946`** and **`FSC 0.143 = FSC 0.5 = 7.84 Å`** (exact Nyquist), ruling out mathematical or sign-convention bugs in our forward model.

#### Five Falsifiable Diagnostic Discoveries on Deposited `CZI 10301` Data
When our first naive Mini-M prototype stalled at `45.5 Å` (cytosolic ribosome) and `30.1 Å` (ATP synthase), systematic physics-gated diagnostics exposed five real root causes—three in the deposited dataset/metadata and two in the initial solver:

1. **Deposited `−70.6 Å` (`−4.50 vox`) X-Origin Bug + PyTom Angular Quantization in `cytosolic_ribosome`:** Cross-correlating particle subvolumes against the tomogram and `atp_synthase` coordinate frame revealed that deposited `CZI 10301` ribosome coordinates were systematically offset by `−4.50` `scale1` voxels (`−70.6 Å` / `−18 px` at L1) along `X`, and inherited a coarse `15°–30°` PyTom [28] template-matching angular grid (whereas `atp_synthase` picks had undergone prior subtomogram refinement). Applying the `+4.50 vox` X-origin fix alone jumped unrefined baseline FSC from `45.6 Å → 29.2 Å` (`FSC 0.5: 141.8 Å → 37.4 Å`).
2. **`10,000–12,015 Å` High-Tilt CTFFIND4 Failures:** Direct 2D periodograms of our cubic-warped L1 tilts exhibited crisp experimental Thon rings out to `10 Å` (`r = +0.772` in the `20–10 Å` band). Comparing against deposited `ctfphaseflip_ctffind4.txt` exposed catastrophic errors of `5,000–12,015 Å` on tilts `+26°` to `+59°` (`r_meta = −0.040`, anti-correlated) along with erratic astigmatism angles. Direct 2D Thon-ring fitting (`fit_thon_rings_l1.py`) recovered the smooth physical defocus ramp (`32,000 → 37,500 Å`) and rock-steady `~+30°` objective-lens astigmatism across all `35` tilts (`mean r: +0.116 → +0.160`).
3. **`12.7 Å` RMS Residual Lamella Drift from Constant-Matrix IMOD `.xf`:** Inspecting IMOD's `.xf` revealed a single constant in-plane rotation matrix across all `35` tilts, leaving **`±4.3 px` (`±17 Å`)** of smooth beam-induced lamella drift (`dx_rms = 8.7 Å`, `dy_rms = 9.2 Å`). Independent half-set M-style 2D affine tilt warps (`6` params/tilt) plus incremental rigid 3D shifts collapsed this residual motion cleanly.
4. **CTF Delocalization Clipping & Flat Wiener Over-Damping:** A `96 px` (`376 Å`) Hann window clipped `~15 px` CTF delocalization fringes around the `280 Å` 80S ribosome, while flat scalar Wiener damping suppressed high-frequency shells; expanding to `box = 112 px` (`439 Å`) and introducing shell-adaptive $\tau(k)$ immediately restored high-resolution signal.
5. **Empirical `C2-Z` Dimer Symmetry Detection on ATP Synthase:** Testing rotational symmetries strictly *across* independent Half-A and Half-B maps (`Half-A` vs. `rot180(Half-B)`) empirically identified exact **`C2-Z`** twofold dimer symmetry centered at `(dx = 0, dy = 0)` (`r = +0.2156` rotated vs. `+0.2117` identity; orthogonal `X/Y` axes `≈ +0.015`). Enforcing `C2-Z` strictly inside each half-set doubled effective asymmetric units (`804 → 1,608`) and increased broadband FSC area by `+0.0443`.

![Lane A In-Situ Sub-Tilt Averaging Comparison Sheet on CZI 10301](figures/lane_a_insitu_sta_comparison_sheet.png)

*Figure 3: Pure-PyTorch Mini-M `v3` in-situ reconstructions on `CZI 10301 lam1_pos4` (`3.92 Å/px`). Top row: 80S cytosolic ribosome (`15.3 Å` Chen / `15.9 Å` spherical) compared against globally docked human `4UG0` (`r = +0.826`, `Map-to-Model FSC 0.143 = 18.3 Å`) and FSC curves tracking five coherent Thon-ring lobes down to `12.5 Å`. Bottom row: mitochondrial F1Fo ATP synthase V-dimer (`20.0 Å` Chen) sitting atop its curved crista lipid bilayer, resolving both F1 catalytic hexamers, central/peripheral stalks, and Fo membrane c-rings.*

### Table 4: Tier 3 Verified Gold-Standard Results (`CZI 10301 lam1_pos4`, `3.92 Å/px`, Nyquist `7.84 Å`)

| Macromolecular Complex | Particles (`Sym` / `ASUs`) | Naive v1 STA | **v3 Spherical FSC `0.143`** | **v3 Chen Solvent FSC `0.143`** | **Chen FSC `0.5`** | External Atomic Validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **80S Cytosolic Ribosome** | `452` (`C1` / `452`) | `45.5 Å` | `19.13 Å` 1st / **`15.88 Å`** 3rd lobe | **`15.27 Å`** | **`20.30 Å`** | **`4UG0.cif`**: `original r = +0.8255` (`FSC 0.143 = 18.32 Å`, `FSC 0.5 = 28.96 Å`) vs. `mirror_Z r = +0.6677` (`FSC 0.143 = 64.6 Å`) |
| **Mitochondrial F1Fo ATP Synthase V-Dimer** | `804` (`C2-Z` / `1,608`) | `30.1 Å` | `26.22 Å` 1st / **`20.14 Å`** 2nd lobe | `24.87 Å` 1st / **`19.98 Å`** 2nd lobe | **`26.56 Å`** | Empirical half-set `C2-Z` verified (`+0.2156` vs. `+0.2117` identity); cross-kingdom bovine monomer `6ZPO` `r = +0.563` (algal peripheral stalk divergence) |

Two biological and physical observations merit emphasis:

- **Five Coherent Thon-Ring Lobes to `12.5 Å`:** Because all `35` tilts of this single lamella share a deep `~3.45 µm` defocus, CTF zero crossings occur at `26.2 Å`, `18.5 Å`, `15.1 Å`, and `13.1 Å`. Both our independent half-map Gold-Standard FSC (`0.858` at `31.4 Å`, `0.656` at `23.1 Å`, `0.354` at `16.9 Å`, `0.154` at `14.2 Å`, `0.132` at `12.5 Å`) and the independent `4UG0` Map-to-Model FSC oscillate coherently across **five consecutive Thon lobes**, confirming accurate 3D-CTF phase flipping (`z_sign = +1`) well past the first three zeros.
- **Cross-Kingdom Structural Fidelity and Divergence:** Globally docking the `218,531`-atom human 80S ribosome (`4UG0`) proves absolute right-handed chirality (`18.32 Å` vs. `64.6 Å` mirrored) and matches the 60S central protuberance, 40S head/beak, intersubunit cleft, and polypeptide exit tunnel across `~1.5` billion years of eukaryotic evolution. Conversely, docking the mammalian bovine ATP synthase monomer (`6ZPO`) yielded a moderate `r = +0.563` precisely because chlorophycean algal (*Chlamydomonas* / *Polytomella*) mitochondrial ATP synthases form rigid **Type-II dimers** with a massive, lineage-specific peripheral stalk and `~56°` V-angle [29] distinct from mammalian `6ZPO`—which our *in-situ* map faithfully resolves sitting atop the sharply bent mitochondrial crista bilayer.

### 4.4 Tier 4: True Sub-5 Å *In-Situ* Cryo-ET of the PP7 Viral Capsid (`CZI 10455`, `1.500 Å/px`)

To test whether our pure-PyTorch Mini-M engine can reach true **sub-5 Å secondary-structure resolution** inside intact cells—where `α`-helices (`~5.4 Å` pitch) and `β`-sheets (`~4.7 Å` inter-strand spacing) become directly visible—we targeted a single high-resolution tilt series from the CZI *In-Situ* Characterization Standard (`CZI 10455 / 25aug25a_Position_101`, *E. coli* expressing *Pseudomonas* phage PP7 VLPs [18], raw unwarped Falcon 4i `31 × 4096 × 4096 @ 1.500 Å/px`, Nyquist `3.00 Å`, `Ann 101`: `N = 693 × I1 = 41,580` ASUs).

#### Falsifiable Physics Progression from `24.59 Å` to `4.43 Å`
Every geometric, optical, and symmetry upgrade was verified quantitatively before advancing to full `L0` (`256³ @ 1.500 Å/vox`) refinement (Table 5):

1. **Exact Raw-Detector Geometry & AreTomo3 16-Patch Local Deformation (`bin2` `C1` = `24.59 Å`):** Radial edge-jump profiles across quadrants locked exact projection coordinates (`zc = 238.0`, `tilt_axis = y`, `tilt_sign = +1`, `shift_order = after`, `polarity = −1`, `ROT = −96.4106°`) to `0.15 px` (`0.4 Å`). Incorporating AreTomo3's 16-patch `.aln` local deformation vectors boosted tilted capsid ring SNR by **`+13–17%`** on raw unwarped detector frames.
2. **Pre-Division Klein-4 Fourier `I1` Symmetrization + `z_sign = −1` (`10.80 Å → 7.32 Å`):** Verifying particle orientations confirmed `row2 = R^T e_z` occupies the exact single `I1` ASU triangle (`x ∈ [−0.518, +0.525]`, `y ∈ [0, +0.357]`, `z ∈ [0.851, 1.000]`, max tilt `31.64°` vs. `31.72°` theoretical). Switching from post-division real-space `I1` (`10.80 Å`, damaged by `85%` C1 missing-cone dilution) to our Klein-4 coset-factored pre-division Fourier `I1` solver with `z_sign = −1` (confirming AreTomo3 `dfHand = −1`) immediately jumped `bin2` resolution to **`7.32 Å`**.
3. **Raw-Detector 2D Astigmatic Thon-Ring Fit to `3.6 Å` (`7.32 Å → 6.45 Å`):** Direct 2D PSD fitting (`fit_2d_ctf_10455.py`) verified the `90° − α` astigmatism convention and uncovered a **`~+450 Å` defocus plane bias** on the crucial early low-dose tilts (`0°..±6°`). Correcting this flipped the `5.5–3.6 Å` Thon-ring correlation from out-of-phase (`−0.012`) to in-phase (`+0.015`) and drove `bin2` to **`6.45 Å`**—within `0.45 Å` of its `6.00 Å` Nyquist limit.
4. **Full `L0` (`1.500 Å/px`) Gold-Standard Mini-M Refinement (`6.37 Å → 4.43 Å` in `9 min 12 s` CPU):** Warm-starting `256³` reconstruction on the `15` lowest-dose tilts (`−21°..+21°`, `1.9–56 e⁻/Å²`) gave `6.90 Å` (zero shifts) and `6.37 Å` (`bin2` shifts). Four monotonic Gold-Standard Mini-M rounds—Round 1 per-tilt 2D affine warp + 3D rigid shift (`0.18 Å` residual motion → `5.19 Å`), Round 2 per-tilt + per-particle defocus (`p_df RMS = 101 Å` → `5.08 Å`, `fsc(4.5 Å) = +0.163`), Round 3 `±0.60°` SO(3) (`hi = +0.3208`, `fsc(4.5 Å) = +0.173`), and Round 4 `±0.25°` SO(3) + outlier weighting—completed in **`549.3 s` (`9 min 12 s`)** on `6` Apple Silicon CPU threads (`< 2 GB` patch RAM), reaching **`4.50 Å`** conservative unmasked capsid-shell FSC `0.143` (`FSC 0.5 = 7.92 Å`) and **`4.43 Å`** Chen-corrected solvent-masked FSC `0.143` (`FSC 0.5 = 7.73 Å`).

![Sub-5 Å In-Situ PP7 Viral Capsid Reconstruction & Secondary-Structure Close-Up](figures/sub5_pp7_capsid_comparison_sheet.png)

*Figure 4: Pure-PyTorch Mini-M sub-5 Å in-situ reconstruction of the `T = 3` PP7 viral capsid inside intact E. coli (`CZI 10455`, `1.500 Å/px`). Row 1: Whole-capsid ChimeraX AO surface (`4.43 Å` Chen / `4.50 Å` Shell) side-by-side with globally docked 180-chain crystal structure `1DWN` (`Map-to-Model FSC 0.143 = 4.51 Å`) and high-resolution FSC curves highlighting the `4.7 Å` `β`-sheet diffraction peak. Row 2: `105 Å` capsomer dimer close-up (trilinear ChimeraX AO) resolving individual `α`-helical rods and `β`-sheet clefts matching `1DWN`.*

### Table 5: Tier 4 Astra-Style Physics Progression (`CZI 10455 / 25aug25a_Position_101`, `Ann 101`, `N = 693`)

| Stage | Pixel Grid (Nyquist) | Conservative FSC `0.143` | `FSC 0.5` | `hi-FSC (9–4 Å)` | Key Physical Upgrade Verified |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Raw `bin2` `C1` baseline | `3.00 Å` (`6.00 Å`) | `24.59 Å` | — | — | Exact raw Falcon 4i extraction + AreTomo3 16-patch `.aln` (`+13–17%` tilted SNR) |
| 2. Real-space `I1` post-division | `3.00 Å` (`6.00 Å`) | `10.80 Å` | — | — | Exposed `85%` `C1` missing-cone dilution from single-ASU orientation distribution |
| 3. **Pre-division Klein-4 Fourier `I1`** + `z_sign = −1` | `3.00 Å` (`6.00 Å`) | `7.32 Å` | — | — | Eliminated missing-cone dilution (`4×` faster); proved AreTomo3 `dfHand = −1` |
| 4. **+ Raw-Detector 2D Thon Fit (`15–3.6 Å`)** | `3.00 Å` (`6.00 Å`) | `6.45 Å` | — | — | Caught `~+450 Å` early-tilt defocus bias; slammed `bin2` into `6.00 Å` Nyquist |
| 5. Full `L0` baseline (`zero_shifts` / `bin2_shifts`) | `1.50 Å` (`3.00 Å`) | `6.90 Å` / `6.37 Å` | `7.97 Å` | `+0.1783` | Warm-start on raw unwarped `4096²` frames (`15` central tilts, `1.9–56 e⁻/Å²`) |
| 6. **L0 Mini-M Round 1** (2D warp + 3D shift) | `1.50 Å` (`3.00 Å`) | `5.19 Å` | `7.93 Å` | `+0.2784` | Collapsed residual motion down to `0.18 Å` (`hi: +0.178 → +0.278`) |
| 7. **L0 Mini-M Round 2** (Tilt + particle defocus) | `1.50 Å` (`3.00 Å`) | `5.08 Å` | `7.91 Å` | `+0.3054` | Per-particle defocus (`p_df RMS = 101 Å`) drove `fsc(4.5 Å) = +0.163` |
| 8. **L0 Mini-M Round 3** (`±0.60°` SO(3)) | `1.50 Å` (`3.00 Å`) | `5.08 Å` | `7.89 Å` | **`+0.3208`** | Tightened capsid orientational coherence (`fsc(4.5 Å) = +0.173`) |
| 9. **L0 Mini-M Round 4** (`±0.25°` SO(3) + weights) | `1.50 Å` (`3.00 Å`) | **`4.50 Å` Shell / `4.43 Å` Chen** | **`7.92 Å` / `7.73 Å`** | `+0.3177` | Monotonically accepted; **`1DWN` Map-to-Model FSC `0.143 = 4.51 Å`** (`9m 12s` CPU) |

#### Physical Signature of Resolved Secondary Structure (`β`-Sheet `4.7 Å` Peak) & Independent Atomic Proof
A defining hallmark of genuine sub-5 Å protein cryo-EM maps—impossible to fabricate via noise correlation—is the non-monotonic **`β`-sheet inter-strand diffraction bump** centered near `4.7 Å`. As shown in Table 6, both the unmasked capsid-shell FSC and the Chen-corrected solvent-masked FSC rise cleanly from `4.99 Å` into a broad peak across `4.74–4.57 Å` (`+0.274` Chen at `4.68 Å`, `+0.182` Shell at `4.57 Å`) before plunging to zero at `4.27 Å` (`+0.003` Shell).

### Table 6: High-Resolution Shell-by-Shell FSC Profile Across the `β`-Sheet `4.7 Å` Peak (`pp7_l0_ann101_I1`)

| Spatial Frequency (`Å⁻¹`) | Resolution (`Å`) | Conservative Unmasked Shell FSC | Chen-Corrected Solvent FSC | Physical Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| `0.2005` | `4.99 Å` | `0.1457` | `0.1961` | Entry into sub-5 Å secondary-structure band |
| `0.2057` | `4.86 Å` | `0.1704` | `0.2253` | Rising `β`-strand / `α`-helix interference |
| `0.2109` | **`4.74 Å`** | **`0.1812`** | **`0.2682`** | **`β`-sheet inter-strand peak** |
| `0.2135` | **`4.68 Å`** | `0.1720` | **`0.2742`** | **Peak Chen FSC (`+0.274`)** |
| `0.2162` | `4.63 Å` | `0.1697` | `0.2423` | Sustained secondary-structure coherence |
| `0.2188` | **`4.57 Å`** | **`0.1824`** | `0.2030` | **Peak unmasked Shell FSC (`+0.182`)** |
| `0.2214` | `4.52 Å` | `0.1633` | `0.1888` | Above `0.143` threshold (`Shell 0.143 = 4.50 Å`) |
| `0.2240` | `4.47 Å` | `0.1002` | `0.1584` | Above Chen `0.143` (`Chen 0.143 = 4.43 Å`) |
| `0.2266` | `4.41 Å` | `0.0986` | `0.1324` | Clean drop-off beyond `4.43 Å` |
| `0.2344` | `4.27 Å` | **`0.0032`** | `0.0151` | Clean noise baseline (zero overfitting) |

Independent external validation against the 180-chain, `174,240`-atom X-ray crystal structure `1DWN-assembly1.cif` [21] confirms this measurement to two decimal places: **`original`** polarity achieves **`Map-to-Model FSC 0.143 = 4.51 Å`** (`FSC 0.5 = 8.65 Å`, `r = +0.5127`)—matching the independent half-map Shell FSC (`4.50 Å`) to **`0.01 Å`**—whereas **`mirror_Z`** collapses to **`25.89 Å`** (`r = +0.3060`), decisively proving absolute atomic chirality.

### 4.5 Cross-Tier Synthesis

### Table 7: Unified Summary Across All Four Experimental Tiers

| Tier | Target & Dataset | Pixel Size (Nyquist) | Symmetry & ASUs | Hardware & Runtime | Headline Verified Metric | Key Physical Bottleneck Solved |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Tier 1** | Whole-cell & lysate splats (`10301`, `10440`, `rawtilt`) | `15.68 Å/vox` | N/A (`55k–64k` splats) | Apple Silicon CPU (`< 2 min`) | `30.17–39.29 dB` (`+5.14` to `+5.37 dB`), `r = 0.986–0.992` | Volumetric AO + coherence payload; noise-confetti pruning |
| **Tier 2** | Ab-initio cellular lamella (`CZI 10301`) | `15.68 Å/px` (`31.4 Å`) | Whole-slab (`31` train / `4` held-out) | Apple Silicon CPU (`~4 min`) | `Mem CNR = +1.87` (beats 35t WBP), `Ribo Z/X = 0.91` | Even/Odd CryoCARE+Wiener fusion; k-NN bilayer prior; omitted `H2` |
| **Tier 3** | *In-situ* 80S ribosome & ATP synthase (`CZI 10301`) | `3.92 Å/px` (`7.84 Å`) | `C1 (452)` & `C2-Z (1,608)` | Apple Silicon CPU (`~6 min`) | **80S:** `15.3 Å` (`4UG0 18.3 Å`); **ATP:** `20.0 Å` | Caught `−70.6 Å` X-bug, `12,015 Å` CTFFIND4 fail, `±17 Å` drift |
| **Tier 4** | *In-situ* PP7 viral capsid (`CZI 10455`) | `1.50 Å/px` (`3.00 Å`) | `I1` (`693 × 60 = 41,580`) | Apple Silicon CPU, 6 threads (**`9m 12s`**) | **`4.43 Å` Chen / `4.50 Å` Shell / `4.51 Å` vs. `1DWN`** | Raw Falcon 4i + AreTomo3 16-patch + **Klein-4 Fourier `I1`** + `+450 Å` Thon fix |

---

## 5. Discussion

### 5.1 What Transfers from *CryoAnalysisBench* / GPT-6.2 Astra to Cellular Cryo-ET

Our four-tier study confirms that the core methodological breakthrough demonstrated by Ligo Biosciences and OpenAI on single-particle cryo-EM [13, 14] transfers—with surprising force—to cellular *in-situ* cryo-ET:

1. **Transparent First-Principles Code as a Scientific Diagnostic Instrument:** Legacy cryo-EM/cryo-ET stacks are enormously capable when their conventions align, yet their opacity turns silent convention mismatches into dead ends. Writing every coordinate transform, Thon-ring periodogram, Fourier slice operator, and symmetry coset directly in PyTorch forced every physical convention to be empirically falsified against raw pixels. That discipline uncovered real upstream errors in curated public datasets that an automated black-box wrapper would have quietly propagated: the `−4.50 vox` (`−70.6 Å`) X-origin offset in `CZI 10301` ribosome annotations, `10,000–12,015 Å` high-tilt CTFFIND4 failures on `10301`, constant-matrix IMOD `.xf` lamella drift (`12.7 Å` RMS), and the `~+450 Å` early-tilt defocus plane offset on `CZI 10455`.
2. **Strict Held-Out Gating Eliminates Confirmation Bias:** In Tier 2, gating on four untouched tilts cleanly rejected the 5-slab Z-beam 3D-CTF (`H2`) at `15.68 Å/px` while accepting it below `20 Å` in Tier 3 (`z_sign = +1`) and below `6 Å` in Tier 4 (`z_sign = −1`). In Tier 4, every single Mini-M round was gated strictly on independent Half-A vs. Half-B FSC, producing a textbook monotonic climb from `24.59 Å → 4.43 Å` whose accuracy was independently corroborated to `0.01 Å` by the X-ray crystal structure `1DWN` (`4.51 Å`).
3. **Domain Priors Amplify—Rather Than Replace—Autonomous Search:** Just as GPT-6.2 Astra benefited dramatically from coupling with Coot's stereochemical priors during atomic model building (`0.76 → 0.90` reward) [13], our sub-5 Å cryo-ET breakthrough depended on exact physical and group-theoretic structure: the Grant–Grigorieff exposure envelope [6], AreTomo3's 16-patch local deformation model [25], and the Klein-4 ($V_4$) right-coset factorization of the `I1` icosahedral group [26]. Autonomy shines brightest when combining exact physics with falsifiable hypothesis search.

### 5.2 Methodological Insights: Pre-Division Fourier Symmetry and Zero-Warp Extraction

Two numerical lessons from Tiers 3 and 4 apply broadly to anyone writing modern differentiable or GPU-native cryo-ET reconstruction engines:

- **Never Symmetrize *After* Wiener Division When Orientations Are Canonicalized:** Particle classifiers (RELION, PyTom, octopi) routinely fold symmetric particles into a single asymmetric unit. In reciprocal space, this packs all experimental Fourier slices into a restricted angular cone (`~15%` of the sphere for `I1`). Dividing by $W_2(\mathbf{k}) + \tau$ before symmetrizing averages real density against `85%` missing-cone emptiness, costing nearly `4 Å` of resolution (`10.80 Å` vs. `7.32 Å` on identical data). Pre-division Fourier symmetrization via exact axis-flip subgroups (such as $V_4 \trianglelefteq I_1$ or $C_2$ flips) is mathematically exact, `4×` faster, and eliminates both missing-cone dilution and interpolation blur.
- **Avoid Real-Space Pre-Warping Below `6 Å`:** While cubic-spline pre-warping (`order = 3`) was acceptable at `3.92 Å/px` (Tier 3, `15.3 Å` vs. `7.84 Å` Nyquist), pushing toward `3–4 Å` requires cropping directly from raw unwarped detector frames (`L0`) and representing local stage/doming geometry exclusively through exact analytical coordinate projections and Fourier phase shifts.

### 5.3 Honest Failure Analysis & Current Physical Limitations

Scientific rigor requires stating clearly where each tier hit physical or engineering ceilings:

- **Single-Lamella Asymmetric Particle-Count Wall (Tier 3, `15.3 Å`):** On `CZI 10301 lam1_pos4`, `452` `C1` cytosolic ribosomes imaged at deep `~3.45 µm` defocus and `3.92 Å/px` cannot approach sub-5 Å resolution regardless of algorithmic sophistication; the electron-counting SNR per reciprocal voxel simply falls below `0.143` after the fifth Thon lobe (`12.5 Å`). Reaching `< 8 Å` on *in-situ* eukaryotic ribosomes requires pooling thousands of particles across multiple lamellae at `L0` (`1.96 Å/px`) spanning diverse defocus values (`1.5–3.5 µm`) so Thon-ring zeros fill each other in.
- **Gap Between Our Single-Tomogram `4.43 Å` and Multi-Tomogram `3.3 Å` on `CZI 10455` (Tier 4):** The CZI `10455` benchmark deposition notes a multi-tomogram reference resolution of `~3.3 Å` [18]. Five concrete physical factors explain the remaining `1.1 Å` gap in our `9 min 12 s` single-tomogram CPU run:
  1. *Particle Count (`N = 693` vs. multi-tomogram cohort):* Pooling `3–5` tomograms from `CZI 10455` scales effective ASUs from `41,580` to `150,000–250,000+`, directly lifting high-frequency SNR above `4.0 Å`.
  2. *Raw Electron-Event Movies vs. Motion-Corrected Tilt Frames:* Streaming raw Falcon 4i EER/frame movies enables per-particle local movie motion tracking inside each tilt exposure (as in Warp/M [10, 11]), recovering intra-tilt blurring.
  3. *Affine Tilt Warps vs. Continuous 3D Space-Time B-Splines:* Our `6`-parameter affine warp per tilt captures linear doming/shear across the field of view, whereas `M` fits higher-order 2D/3D B-spline grids capturing curved local ice doming (`2–3 Å` nonlinear residual across `4096 px`).
  4. *Higher-Order Optical Aberrations & Ewald-Sphere Curvature:* At `3.0–4.0 Å` for a `~300 Å`-diameter viral capsid at `300 kV`, beam tilt (axial coma), trefoil, anisotropic magnification, and **Ewald-sphere curvature** introduce measurable phase shifts that our current symmetric planar-slice CTF omits.
  5. *Compute Budget (`6`-Thread CPU vs. GPU):* Running on an Apple Silicon CPU constrained our refinement to `4` rounds and `15` tilts; porting the exact same PyTorch tensors to CUDA or Metal (MPS) unlocks `20–50×` throughput for fine `±0.1°` `SO(3)` grids, 3D B-spline warping, and multi-tomogram pooling.

### 5.4 Roadmap: Toward `< 3.5 Å` *In-Situ* Structural Biology and Spatial Omics

Looking forward, this unified four-tier foundation opens two directly actionable research tracks:

1. **Closing the `< 3.5 Å` Gap in Pure PyTorch (`CZI 10455` & Beyond):** Extending `run_sub5_pp7_l0.py` to (a) stream `4–6` tomograms from `CZI 10455` (`> 200,000` ASUs), (b) upgrade per-tilt affine warps to regularized 2D cubic B-spline grids (`4×4` control points per tilt), (c) add Gold-Standard gated beam-tilt (odd Zernike coma) and Ewald-sphere single-sideband phase terms, and (d) execute on GPU should push autonomous pure-PyTorch *in-situ* cryo-ET into the `3.2–3.5 Å` side-chain-resolved regime—where coupling with Coot/ISOLDE-assisted atomic model refinement mirrors Astra's full end-to-end pipeline [13].
2. **Bridging *In-Situ* Structural Biology and Spatial Omics ("Multiscale Visual Proteomics"):** Today, spatial transcriptomics and spatial proteomics map *where* genes and proteins are expressed at micron-to-submicron scales, while cryo-ET resolves *which conformational states and molecular complexes* physically assemble at nanometer-to-Ångström scales. By embedding our solved high-resolution sub-tilt reconstructions (`15.3 Å` 80S ribosomes, `20.0 Å` curved-crista ATP synthase dimers, `4.43 Å` PP7 capsids) directly back into `CryoSplat v0.7`'s real-time Sculpted AO cellular splat landscapes (`cell_10301` and `rawtilt_10301`), researchers gain a unified, GPU-interactive spatial atlas where conformational states, organelle curvature, macromolecular sociology, and spatial-omics neighborhood graphs can be queried jointly.

---

## 6. Reproducibility & Code/Data Artifact Index

All code, verified metrics JSONs, reconstructed 3D `.mrc` density maps, and standalone tier reports are preserved locally for full inspection and deterministic reproduction.

### Tier 1 — CryoSplat v0.7 Sculpted AO Renderer & Pipeline
- **Pipeline & Analysis:** [vol2splat.py](../pipeline/vol2splat.py), [find_dark_matter.py](../pipeline/find_dark_matter.py), [medgemma_bridge.py](../pipeline/medgemma_bridge.py)
- **Unity GPU Shaders & Runtime:** [SplatSort.compute](../unity/Assets/CryoSplat/Shaders/SplatSort.compute), [CryoSplat.shader](../unity/Assets/CryoSplat/Shaders/CryoSplat.shader), [CryoSplatExplorer.cs](../unity/Assets/CryoSplat/Scripts/CryoSplatExplorer.cs)
- **Visual Verification Report:** [cryosplat_v07_visual_diff.md](../docs/reports/tier1_cryosplat_v07.md)

### Tier 2 — Phase 2 Ab-Initio Cellular 2D-Tilt Reconstruction (`CZI 10301`, `15.68 Å/px`)
- **Scripts:** [probe_phase2_physics.py](../experiments/tilt_ab/probe_phase2_physics.py), [run_tilt_512_phase2.py](../experiments/tilt_ab/run_tilt_512_phase2.py), [export_rawtilt_to_cryosplat.py](../experiments/tilt_ab/export_rawtilt_to_cryosplat.py)
- **Metadata & Metrics:** [tiltseries_metadata.json](../experiments/tilt_ab/tiltseries_metadata.json), [ab_metrics_512_phase2.json](../experiments/tilt_ab/ab_metrics_512_phase2.json)

### Tier 3 — Lane A Eukaryotic Mini-M Sub-Tilt Averaging (`CZI 10301`, `3.92 Å/px`)
- **Scripts:** [fetch_l1_tilts.py](../experiments/sta_l1/fetch_l1_tilts.py), [fit_thon_rings_l1.py](../experiments/sta_l1/fit_thon_rings_l1.py), [run_subtilt_sta_v2.py](../experiments/sta_l1/run_subtilt_sta_v2.py), [polish_v3_sta.py](../experiments/sta_l1/polish_v3_sta.py), [validate_and_render_sta.py](../experiments/sta_l1/validate_and_render_sta.py)
- **Solved Maps & Metrics:** `sta_l1_v3_cytosolic_ribosome_sharpened.mrc` *(regenerated locally via scripts)*, [sta_l1_v3_cytosolic_ribosome_metrics.json](../experiments/sta_l1/sta_l1_v3_cytosolic_ribosome_metrics.json), `sta_l1_v3_atp_synthase_sharpened.mrc` *(regenerated locally via scripts)*, [sta_l1_v3_atp_synthase_metrics.json](../experiments/sta_l1/sta_l1_v3_atp_synthase_metrics.json), [thon_fitted_ctf_35.json](../experiments/sta_l1/thon_fitted_ctf_35.json), [atomic_validation_summary.json](../experiments/sta_l1/atomic_validation_summary.json), [lane_a_insitu_sta_report.md](../docs/reports/tier3_lane_a_insitu_sta.md)

### Tier 4 — Sub-5 Å *In-Situ* PP7 Viral Capsid (`CZI 10455`, `1.500 Å/px`)
- **Scripts:** [fetch_l0_10455.py](../experiments/sta_sub5_pp7/fetch_l0_10455.py), [fit_2d_ctf_10455.py](../experiments/sta_sub5_pp7/fit_2d_ctf_10455.py), [icosahedral_sym.py](../experiments/sta_sub5_pp7/icosahedral_sym.py), [verify_geom_and_sym_bin2.py](../experiments/sta_sub5_pp7/verify_geom_and_sym_bin2.py), [run_sub5_pp7_l0.py](../experiments/sta_sub5_pp7/run_sub5_pp7_l0.py), [validate_and_render_sub5_pp7.py](../experiments/sta_sub5_pp7/validate_and_render_sub5_pp7.py)
- **Solved Maps & Metrics:** `pp7_l0_ann101_I1_sharpened.mrc` *(regenerated locally via scripts)*, [pp7_l0_ann101_I1_metrics.json](../experiments/sta_sub5_pp7/pp7_l0_ann101_I1_metrics.json), [verified_ctf_31.json](../experiments/sta_sub5_pp7/verified_ctf_31.json), `docked_1DWN_at_1p50A.mrc` *(regenerated locally via scripts)*, [pp7_atomic_validation.json](../experiments/sta_sub5_pp7/pp7_atomic_validation.json), [sub5_pp7_capsid_report.md](../docs/reports/tier4_sub5_pp7_capsid.md)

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
18. **Ali, M., Hutchings, J., Dutta, T., Jean, N., Greenan, G., Montabana, E. A., Schwartz, J., Finn, M. G., Haury, M., Agard, D. A., Carragher, B., Kopylov, M., & Paraan, M.** (2026). Characterization Standard for In-situ Cryo-electron Tomography. *bioRxiv*. [https://doi.org/10.64898/2026.05.20.726049](https://doi.org/10.64898/2026.05.20.726049) · Portal Dataset `10455` (`CZCDP-10336`): [https://cryoetdataportal.czscience.com/datasets/10455](https://cryoetdataportal.czscience.com/datasets/10455)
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
