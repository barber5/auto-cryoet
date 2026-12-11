#!/usr/bin/env python3
"""
Compile docs/technical_monograph.md into a publication-grade HTML document with
native STIX Two MathML Core equations and a crisp vector SVG architecture diagram,
ready for headless Chrome --print-to-pdf rendering.
"""
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "technical_monograph.md"
HTML_PATH = Path("/tmp/auto_cryoet_monograph.html")
PDF_PATH = ROOT / "docs" / "auto-cryoet_technical_monograph.pdf"
REPO_URL = "https://github.com/barber5/auto-cryoet/blob/main/"

# ── Hand-crafted pure-vector SVG for the 4-Tier Architecture Diagram ─────────
ARCHITECTURE_SVG = """
<figure class="fig fig-arch">
<svg viewBox="0 0 960 455" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;background:#ffffff;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0e7490"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/>
    </marker>
    <filter id="shadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#0f172a" flood-opacity="0.08"/>
    </filter>
  </defs>

  <!-- Top Banner Input -->
  <rect x="145" y="10" width="670" height="44" rx="7" fill="#0f2942" filter="url(#shadow)"/>
  <text x="480" y="29" text-anchor="middle" fill="#ffffff" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="12.2" font-weight="700">CZI CryoET Portal Inputs: Public Tilts + Portal Alignments &amp; Starting Poses (10301, 10440, 10455)</text>
  <text x="480" y="45" text-anchor="middle" fill="#bae6fd" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8">Pure-PyTorch Local Solvers (Zero Local RELION/Warp/M) · Portal IMOD/AreTomo3 &amp; Picks · External PDBs (4UG0, 6ZPO, 1DWN)</text>

  <!-- Fan-out connectors -->
  <path d="M 480 54 L 480 72 M 120 72 L 840 72" stroke="#334155" stroke-width="1.5" fill="none"/>
  <path d="M 120 72 L 120 88" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
  <path d="M 360 72 L 360 88" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
  <path d="M 600 72 L 600 88" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
  <path d="M 840 72 L 840 88" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- ═══ TIER 1 ═══ -->
  <rect x="14" y="92" width="212" height="350" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="14" y="92" width="212" height="32" rx="8" fill="#1e3a5f"/>
  <rect x="14" y="114" width="212" height="10" fill="#1e3a5f"/>
  <text x="120" y="112" text-anchor="middle" fill="#ffffff" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="11.5" font-weight="700">TIER 1 · 3D Visualization</text>

  <rect x="26" y="138" width="188" height="72" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1" filter="url(#shadow)"/>
  <text x="120" y="156" text-anchor="middle" fill="#0f2942" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.5" font-weight="700">CryoSplat v0.7 (Unity 6)</text>
  <text x="120" y="172" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">96 B GPU Splat Payload</text>
  <text x="120" y="186" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Volumetric AO · Coherence</text>
  <text x="120" y="200" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Curvature · Fleck Pruning</text>

  <path d="M 120 210 L 120 242" stroke="#334155" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="26" y="246" width="188" height="62" rx="6" fill="#fefce8" stroke="#eab308" stroke-width="1"/>
  <text x="120" y="264" text-anchor="middle" fill="#854d0e" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10" font-weight="700">Visual &amp; Density Gate</text>
  <text x="120" y="280" text-anchor="middle" fill="#713f12" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2">PSNR + Pearson r vs Volume</text>
  <text x="120" y="294" text-anchor="middle" fill="#713f12" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2">Dark Matter Consensus (9/9)</text>

  <path d="M 120 308 L 120 340" stroke="#0e7490" stroke-width="1.5" marker-end="url(#arr-teal)"/>

  <rect x="26" y="344" width="188" height="84" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="120" y="362" text-anchor="middle" fill="#155e75" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.5" font-weight="700">Post-Pruning Rescore</text>
  <text x="120" y="378" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="600">cell_10301: +3.50 dB raw</text>
  <text x="120" y="393" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="600">lysate_10440: +8.69 dB raw</text>
  <text x="120" y="408" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">rawtilt_10301: r = 0.9876</text>
  <text x="120" y="421" text-anchor="middle" fill="#475569" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6">Volumetric fit separate from AO</text>

  <!-- ═══ TIER 2 ═══ -->
  <rect x="254" y="92" width="212" height="350" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="254" y="92" width="212" height="32" rx="8" fill="#1e3a5f"/>
  <rect x="254" y="114" width="212" height="10" fill="#1e3a5f"/>
  <text x="360" y="112" text-anchor="middle" fill="#ffffff" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="11.5" font-weight="700">TIER 2 · Ab-Initio (15.68 Å)</text>

  <rect x="266" y="138" width="188" height="72" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1" filter="url(#shadow)"/>
  <text x="360" y="156" text-anchor="middle" fill="#0f2942" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.5" font-weight="700">2D-Tilt Cellular Solver</text>
  <text x="360" y="172" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Even↔Odd CryoCARE + Wiener</text>
  <text x="360" y="186" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">k-NN Bilayer Manifold Prior</text>
  <text x="360" y="200" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Charbonnier + Tilt Shift/Gain</text>

  <path d="M 360 210 L 360 242" stroke="#334155" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="266" y="246" width="188" height="62" rx="6" fill="#fefce8" stroke="#eab308" stroke-width="1"/>
  <text x="360" y="264" text-anchor="middle" fill="#854d0e" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10" font-weight="700">Validation Tilt Gate</text>
  <text x="360" y="280" text-anchor="middle" fill="#713f12" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1">4 Train-Excluded Tilts [2,11,23,32]</text>
  <text x="360" y="294" text-anchor="middle" fill="#b45309" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9" font-weight="600">Rejected H2 Z-CTF (±0.0002)</text>

  <path d="M 360 308 L 360 340" stroke="#0e7490" stroke-width="1.5" marker-end="url(#arr-teal)"/>

  <rect x="266" y="344" width="188" height="84" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="360" y="362" text-anchor="middle" fill="#155e75" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.4" font-weight="700">Top 3DGS: p2a_shift</text>
  <text x="360" y="378" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="600">p2a_shift 4.955 vs H1c 5.058</text>
  <text x="360" y="393" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">Mem CNR +1.87 · Ribo Z/X 0.91</text>
  <text x="360" y="408" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">8/8 Annotated Box Contrast</text>
  <text x="360" y="421" text-anchor="middle" fill="#475569" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6">WBP keeps Mem AUC 0.895</text>

  <!-- Dashed feed from Tier 2 Outcome back to Tier 1 -->
  <path d="M 266 392 L 218 392" stroke="#0891b2" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arr-teal)"/>

  <!-- ═══ TIER 3 ═══ -->
  <rect x="494" y="92" width="212" height="350" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="494" y="92" width="212" height="32" rx="8" fill="#0f4c5c"/>
  <rect x="494" y="114" width="212" height="10" fill="#0f4c5c"/>
  <text x="600" y="112" text-anchor="middle" fill="#ffffff" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="11.5" font-weight="700">TIER 3 · Lane A STA (3.92 Å)</text>

  <rect x="506" y="138" width="188" height="72" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1" filter="url(#shadow)"/>
  <text x="600" y="156" text-anchor="middle" fill="#0f2942" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.5" font-weight="700">Pure-PyTorch Mini-M (L1)</text>
  <text x="600" y="172" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Direct 35-Tilt 2D Thon Fitter</text>
  <text x="600" y="186" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">M-Style 2D Affine Tilt Warps</text>
  <text x="600" y="200" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5">Local 3D-CTF · Empirical C2-Z</text>

  <path d="M 600 210 L 600 242" stroke="#334155" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="506" y="246" width="188" height="62" rx="6" fill="#fefce8" stroke="#eab308" stroke-width="1"/>
  <text x="600" y="264" text-anchor="middle" fill="#854d0e" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10" font-weight="700">Half-Map + PDB Gate</text>
  <text x="600" y="280" text-anchor="middle" fill="#b45309" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9" font-weight="600">−70.6 Å Ribo X-Offset</text>
  <text x="600" y="294" text-anchor="middle" fill="#b45309" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9" font-weight="600">CTF &amp; ±17 Å Motion Residuals</text>

  <path d="M 600 308 L 600 340" stroke="#0e7490" stroke-width="1.5" marker-end="url(#arr-teal)"/>

  <rect x="506" y="344" width="188" height="84" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
  <text x="600" y="362" text-anchor="middle" fill="#155e75" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.5" font-weight="700">CZI 10301 Eukaryotic Maps</text>
  <text x="600" y="378" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="600">80S Ribo: 15.27 Å (5 Thon lobes)</text>
  <text x="600" y="393" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">4UG0: r = +0.826 (18.32 Å)</text>
  <text x="600" y="408" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="600">ATP: 24.87 Å 1st / 19.98 Å 2nd</text>
  <text x="600" y="421" text-anchor="middle" fill="#475569" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6">C2-Z verified (1,608 ASUs)</text>

  <!-- ═══ TIER 4 ═══ -->
  <rect x="734" y="92" width="212" height="350" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <rect x="734" y="92" width="212" height="32" rx="8" fill="#0f766e"/>
  <rect x="734" y="114" width="212" height="10" fill="#0f766e"/>
  <text x="840" y="112" text-anchor="middle" fill="#ffffff" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="11.5" font-weight="700">TIER 4 · Sub-5 Å (1.50 Å)</text>

  <rect x="746" y="138" width="188" height="72" rx="6" fill="#ffffff" stroke="#14b8a6" stroke-width="1" filter="url(#shadow)"/>
  <text x="840" y="156" text-anchor="middle" fill="#134e4a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.4" font-weight="700">Zero-Warp Klein-4 Mini-M</text>
  <text x="840" y="172" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">Raw Falcon 4i + AreTomo3 16-Pt</text>
  <text x="840" y="186" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">Pre-Div Klein-4 (V4 &lt; I1) Sym</text>
  <text x="840" y="200" text-anchor="middle" fill="#334155" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4">4 Local L0 Mini-M Rounds</text>

  <path d="M 840 210 L 840 242" stroke="#334155" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="746" y="246" width="188" height="62" rx="6" fill="#fefce8" stroke="#eab308" stroke-width="1"/>
  <text x="840" y="264" text-anchor="middle" fill="#854d0e" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10" font-weight="700">Controls + 1DWN Gate</text>
  <text x="840" y="280" text-anchor="middle" fill="#b45309" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9" font-weight="600">Shuffle Control: 20.50 Å (−0.026)</text>
  <text x="840" y="294" text-anchor="middle" fill="#b45309" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9" font-weight="600">Sym-Only 1DWN: 4.48 / 8.60 Å</text>

  <path d="M 840 308 L 840 340" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arr-teal)"/>

  <rect x="746" y="344" width="188" height="84" rx="6" fill="#ccfbf1" stroke="#0f766e" stroke-width="1.5"/>
  <text x="840" y="362" text-anchor="middle" fill="#115e59" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.4" font-weight="700">CZI 10455 PP7 Capsid</text>
  <text x="840" y="378" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="700">6.90 → 4.501 Å Shell</text>
  <text x="840" y="393" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="700">4.435 Å Chen · 6.34/4.56 Box</text>
  <text x="840" y="408" text-anchor="middle" fill="#0f172a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1">4.7 Å Band Peak (+0.274 Chen)</text>
  <text x="840" y="421" text-anchor="middle" fill="#134e4a" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6">41,580 ASUs · 9m 12s L0 CPU</text>
</svg>
<figcaption><strong>Architecture Overview:</strong> Unified four-tier pure-PyTorch cryo-ET program spanning interactive whole-cell 3D Gaussian splatting (Tier 1) and 2D-tilt cellular reconstruction (Tier 2) through eukaryotic sub-tilt averaging (Tier 3) and sub-5 Å local sub-tilt refinement (Tier 4), evaluated with explicit multi-mask FSCs, orientation-shuffle negative controls, and external atomic structures.</figcaption>
</figure>
"""

# ── Exact STIX Two MathML Core replacements for all 12 Display Equations ─────
# Uses stretchy="false" on argument parens and Unicode Mathematical Bold (𝐤, 𝐬)
# so Chrome's native MathML Core matches publication TeX typography.
DISPLAY_EQUATIONS = [
    # Eq 1: Forward Model
    (
        r'\hat{I}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}(\mathbf{k}_\perp)',
        """<div class="eq-row"><math display="block">
          <msub><mover><mi>I</mi><mo>^</mo></mover><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub>
          <mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mo>=</mo>
          <msub><mtext>CTF</mtext><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub>
          <mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mspace width="0.18em"/><msub><mi>D</mi><mi>t</mi></msub>
          <mrow><mo stretchy="false">(</mo><mo stretchy="false">‖</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">‖</mo><mo stretchy="false">)</mo></mrow>
          <mspace width="0.18em"/><msup><mi>e</mi><mrow><mo>−</mo><mn>2</mn><mi>π</mi><mi>i</mi><mspace width="0.1em"/><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo>⋅</mo><msub><mi>&#x1D42C;</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub></mrow></msup>
          <mspace width="0.18em"/><mover><mi>V</mi><mo>^</mo></mover>
          <mrow><mo>(</mo><msubsup><mi>R</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow><mo>⊤</mo></msubsup>
          <mrow><mo>[</mo><mtable><mtr><mtd><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub></mtd></mtr><mtr><mtd><mn>0</mn></mtd></mtr></mtable><mo>]</mo></mrow><mo>)</mo></mrow>
          <mo>+</mo>
          <msub><mover><mi>ϵ</mi><mo>^</mo></mover><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub>
          <mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow><mo>,</mo>
        </math><span class="eq-num">(1)</span></div>""",
    ),
    # Eq 2: Astigmatic 3D-CTF defocus
    (
        r'\Delta z_{p,t}(\phi) = \frac{\Delta z_{1,t} + \Delta z_{2,t}}{2}',
        """<div class="eq-row"><math display="block">
          <mi>Δ</mi><msub><mi>z</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><mi>ϕ</mi><mo stretchy="false">)</mo></mrow>
          <mo>=</mo>
          <mfrac><mrow><mi>Δ</mi><msub><mi>z</mi><mrow><mn>1</mn><mo>,</mo><mi>t</mi></mrow></msub><mo>+</mo><mi>Δ</mi><msub><mi>z</mi><mrow><mn>2</mn><mo>,</mo><mi>t</mi></mrow></msub></mrow><mn>2</mn></mfrac>
          <mo>+</mo>
          <mfrac><mrow><mi>Δ</mi><msub><mi>z</mi><mrow><mn>1</mn><mo>,</mo><mi>t</mi></mrow></msub><mo>−</mo><mi>Δ</mi><msub><mi>z</mi><mrow><mn>2</mn><mo>,</mo><mi>t</mi></mrow></msub></mrow><mn>2</mn></mfrac>
          <mspace width="0.14em"/><mi>cos</mi><mrow><mo stretchy="false">(</mo><mn>2</mn><mo stretchy="false">(</mo><mi>ϕ</mi><mo>−</mo><msub><mi>α</mi><mi>t</mi></msub><mo stretchy="false">)</mo><mo stretchy="false">)</mo></mrow>
          <mo>+</mo><msub><mi>s</mi><mi>z</mi></msub><mspace width="0.12em"/><msub><mi>z</mi><mtext>beam</mtext></msub><mrow><mo stretchy="false">(</mo><mi>p</mi><mo>,</mo><mi>t</mi><mo stretchy="false">)</mo></mrow>
          <mo>+</mo><mi>δ</mi><mi>Δ</mi><msub><mi>z</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>,</mo>
        </math><span class="eq-num">(2)</span></div>""",
    ),
    # Eq 3: Wave aberration phase
    (
        r'\chi_{p,t}(\mathbf{k}_\perp) = -\pi \lambda',
        """<div class="eq-row"><math display="block">
          <msub><mi>χ</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mo>=</mo><mo>−</mo><mi>π</mi><mi>λ</mi><mspace width="0.14em"/><mi>Δ</mi><msub><mi>z</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><mi>ϕ</mi><mo stretchy="false">)</mo></mrow><mspace width="0.12em"/><msup><mi>k</mi><mn>2</mn></msup>
          <mo>+</mo><mfrac><mi>π</mi><mn>2</mn></mfrac><mspace width="0.12em"/><msub><mi>C</mi><mi>s</mi></msub><msup><mi>λ</mi><mn>3</mn></msup><msup><mi>k</mi><mn>4</mn></msup><mo>,</mo>
        </math><span class="eq-num">(3)</span></div>""",
    ),
    # Eq 4: CTF
    (
        r'\text{CTF}_{p,t}(\mathbf{k}_\perp) = -\sqrt{1 - w^2}',
        """<div class="eq-row"><math display="block">
          <msub><mtext>CTF</mtext><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mo>=</mo><mo>−</mo><msqrt><mrow><mn>1</mn><mo>−</mo><msup><mi>w</mi><mn>2</mn></msup></mrow></msqrt><mspace width="0.14em"/><mi>sin</mi><msub><mi>χ</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mo>−</mo><mi>w</mi><mspace width="0.14em"/><mi>cos</mi><msub><mi>χ</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow><mo>.</mo>
        </math><span class="eq-num">(4)</span></div>""",
    ),
    # Eq 5: Grant-Grigorieff
    (
        r'N_{\text{crit}}(k) = 0.245',
        """<div class="eq-row"><math display="block">
          <msub><mi>N</mi><mtext>crit</mtext></msub><mrow><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mo>=</mo><mn>0.245</mn><mspace width="0.1em"/><msup><mi>k</mi><mrow><mo>−</mo><mn>1.665</mn></mrow></msup><mo>+</mo><mn>2.81</mn><mo>,</mo>
          <mspace width="2em"/>
          <msub><mi>D</mi><mi>t</mi></msub><mrow><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mo>=</mo><mi>exp</mi><mrow><mo>(</mo><mo>−</mo><mfrac><msub><mi>d</mi><mi>t</mi></msub><mrow><mn>2</mn><mspace width="0.1em"/><msub><mi>N</mi><mtext>crit</mtext></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow></mfrac><mo>)</mo></mrow><mo>.</mo>
        </math><span class="eq-num">(5)</span></div>""",
    ),
    # Eq 6: Wiener accumulation
    (
        r'F(\mathbf{k}) = \sum_{p,t} W_{p,t}',
        """<div class="eq-row"><math display="block">
          <mi>F</mi><mrow><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <munder><mo>∑</mo><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></munder>
          <msub><mi>W</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow>
          <mspace width="0.14em"/><msup><mi>e</mi><mrow><mo>+</mo><mn>2</mn><mi>π</mi><mi>i</mi><mspace width="0.1em"/><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo>⋅</mo><msub><mi>&#x1D42C;</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub></mrow></msup>
          <mspace width="0.14em"/><msub><mover><mi>I</mi><mo>^</mo></mover><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></msub><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow><mo>,</mo>
          <mspace width="1.8em"/>
          <msub><mi>W</mi><mn>2</mn></msub><mrow><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <munder><mo>∑</mo><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow></munder>
          <msubsup><mi>W</mi><mrow><mi>p</mi><mo>,</mo><mi>t</mi></mrow><mn>2</mn></msubsup><mrow><mo stretchy="false">(</mo><msub><mi>&#x1D424;</mi><mo>⊥</mo></msub><mo stretchy="false">)</mo></mrow><mo>.</mo>
        </math><span class="eq-num">(6)</span></div>""",
    ),
    # Eq 7: Shell-adaptive Wiener
    (
        r'\hat{V}(\mathbf{k}) = \frac{F(\mathbf{k})}{W_2(\mathbf{k})',
        """<div class="eq-row"><math display="block">
          <mover><mi>V</mi><mo>^</mo></mover><mrow><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <mfrac><mrow><mi>F</mi><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mrow><msub><mi>W</mi><mn>2</mn></msub><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo><mo>+</mo><mi>τ</mi><mo stretchy="false">(</mo><mo stretchy="false">‖</mo><mi>&#x1D424;</mi><mo stretchy="false">‖</mo><mo stretchy="false">)</mo></mrow></mfrac><mo>.</mo>
        </math><span class="eq-num">(7)</span></div>""",
    ),
    # Eq 8: Pre-division symmetry
    (
        r'\hat{V}_G(\mathbf{k}) = \frac{\sum_{g \in G} F(g\mathbf{k})}',
        """<div class="eq-row"><math display="block">
          <msub><mover><mi>V</mi><mo>^</mo></mover><mi>G</mi></msub><mrow><mo stretchy="false">(</mo><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <mfrac><mrow><munder><mo>∑</mo><mrow><mi>g</mi><mo>∈</mo><mi>G</mi></mrow></munder><mi>F</mi><mo stretchy="false">(</mo><mi>g</mi><mi>&#x1D424;</mi><mo stretchy="false">)</mo></mrow><mrow><munder><mo>∑</mo><mrow><mi>g</mi><mo>∈</mo><mi>G</mi></mrow></munder><msub><mi>W</mi><mn>2</mn></msub><mo stretchy="false">(</mo><mi>g</mi><mi>&#x1D424;</mi><mo stretchy="false">)</mo><mo>+</mo><msub><mi>τ</mi><mi>G</mi></msub><mo stretchy="false">(</mo><mo stretchy="false">‖</mo><mi>&#x1D424;</mi><mo stretchy="false">‖</mo><mo stretchy="false">)</mo></mrow></mfrac><mo>.</mo>
        </math><span class="eq-num">(8)</span></div>""",
    ),
    # Eq 9: Klein-4 group
    (
        r'V_4 = \big\{\text{diag}(+1,+1,+1)',
        """<div class="eq-row"><math display="block">
          <msub><mi>V</mi><mn>4</mn></msub><mo>=</mo>
          <mo stretchy="false">{</mo><mtext>diag</mtext><mo stretchy="false">(</mo><mo>+</mo><mn>1</mn><mo>,</mo><mo>+</mo><mn>1</mn><mo>,</mo><mo>+</mo><mn>1</mn><mo stretchy="false">)</mo><mo>,</mo><mspace width="0.3em"/>
          <mtext>diag</mtext><mo stretchy="false">(</mo><mo>+</mo><mn>1</mn><mo>,</mo><mo>−</mo><mn>1</mn><mo>,</mo><mo>−</mo><mn>1</mn><mo stretchy="false">)</mo><mo>,</mo><mspace width="0.3em"/>
          <mtext>diag</mtext><mo stretchy="false">(</mo><mo>−</mo><mn>1</mn><mo>,</mo><mo>+</mo><mn>1</mn><mo>,</mo><mo>−</mo><mn>1</mn><mo stretchy="false">)</mo><mo>,</mo><mspace width="0.3em"/>
          <mtext>diag</mtext><mo stretchy="false">(</mo><mo>−</mo><mn>1</mn><mo>,</mo><mo>−</mo><mn>1</mn><mo>,</mo><mo>+</mo><mn>1</mn><mo stretchy="false">)</mo><mo stretchy="false">}</mo>
          <mo>&lt;</mo><msub><mi>I</mi><mn>1</mn></msub><mo>,</mo>
        </math><span class="eq-num">(9)</span></div>""",
    ),
    # Eq 10: Right-coset partition
    (
        r'I_1 = \bigsqcup_{j=1}^{15} V_4\, g_j.',
        """<div class="eq-row"><math display="block">
          <msub><mi>I</mi><mn>1</mn></msub><mo>=</mo>
          <munderover><mo>⊔</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mn>15</mn></munderover>
          <msub><mi>V</mi><mn>4</mn></msub><mspace width="0.16em"/><msub><mi>g</mi><mi>j</mi></msub><mo>.</mo>
        </math><span class="eq-num">(10)</span></div>""",
    ),
    # Eq 11: Chen et al. FSC_true
    (
        r'\text{FSC}_{\text{true}}(k) = \frac{\text{FSC}_{t}(k) - \text{FSC}_{n}(k)}',
        """<div class="eq-row"><math display="block">
          <msub><mtext>FSC</mtext><mtext>true</mtext></msub><mrow><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <mfrac><mrow><msub><mtext>FSC</mtext><mi>t</mi></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo><mo>−</mo><msub><mtext>FSC</mtext><mi>n</mi></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mrow><mn>1</mn><mo>−</mo><msub><mtext>FSC</mtext><mi>n</mi></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow></mfrac>
          <mspace width="1.2em"/><mtext>for</mtext><mspace width="0.4em"/><mi>k</mi><mo>&gt;</mo><msub><mi>k</mi><mtext>rand</mtext></msub><mo>,</mo>
        </math><span class="eq-num">(11)</span></div>""",
    ),
    # Eq 12: Rosenthal-Henderson C_ref
    (
        r'C_{\text{ref}}(k) = \sqrt{\frac{2\,\text{FSC}_{\text{true}}(k)}',
        """<div class="eq-row"><math display="block">
          <msub><mi>C</mi><mtext>ref</mtext></msub><mrow><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
          <msqrt><mfrac><mrow><mn>2</mn><mspace width="0.12em"/><msub><mtext>FSC</mtext><mtext>true</mtext></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow><mrow><mn>1</mn><mo>+</mo><msub><mtext>FSC</mtext><mtext>true</mtext></msub><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo></mrow></mfrac></msqrt><mo>,</mo>
        </math><span class="eq-num">(12)</span></div>""",
    ),
]


def latex_inline_to_html(expr: str) -> str:
    """Convert inline LaTeX snippets cleanly to typographic HTML/Unicode math."""
    s = expr.strip()
    # Exact special phrases first
    exact_map = {
        r'V(\mathbf{r}) \in \mathbb{R}': '<i>V</i>(<b>r</b>) &isin; &#8477;',
        r'\mathbf{r} = (x, y, z)^\top': '<b>r</b> = (<i>x</i>, <i>y</i>, <i>z</i>)<sup>&top;</sup>',
        r'\hat{V}(\mathbf{k}) = \mathcal{F}_{3\text{D}}[V](\mathbf{k})': '<i>V&#770;</i>(<b>k</b>) = &#8497;<sub>3D</sub>[<i>V</i>](<b>k</b>)',
        r'I_{p,t}(\mathbf{u})': '<i>I</i><sub><i>p</i>,<i>t</i></sub>(<b>u</b>)',
        r'\mathbf{k}_\perp = (k_x, k_y)^\top': '<b>k</b><sub>&perp;</sub> = (<i>k</i><sub><i>x</i></sub>, <i>k</i><sub><i>y</i></sub>)<sup>&top;</sup>',
        r'R_{p,t} \in \text{SO}(3)': '<i>R</i><sub><i>p</i>,<i>t</i></sub> &isin; SO(3)',
        r'\mathbf{s}_{p,t} \in \mathbb{R}^2': '<b>s</b><sub><i>p</i>,<i>t</i></sub> &isin; &#8477;<sup>2</sup>',
        r'\hat{\epsilon}_{p,t}': '<i>&epsilon;&#770;</i><sub><i>p</i>,<i>t</i></sub>',
        r'U = 300\text{ kV}': '<i>U</i> = 300 kV',
        r'C_s = 2.7\text{ mm}': '<i>C</i><sub><i>s</i></sub> = 2.7 mm',
        r'\lambda = 0.019687\text{ Å}': '&lambda; = 0.019687 &Aring;',
        r'k = \|\mathbf{k}_\perp\|': '<i>k</i> = &#8214;<b>k</b><sub>&perp;</sub>&#8214;',
        r'\phi = \text{atan2}(k_y, k_x)': '&phi; = atan2(<i>k</i><sub><i>y</i></sub>, <i>k</i><sub><i>x</i></sub>)',
        r'(\Delta z_{1,t}, \Delta z_{2,t})': '(&Delta;<i>z</i><sub>1,<i>t</i></sub>, &Delta;<i>z</i><sub>2,<i>t</i></sub>)',
        r'\alpha_t': '&alpha;<sub><i>t</i></sub>',
        r'z_{\text{beam}}(p,t)': '<i>z</i><sub>beam</sub>(<i>p</i>, <i>t</i>)',
        r'\delta \Delta z_{p,t}': '&delta;&Delta;<i>z</i><sub><i>p</i>,<i>t</i></sub>',
        r's_z \in \{+1, -1\}': '<i>s</i><sub><i>z</i></sub> &isin; {+1, &minus;1}',
        r'\chi_{p,t}(\mathbf{k}_\perp)': '&chi;<sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>)',
        r'd_t': '<i>d</i><sub><i>t</i></sub>',
        r'\text{e}^-/\text{Å}^2': 'e<sup>&minus;</sup>/&Aring;<sup>2</sup>',
        r'B(k)': '<i>B</i>(<i>k</i>)',
        r'|\text{CTF}(\mathbf{k}_\perp; \Delta z_1, \Delta z_2, \alpha)|^2': '|CTF(<b>k</b><sub>&perp;</sub>; &Delta;<i>z</i><sub>1</sub>, &Delta;<i>z</i><sub>2</sub>, &alpha;)|<sup>2</sup>',
        r'e^{-2\pi i\,\mathbf{k}_\perp \cdot \mathbf{s}_{p,t}}': '<i>e</i><sup>&minus;2&pi;<i>i</i> <b>k</b><sub>&perp;</sub>&middot;<b>s</b><sub><i>p</i>,<i>t</i></sub></sup>',
        r'\hat{I}_{p,t}(\mathbf{k}_\perp)': '<i>I&#770;</i><sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>)',
        r'W_{p,t}(\mathbf{k}_\perp) = \omega_{p}\,\text{CTF}_{p,t}(\mathbf{k}_\perp)\,D_t(\|\mathbf{k}_\perp\|)': '<i>W</i><sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>) = &omega;<sub><i>p</i></sub> CTF<sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>) <i>D</i><sub><i>t</i></sub>(&#8214;<b>k</b><sub>&perp;</sub>&#8214;)',
        r'\omega_p': '&omega;<sub><i>p</i></sub>',
        r'\mathbf{k} = R_{p,t}^\top[\mathbf{k}_\perp, 0]^\top': '<b>k</b> = <i>R</i><sub><i>p</i>,<i>t</i></sub><sup>&top;</sup>[<b>k</b><sub>&perp;</sub>, 0]<sup>&top;</sup>',
        r'F(\mathbf{k})': '<i>F</i>(<b>k</b>)',
        r'W_2(\mathbf{k})': '<i>W</i><sub>2</sub>(<b>k</b>)',
        r'\tau': '&tau;',
        r'D_t^2(k)': '<i>D</i><sub><i>t</i></sub><sup>2</sup>(<i>k</i>)',
        r'\tau(k) = \gamma\,\overline{W_2}(k)': '&tau;(<i>k</i>) = &gamma; <span style="text-decoration:overline"><i>W</i></span><sub>2</sub>(<i>k</i>)',
        r'V_4': '<i>V</i><sub>4</sub>',
        r'g \in G': '<i>g</i> &isin; <i>G</i>',
        r'|G| = 60': '|<i>G</i>| = 60',
        r'I_1': '<i>I</i><sub>1</sub>',
        r'\hat{V}(-\mathbf{k}) = \hat{V}^*(\mathbf{k})': '<i>V&#770;</i>(&minus;<b>k</b>) = <i>V&#770;</i><sup>*</sup>(<b>k</b>)',
        r'(F, W_2)': '(<i>F</i>, <i>W</i><sub>2</sub>)',
        r'\hat{V}_{\text{half}}': '<i>V&#770;</i><sub>half</sub>',
        r'\hat{P}_{p,t}(\mathbf{k}_\perp) = \text{CTF}_{p,t}\,D_t\,\hat{V}_{\text{half}}(R_{p,t}^\top[\mathbf{k}_\perp,0]^\top)': '<i>P&#770;</i><sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>) = CTF<sub><i>p</i>,<i>t</i></sub> <i>D</i><sub><i>t</i></sub> <i>V&#770;</i><sub>half</sub>(<i>R</i><sub><i>p</i>,<i>t</i></sub><sup>&top;</sup>[<b>k</b><sub>&perp;</sub>, 0]<sup>&top;</sup>)',
        r'\Delta \mathbf{u}_{p,t}': '&Delta;<b>u</b><sub><i>p</i>,<i>t</i></sub>',
        r'\mathbf{w}_t(x,y) = A_t [x, y]^\top + \mathbf{b}_t': '<b>w</b><sub><i>t</i></sub>(<i>x</i>, <i>y</i>) = <i>A</i><sub><i>t</i></sub>[<i>x</i>, <i>y</i>]<sup>&top;</sup> + <b>b</b><sub><i>t</i></sub>',
        r'(\Delta X_p, \Delta Y_p, \Delta Z_p)': '(&Delta;<i>X</i><sub><i>p</i></sub>, &Delta;<i>Y</i><sub><i>p</i></sub>, &Delta;<i>Z</i><sub><i>p</i></sub>)',
        r'\delta \Delta z_t': '&delta;&Delta;<i>z</i><sub><i>t</i></sub>',
        r'\delta \Delta z_p': '&delta;&Delta;<i>z</i><sub><i>p</i></sub>',
        r'\sum_{\mathbf{k}_\perp} \text{Re}\!\big[\hat{I}_{p,t}^*(\mathbf{k}_\perp)\,\hat{P}_{p,t}(\mathbf{k}_\perp; \Delta z + \delta)\big]': '&sum;<sub><b>k</b><sub>&perp;</sub></sub> Re[<i>I&#770;</i><sub><i>p</i>,<i>t</i></sub><sup>*</sup>(<b>k</b><sub>&perp;</sub>) <i>P&#770;</i><sub><i>p</i>,<i>t</i></sub>(<b>k</b><sub>&perp;</sub>; &Delta;<i>z</i> + &delta;)]',
        r'\text{FSC}_t': 'FSC<sub><i>t</i></sub>',
        r'\text{FSC}_n': 'FSC<sub><i>n</i></sub>',
        r'k_{\text{rand}}': '<i>k</i><sub>rand</sub>',
        r'C_{\text{ref}}': '<i>C</i><sub>ref</sub>',
        r'\tau(k)': '&tau;(<i>k</i>)',
        r'W_2(\mathbf{k}) + \tau': '<i>W</i><sub>2</sub>(<b>k</b>) + &tau;',
        r'V_4 \trianglelefteq I_1': '<i>V</i><sub>4</sub> &lt; <i>I</i><sub>1</sub>',
        r'V_4 < I_1': '<i>V</i><sub>4</sub> &lt; <i>I</i><sub>1</sub>',
        r'I_1 \cong A_5': '<i>I</i><sub>1</sub> &cong; <i>A</i><sub>5</sub>',
        r'A_5': '<i>A</i><sub>5</sub>',
        r'C_2': '<i>C</i><sub>2</sub>',
    }
    if s in exact_map:
        return f'<span class="im">{exact_map[s]}</span>'
    # Single italic variable fallback
    if re.fullmatch(r'[A-Za-z]', s):
        return f'<span class="im"><i>{s}</i></span>'
    raise ValueError(f"Unmapped inline math: {s!r}")


def format_inline(text: str) -> str:
    """Format markdown inline elements (code, links, bold, italic, math)."""
    # 1. Extract code spans to protect them
    tokens = []
    def stash(html_str: str) -> str:
        idx = len(tokens)
        tokens.append(html_str)
        return f"\x00TOK{idx}\x00"

    def repl_code(m):
        return stash(f"<code>{html.escape(m.group(1))}</code>")
    text = re.sub(r'`([^`]+)`', repl_code, text)

    # 2. Extract inline math $...$
    def repl_math(m):
        return stash(latex_inline_to_html(m.group(1)))
    text = re.sub(r'\$([^\$]+)\$', repl_math, text)

    # 3. Extract markdown links [label](url)
    def repl_link(m):
        lbl = format_inline(m.group(1))
        url = m.group(2).strip()
        if url.startswith("../"):
            url = REPO_URL + url[3:]
        elif not url.startswith(("http://", "https://", "#")):
            url = REPO_URL + "docs/" + url
        return stash(f'<a href="{html.escape(url)}">{lbl}</a>')
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', repl_link, text)

    # 4. Escape HTML chars in remaining plain text & unescape markdown \_
    text = text.replace(r'\_', '_')
    text = html.escape(text)

    # 5. Bold + Italic, Bold, Italic
    text = re.sub(r'\*\*\*(.+?)\*\*\*', r'<strong><em>\1</em></strong>', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\*(.+?)\*', r'<em>\1</em>', text)

    # 6. Restore stashed tokens
    for _ in range(3):
        text = re.sub(r'\x00TOK(\d+)\x00', lambda m: tokens[int(m.group(1))], text)
    return text


def render_table(lines: list[str]) -> str:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    headers = rows[0]
    align_spec = rows[1]
    aligns = []
    for a in align_spec:
        a = a.strip()
        if a.startswith(":") and a.endswith(":"):
            aligns.append("center")
        elif a.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    body = rows[2:]
    out = ['<div class="tbl-wrap"><table><thead><tr>']
    for h, al in zip(headers, aligns):
        out.append(f'<th style="text-align:{al}">{format_inline(h)}</th>')
    out.append('</tr></thead><tbody>')
    for r in body:
        out.append('<tr>')
        for c, al in zip(r, aligns):
            out.append(f'<td style="text-align:{al}">{format_inline(c)}</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return "".join(out)


def parse_monograph(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    out = []
    i = 0
    n = len(lines)
    in_abstract = False
    in_refs = False
    title_text = ""

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Skip horizontal rules (we use clean section spacing)
        if stripped == "---":
            if in_abstract:
                out.append("</div>")
                in_abstract = False
            i += 1
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Title H1 + Masthead metadata lines
        if stripped.startswith("# ") and not title_text:
            title_text = stripped[2:].strip()
            meta_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("---"):
                if lines[i].strip():
                    meta_lines.append(lines[i].strip())
                i += 1
            out.append('<header class="masthead">')
            out.append('<div class="kicker">TECHNICAL MONOGRAPH &middot; COMPUTATIONAL STRUCTURAL BIOLOGY &amp; INSPECTABLE SCIENTIFIC COMPUTING</div>')
            out.append(f'<h1>{format_inline(title_text)}</h1>')
            out.append('<div class="meta-bar">')
            out.append('<span><strong>Author:</strong> Rick Barber</span> &middot; ')
            out.append('<span><strong>Repository:</strong> <a href="https://github.com/barber5/auto-cryoet">github.com/barber5/auto-cryoet</a></span> &middot; ')
            out.append('<span><strong>Date:</strong> December 2026 (Rev. 2)</span>')
            out.append('</div>')
            out.append('<div class="meta-sub">')
            out.append('<span><strong>CZI CryoET Datasets:</strong> <code>10301</code>, <code>10440</code>, <code>10455</code></span> &nbsp;|&nbsp; ')
            out.append('<span><strong>RCSB PDB Atomic Standards:</strong> <code>4UG0</code> (80S Ribosome), <code>6ZPO</code> (F1Fo ATP Synthase), <code>1DWN</code> (PP7 Capsid)</span>')
            out.append('</div>')
            # KPI Highlight Strip
            out.append("""
            <div class="kpi-grid">
              <div class="kpi"><div class="kpi-val">+3.5–8.7 dB</div><div class="kpi-lbl">Tier 1 · CryoSplat v0.7<br/>Post-pruning payload vs v0.6</div></div>
              <div class="kpi"><div class="kpi-val">0.91 Z/X</div><div class="kpi-lbl">Tier 2 · 3DGS p2a_shift<br/>Mem CNR +1.87 · H1c 5.058</div></div>
              <div class="kpi"><div class="kpi-val">15.3 / 24.9 Å</div><div class="kpi-lbl">Tier 3 · 80S &amp; ATP Dimer<br/>ATP 2nd lobe 20.0 Å · 4UG0 0.83</div></div>
              <div class="kpi kpi-hi"><div class="kpi-val">6.90 → 4.50 Å</div><div class="kpi-lbl">Tier 4 · PP7 Shell (4.435 Chen)<br/>4.48 / 8.60 Å vs 1DWN · Shuf 20.5 Å</div></div>
            </div>
            """)
            out.append('</header>')
            continue

        # H2 headings
        if stripped.startswith("## "):
            if in_abstract:
                out.append("</div>")
                in_abstract = False
            h2 = stripped[3:].strip()
            if h2 == "Abstract":
                out.append('<div class="abstract-box"><div class="abstract-title">Abstract</div>')
                in_abstract = True
            elif h2.startswith("7. References"):
                in_refs = True
                out.append(f'<h2 class="refs-heading">{format_inline(h2)}</h2>')
            else:
                out.append(f'<h2>{format_inline(h2)}</h2>')
            i += 1
            continue

        # H3 headings (including Table captions styled cleanly)
        if stripped.startswith("### "):
            h3 = stripped[4:].strip()
            if h3.startswith("Table "):
                out.append(f'<div class="tbl-caption">{format_inline(h3)}</div>')
            else:
                out.append(f'<h3>{format_inline(h3)}</h3>')
            i += 1
            continue

        # H4 headings
        if stripped.startswith("#### "):
            out.append(f'<h4>{format_inline(stripped[5:].strip())}</h4>')
            i += 1
            continue

        # Mermaid code block -> replace with pure-vector SVG!
        if stripped.startswith("```mermaid"):
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            out.append(ARCHITECTURE_SVG)
            continue

        # Display Math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$"):
            inner = stripped[2:-2].strip()
            matched = False
            for needle, mathml in DISPLAY_EQUATIONS:
                if needle in inner:
                    out.append(mathml)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unmapped display equation: {inner}")
            i += 1
            continue

        # Embedded Figure + italic caption on next non-empty line
        img_m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', stripped)
        if img_m:
            alt = img_m.group(1)
            rel_src = img_m.group(2).strip()
            abs_src = (MD_PATH.parent / rel_src).resolve()
            cap = ""
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith("*Figure "):
                cap = lines[j].strip().strip("*")
                i = j + 1
            else:
                i += 1
            out.append(
                f'<figure class="fig">'
                f'<img src="file://{abs_src}" alt="{html.escape(alt)}"/>'
                f'<figcaption>{format_inline(cap)}</figcaption>'
                f'</figure>'
            )
            continue

        # GitHub Alert Callout (> [!NOTE] ...)
        if stripped.startswith("> [!"):
            kind = re.sub(r'^>\s*\[!([A-Z]+)\].*$', r'\1', stripped)
            body_lines = []
            i += 1
            while i < n and lines[i].strip().startswith(">"):
                body_lines.append(re.sub(r'^>\s?', '', lines[i].strip()))
                i += 1
            out.append(
                f'<aside class="callout callout-{kind.lower()}">'
                f'<div class="callout-badge">{kind}</div>'
                f'<p>{format_inline(" ".join(body_lines))}</p>'
                f'</aside>'
            )
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            out.append(render_table(tbl_lines))
            continue

        # Ordered list (supports nested sub-items like 1. ... 2. ... under a bullet!)
        if re.match(r'^\d+\.\s+', stripped):
            cls = ' class="refs-list"' if in_refs else ''
            out.append(f'<ol{cls}>')
            while i < n and re.match(r'^\d+\.\s+', lines[i].strip()):
                item = re.sub(r'^\d+\.\s+', '', lines[i].strip())
                out.append(f'<li>{format_inline(item)}</li>')
                i += 1
            out.append('</ol>')
            continue

        # Unordered list (including nested numbered sub-items in Section 5.3)
        if stripped.startswith("- "):
            out.append('<ul>')
            while i < n and (lines[i].strip().startswith("- ") or re.match(r'^\s+\d+\.\s+', lines[i])):
                if lines[i].strip().startswith("- "):
                    item = lines[i].strip()[2:]
                    i += 1
                    sub_items = []
                    while i < n and re.match(r'^\s+\d+\.\s+', lines[i]):
                        sub_items.append(re.sub(r'^\s+\d+\.\s+', '', lines[i]))
                        i += 1
                    if sub_items:
                        sub_html = "<ol class='sub-ol'>" + "".join(
                            f"<li>{format_inline(si)}</li>" for si in sub_items
                        ) + "</ol>"
                        out.append(f'<li>{format_inline(item)}{sub_html}</li>')
                    else:
                        out.append(f'<li>{format_inline(item)}</li>')
                else:
                    i += 1
            out.append('</ul>')
            continue

        # Regular paragraph
        para = [stripped]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(
            ("#", "|", "- ", "> ", "```", "$$", "![", "---")
        ) and not re.match(r'^\d+\.\s+', lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        out.append(f'<p>{format_inline(" ".join(para))}</p>')

    if in_abstract:
        out.append("</div>")
    return title_text, "\n".join(out)


CSS = """
@page {
  size: letter;
  margin: 0.72in 0.72in 0.78in 0.72in;
  @top-left {
    content: "DIRECT PURE-PYTORCH SUB-TILT CRYO-ET";
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 7.2pt;
    letter-spacing: 0.06em;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @top-right {
    content: "auto-cryoet Technical Monograph";
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 7.2pt;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @bottom-left {
    content: "github.com/barber5/auto-cryoet";
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 7.5pt;
    font-weight: 600;
    color: #334155;
  }
}

@page :first {
  margin-top: 0.55in;
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
}

* { box-sizing: border-box; }

body {
  font-family: "STIX Two Text", "Charter", "Georgia", serif;
  font-size: 9.7pt;
  line-height: 1.46;
  color: #1e293b;
  margin: 0;
  padding: 0;
  text-rendering: optimizeLegibility;
}

a { color: #0e7490; text-decoration: none; }

/* Masthead */
.masthead {
  border-top: 3.5pt solid #0f2942;
  padding-top: 8pt;
  margin-bottom: 10pt;
}
.kicker {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 7.4pt;
  font-weight: 700;
  letter-spacing: 0.1em;
  color: #0e7490;
  margin-bottom: 4pt;
}
.masthead h1 {
  font-family: "STIX Two Text", "Charter", Georgia, serif;
  font-size: 15.6pt;
  line-height: 1.18;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 5pt 0;
}
.meta-bar {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 8.3pt;
  color: #334155;
  margin-bottom: 2.5pt;
}
.meta-sub {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 7.8pt;
  color: #475569;
  padding-bottom: 8pt;
  border-bottom: 0.8pt solid #cbd5e1;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 7pt;
  margin-top: 8pt;
}
.kpi {
  background: #f8fafc;
  border: 0.75pt solid #cbd5e1;
  border-top: 2.5pt solid #1e3a5f;
  border-radius: 4pt;
  padding: 5.5pt 6.5pt;
  text-align: center;
}
.kpi-hi {
  background: #f0fdfa;
  border-color: #99f6e4;
  border-top-color: #0f766e;
}
.kpi-val {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 13pt;
  font-weight: 800;
  color: #0f2942;
  line-height: 1.15;
}
.kpi-hi .kpi-val { color: #0f766e; }
.kpi-lbl {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 7pt;
  line-height: 1.26;
  color: #475569;
  margin-top: 2pt;
}

/* Abstract Box */
.abstract-box {
  background: #f8fafc;
  border-left: 3pt solid #0f2942;
  border-top: 0.5pt solid #e2e8f0;
  border-right: 0.5pt solid #e2e8f0;
  border-bottom: 0.5pt solid #e2e8f0;
  border-radius: 0 5pt 5pt 0;
  padding: 7.5pt 11pt 5.5pt 11pt;
  margin-bottom: 8pt;
}
.abstract-title {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 8.4pt;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #0f2942;
  margin-bottom: 3.5pt;
}
.abstract-box p, .abstract-box li {
  font-size: 8.15pt;
  line-height: 1.3;
  margin-bottom: 3pt;
}
.abstract-box ol { margin: 3pt 0 4pt 14pt; padding: 0; }
.abstract-box li { margin-bottom: 2.5pt; }

/* Headings */
h2 {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 12.6pt;
  font-weight: 700;
  color: #0f2942;
  border-bottom: 1.1pt solid #0f2942;
  padding-bottom: 3pt;
  margin: 16pt 0 8pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 10.4pt;
  font-weight: 700;
  color: #1e3a5f;
  margin: 12pt 0 5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h4 {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 9.4pt;
  font-weight: 700;
  color: #0e7490;
  margin: 9pt 0 3.5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}

p {
  margin: 0 0 6.5pt 0;
  text-align: justify;
  hyphens: auto;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 3pt 0 8pt 17pt;
  padding: 0;
}
li {
  margin-bottom: 4pt;
  text-align: justify;
}
.sub-ol {
  margin: 4pt 0 3pt 16pt;
}

code {
  font-family: "SF Mono", "Menlo", monospace;
  font-size: 8pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 0.8pt 3pt;
  border-radius: 2.5pt;
}

/* Inline & Display Math (STIX Two Math) */
.im {
  font-family: "STIX Two Math", "STIX Two Text", serif;
  white-space: nowrap;
}
.eq-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: #f8fafc;
  border-left: 2pt solid #cbd5e1;
  padding: 6pt 10pt;
  margin: 7pt 0 8.5pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.eq-row math {
  flex: 1;
  font-family: "STIX Two Math", "STIXGeneral", math;
  font-size: 10.4pt;
  color: #0f172a;
}
.eq-num {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 8.6pt;
  color: #64748b;
  margin-left: 10pt;
  white-space: nowrap;
}

/* Figures */
.fig {
  margin: 9pt 0 10pt 0;
  padding: 6pt;
  background: #ffffff;
  border: 0.75pt solid #cbd5e1;
  border-radius: 5pt;
  break-inside: avoid;
  page-break-inside: avoid;
}
.fig img {
  display: block;
  max-width: 100%;
  max-height: 6.15in;
  width: auto;
  height: auto;
  margin: 0 auto;
  border-radius: 3pt;
}
.fig figcaption {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 8pt;
  line-height: 1.36;
  color: #334155;
  margin-top: 6pt;
  text-align: left;
}
.fig-arch {
  padding: 6pt 6pt 7pt 6pt;
}

/* Tables (Booktabs style) */
.tbl-caption {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 8.8pt;
  font-weight: 700;
  color: #0f2942;
  margin: 10pt 0 4pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
.tbl-wrap {
  margin: 0 0 11pt 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 7.3pt;
  line-height: 1.3;
}
thead { display: table-header-group; }
tbody tr { break-inside: avoid; page-break-inside: avoid; }
thead th {
  background: #0f2942;
  color: #ffffff;
  font-weight: 600;
  padding: 4pt 4.5pt;
  border-bottom: 1.2pt solid #0f2942;
}
tbody td {
  padding: 3.5pt 4.5pt;
  border-bottom: 0.45pt solid #e2e8f0;
  vertical-align: top;
}
tbody tr:nth-child(even) { background: #f8fafc; }
tbody tr:last-child td { border-bottom: 1.1pt solid #0f2942; }
table code { font-size: 6.9pt; padding: 0.4pt 2pt; }
thead th code { background: rgba(255, 255, 255, 0.16); color: #ffffff; }

/* Callout */
.callout {
  background: #f0f9ff;
  border-left: 3pt solid #0284c7;
  border-radius: 0 4pt 4pt 0;
  padding: 7pt 10pt;
  margin: 8pt 0 10pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.callout-badge {
  font-family: -apple-system, "Helvetica Neue", sans-serif;
  font-size: 7.4pt;
  font-weight: 800;
  letter-spacing: 0.08em;
  color: #0369a1;
  margin-bottom: 2.5pt;
}
.callout p {
  font-size: 8.8pt;
  margin: 0;
  color: #0f172a;
}

/* References */
.refs-heading {
  break-before: auto;
}
.refs-list {
  font-size: 7.45pt;
  line-height: 1.31;
  margin-left: 18pt;
  color: #334155;
}
.refs-list li {
  margin-bottom: 2.1pt;
  text-align: left;
  break-inside: avoid;
}
"""


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    title, body_html = parse_monograph(md_text)
    clean_title = re.sub(r'\*+', '', title)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(clean_title)}</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Wrote {HTML_PATH} ({len(full_html):,} bytes)")

    if "--render" in sys.argv:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--user-data-dir=/tmp/chrome_pdf_profile",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            f"file://{HTML_PATH}",
        ]
        subprocess.run(cmd, check=True)
        print(f"Rendered PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
