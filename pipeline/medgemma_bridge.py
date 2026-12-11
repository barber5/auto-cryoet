#!/usr/bin/env python3
"""
medgemma_bridge.py — Local Multimodal AI Lab Partner & CZI Copick Export Server for CryoSplat.

Supports native Apple Silicon MLX (`mlx-vlm` + MedGemma 2 E4B 6-bit/4-bit) as primary
local inference backend, with automatic fallback to local Ollama or deterministic
quantitative biophysics.

Endpoints on http://127.0.0.1:8765:
  - GET  /health         -> checks MLX MedGemma 2 & Ollama availability + loaded model status
  - POST /analyze_pick   -> multimodal Cryo-ET slice(s) (XY or XY+XZ+YZ) + 3D morphology +
                            specimen/membrane context -> grounded structural biology hypotheses
  - POST /steer_scene    -> NLI4VolVis natural-language 3D scene steering -> structured JSON
                            shader/camera/dataset commands for CryoSplat.app
  - POST /export_copick  -> writes citizen-science 3D picks into official CZI Copick JSON format

Usage:
  python3 pipeline/medgemma_bridge.py
"""

import base64
import datetime
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = ROOT / "exports"
COPICK_DIR = EXPORT_DIR / "copick_picks"
COPICK_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MEDGEMMA_OLLAMA_MODEL = os.environ.get("MEDGEMMA_MODEL", "medgemma2")
PREFERRED_MLX_MODELS = [
    os.environ.get("MEDGEMMA_MLX_MODEL", "").strip(),
    "nativ-community/medgemma-2-E4B-it-6bit",
    "nativ-community/medgemma-2-E4B-it-4bit",
    "Xylolabs/medgemma-2-E4B-it-MLX-6bit",
    "Xylolabs/medgemma-2-E4B-it-MLX-4bit",
]

# Physical macromolecule reference priors (RCSB PDB / CZI CryoET Data Portal 10301 & 10440)
BIO_PRIORS = [
    {"name": "atp_synthase", "pdb": "6ZPO", "diameter_nm": 23.0, "mw_kda": 600, "shape": "F1Fo mushroom-shaped motor dimer lining curved mitochondrial cristae ridges"},
    {"name": "mitoribosome_55s", "pdb": "7QI4", "diameter_nm": 26.0, "mw_kda": 2700, "shape": "membrane-tethered mitochondrial ribosome inside cristae matrix"},
    {"name": "respirasome_supercomplex", "pdb": "5GPN", "diameter_nm": 22.0, "mw_kda": 1700, "shape": "transmembrane Complex I/III2/IV assembly embedded in inner cristae bilayer"},
    {"name": "cytosolic_ribosome_80s", "pdb": "4UG0", "diameter_nm": 28.0, "mw_kda": 4300, "shape": "large asymmetric two-subunit globule (60S+40S), very high electron density in cytosol"},
    {"name": "proteasome_26s", "pdb": "5GJR", "diameter_nm": 24.0, "mw_kda": 2500, "shape": "elongated barrel + regulatory caps (~15x40 nm) in cytosol"},
    {"name": "apo-ferritin", "pdb": "4V1W", "diameter_nm": 12.0, "mw_kda": 480, "shape": "hollow spherical 24-mer (high sphericity, bright ring in 2D slice)"},
    {"name": "beta-amylase", "pdb": "1FA2", "diameter_nm": 10.0, "mw_kda": 200, "shape": "compact globular tetramer"},
    {"name": "beta-galactosidase", "pdb": "6X1Q", "diameter_nm": 16.0, "mw_kda": 465, "shape": "elongated D2-symmetric tetramer"},
    {"name": "thyroglobulin", "pdb": "6SCJ", "diameter_nm": 22.0, "mw_kda": 660, "shape": "bi-lobed butterfly dimer"},
    {"name": "virus-like-particle", "pdb": "1DWN", "diameter_nm": 30.0, "mw_kda": 6000, "shape": "icosahedral hollow shell with crisp spherical rim"},
    {"name": "lipid-membrane", "pdb": "N/A", "diameter_nm": 5.0, "mw_kda": 0, "shape": "continuous planar/curved double-leaflet sheet (high planarity > 0.45)"},
]


class MLXMedGemmaRuntime:
    """Lazy-loading, thread-safe native Apple Silicon MLX-VLM runtime for MedGemma 2 E4B."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.processor = None
        self.config = None
        self.model_id: Optional[str] = None
        self.load_error: Optional[str] = None
        found = self._detect_cached_model()
        self.available_cached_id: Optional[str] = found[0] if found else None

    def _detect_cached_model(self) -> Optional[Tuple[str, str]]:
        hf_hub_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        for cand in PREFERRED_MLX_MODELS:
            if not cand:
                continue
            if Path(cand).exists():
                return cand, cand
            slug = "models--" + cand.replace("/", "--")
            snaps = hf_hub_cache / slug / "snapshots"
            if snaps.exists() and any(snaps.iterdir()):
                for snap in sorted(snaps.iterdir(), reverse=True):
                    if any(snap.glob("*.safetensors")):
                        return cand, str(snap)
        return None

    def status(self) -> Dict[str, Any]:
        if self.available_cached_id is None:
            found = self._detect_cached_model()
            self.available_cached_id = found[0] if found else None
        return {
            "cached_model": self.available_cached_id,
            "loaded": self.model is not None,
            "loaded_model": self.model_id,
            "error": self.load_error,
        }

    def ensure_loaded(self) -> Tuple[Any, Any, Any, str]:
        with self._lock:
            if self.model is not None and self.processor is not None and self.model_id:
                return self.model, self.processor, self.config, self.model_id

            found = self._detect_cached_model()
            if not found:
                raise RuntimeError("No cached MLX MedGemma 2 checkpoint found locally.")
            display_id, local_dir = found

            t0 = time.time()
            print(f"[mlx] Loading local MedGemma 2 E4B on Apple Silicon Metal: {display_id} ...")
            import mlx_vlm
            from mlx_vlm.utils import load_config

            model, processor = mlx_vlm.load(local_dir)
            config = load_config(local_dir)
            self.model = model
            self.processor = processor
            self.config = config
            self.model_id = display_id
            self.available_cached_id = display_id
            self.load_error = None
            print(f"[mlx] Ready in {time.time() - t0:.1f}s ({display_id})")
            return self.model, self.processor, self.config, self.model_id

    def generate(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        max_tokens: int = 380,
        temperature: float = 0.6,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        model, processor, config, model_id = self.ensure_loaded()
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        imgs = [p for p in (image_paths or []) if p and Path(p).exists()]
        formatted = apply_chat_template(
            processor,
            config,
            prompt,
            num_images=len(imgs),
            enable_thinking=enable_thinking,
        )

        with self._lock:
            t0 = time.time()
            result = mlx_vlm.generate(
                model,
                processor,
                formatted,
                image=imgs if imgs else None,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                verbose=False,
            )
            elapsed = time.time() - t0

        raw_text = result.text if hasattr(result, "text") else str(result)
        # Clean up Gemma 4 thought tags if present so Unity HUD displays crisp final synthesis
        clean = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", raw_text, flags=re.DOTALL).strip()
        clean = re.sub(r"<thought>.*?</thought>", "", clean, flags=re.DOTALL).strip()
        gen_tps = float(getattr(result, "generation_tps", 0.0) or 0.0)
        prompt_tps = float(getattr(result, "prompt_tps", 0.0) or 0.0)
        gen_tokens = int(getattr(result, "generation_tokens", 0) or 0)
        return {
            "text": clean or raw_text.strip(),
            "model": model_id,
            "elapsed_s": round(elapsed, 2),
            "generation_tps": round(gen_tps, 1),
            "prompt_tps": round(prompt_tps, 1),
            "generation_tokens": gen_tokens,
        }


MLX_RUNTIME = MLXMedGemmaRuntime()


def load_manifest() -> Dict[str, Any]:
    for name in ("cell_10301_manifest.json", "rawtilt_10301_manifest.json", "cryosplat_manifest.json"):
        p = EXPORT_DIR / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def probe_ollama() -> Dict[str, Any]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.0)
        if r.status_code == 200:
            models = [m.get("name", "") for m in r.json().get("models", [])]
            preferred = next((m for m in models if "medgemma" in m.lower()), None)
            if not preferred:
                preferred = next((m for m in models if "gemma" in m.lower()), None)
            return {"reachable": True, "models": models, "selected_model": preferred or MEDGEMMA_OLLAMA_MODEL}
    except Exception:
        pass
    return {"reachable": False, "models": [], "selected_model": MEDGEMMA_OLLAMA_MODEL}


def build_pick_prompt(req: Dict[str, Any], num_slices: int) -> str:
    priors_text = "\n".join(
        f"- {b['name']} (PDB {b['pdb']}): ~{b['diameter_nm']} nm, {b['mw_kda']} kDa — {b['shape']}"
        for b in BIO_PRIORS
    )
    slice_desc = (
        "three orthogonal 2D Cryo-ET slices (XY, XZ missing-wedge plane, and YZ)"
        if num_slices >= 3
        else "an orthogonal 2D Cryo-ET slice crop"
    )
    question = req.get("question") or (
        f"Inspect {slice_desc} centered on the selected 3D structure alongside its specimen context, "
        "physical size, Westin morphology tensor, and membrane proximity. Reply concisely in 3 bullet points: "
        "(1) Top 1-2 likely macromolecular complexes or assemblies (and whether it looks like real density vs missing-wedge streak), "
        "(2) How the visible slice morphology, diameter (nm), and membrane distance support or rule out candidates, and "
        "(3) One specific biological role this complex plays in this organelle/cell."
    )
    return (
        "You are CryoSplat's local structural biology & biomedical imaging co-pilot assisting a researcher "
        "exploring real experimental Cryo-ET tomograms from the CZI CryoET Data Portal.\n\n"
        f"Specimen & Tissue Context:\n"
        f"- Specimen: {req.get('specimen_title', 'Cryo-ET cellular tomogram')}\n"
        f"- Organism / Tissue: {req.get('specimen_tissue', 'Eukaryotic cell')}\n"
        f"- Reconstruction mode: {req.get('dataset_label', 'Volumetric 3DGS')}\n\n"
        f"Selected 3D Region Measurements:\n"
        f"- Original tomogram coordinate (Å): {req.get('orig_angstrom')}\n"
        f"- Normalized electron density: {req.get('density', 0):.3f}\n"
        f"- Westin morphology tensor: planarity={req.get('planarity', 0):.2f} (sheet/membrane), "
        f"linearity={req.get('linearity', 0):.2f} (filament), sphericity={req.get('sphericity', 0):.2f} (globule)\n"
        f"- Estimated physical diameter: ~{req.get('estimated_diameter_nm', 20):.1f} nm\n"
        f"- Compartment / membrane distance: {req.get('compartment_clue', 'unknown')}\n"
        f"- Nearest already-annotated CZI pick: {req.get('nearest_gt_class', 'none (unannotated Dark Matter candidate)')}\n\n"
        f"Reference Structural Priors:\n{priors_text}\n\n"
        f"Task: {question}"
    )


def decode_slice_images(req: Dict[str, Any]) -> List[str]:
    """Write any base64-encoded PNG slices (single XY or tri-plane XY/XZ/YZ) to temp files."""
    b64_list: List[str] = []
    if isinstance(req.get("slices_png_base64"), list):
        b64_list.extend([s for s in req["slices_png_base64"] if isinstance(s, str) and len(s) > 32])
    elif isinstance(req.get("slice_png_base64"), str) and len(req["slice_png_base64"]) > 32:
        b64_list.append(req["slice_png_base64"])

    paths: List[str] = []
    for idx, b64 in enumerate(b64_list[:4]):
        try:
            raw = base64.b64decode(b64)
            fd, path = tempfile.mkstemp(prefix=f"cryosplat_slice_{idx}_", suffix=".png")
            os.close(fd)
            Path(path).write_bytes(raw)
            paths.append(path)
        except Exception:
            pass
    return paths


def cleanup_temp_files(paths: List[str]) -> None:
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def query_medgemma_mlx_pick(req: Dict[str, Any]) -> Dict[str, Any]:
    paths = decode_slice_images(req)
    try:
        prompt = build_pick_prompt(req, len(paths))
        out = MLX_RUNTIME.generate(prompt, image_paths=paths, max_tokens=360, temperature=0.55)
        return out
    finally:
        cleanup_temp_files(paths)


def query_medgemma_mlx_steer(req: Dict[str, Any]) -> Dict[str, Any]:
    """NLI4VolVis natural-language 3D Cryo-ET scene steering via structured JSON output."""
    user_cmd = str(req.get("command", "")).strip()
    state = req.get("current_state", {})
    dm_list = req.get("dark_matter_summary", [])

    steer_prompt = (
        "You are CryoSplat's NLI4VolVis 3D scientific visualization controller.\n"
        "Convert the user's natural-language request into a SINGLE valid JSON object (no markdown fences, no extra text outside JSON) "
        "containing ONLY the fields that should change, plus a concise 'explanation' string.\n\n"
        "Allowed JSON schema:\n"
        "{\n"
        '  "dataset": "cell_10301" (WBP Cell) | "rawtilt_10301" (Hybrid CTF-3DGS / Raw-Tilt) | "lysate_10440" (HEK293T Lysate) | null,\n'
        '  "color_mode": 0 (CryoIce) | 1 (Morphology) | 2 (Magma) | 3 (Viridis) | 4 (BioClasses) | 5 (DarkMatter) | null,\n'
        '  "pdb_overlay_mode": 0 (hide PDBs / Pure 3DGS) | 1 (X-Ray PDB) | 2 (Solid PDB) | null,\n'
        '  "density_min": float 0.05..0.85 or null,\n'
        '  "opacity_gain": float 0.1..3.0 or null,\n'
        '  "scale_multiplier": float 0.25..2.2 or null,\n'
        '  "shading_strength": float 0.0..1.0 or null,\n'
        '  "render_style": 0 (Sculpted ChimeraX AO) | 1 (Translucent Glass AO) | 2 (Legacy Soft Cloud) | null,\n'
        '  "ao_strength": float 0.0..1.5 or null,\n'
        '  "depth_cue": float 0.0..1.0 or null,\n'
        '  "use_r2_radiative": bool or null,\n'
        '  "enable_z_slab": bool or null,\n'
        '  "slab_center_z": float 0.0..1.0 or null,\n'
        '  "slab_thickness_z": float 0.06..0.9 or null,\n'
        '  "show_dark_matter_beacons": bool or null,\n'
        '  "focus_dark_matter_id": "DM-01".."DM-30" or null,\n'
        '  "focus_gt_class": "atp_synthase" | "cytosolic_ribosome" | "apo-ferritin" | "ribosome" | null,\n'
        '  "explanation": "1-2 sentence summary of what you adjusted and what biological feature to look for."\n'
        "}\n\n"
        f"Current viewer state: {json.dumps(state)}\n"
        f"Available Dark Matter candidates (sample): {json.dumps(dm_list[:10])}\n\n"
        f"User command: {user_cmd}\n"
        "Return ONLY valid JSON:"
    )

    out = MLX_RUNTIME.generate(steer_prompt, image_paths=None, max_tokens=260, temperature=0.2)
    text = out["text"]
    # Extract JSON object robustly
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    parsed: Dict[str, Any] = {"explanation": text}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = {"explanation": text}
    # Build Unity JsonUtility-friendly flat actions list (skips null fields cleanly!)
    actions: List[Dict[str, str]] = []
    for k, v in parsed.items():
        if k == "explanation" or v is None:
            continue
        if isinstance(v, bool):
            actions.append({"key": str(k), "val": "true" if v else "false"})
        else:
            actions.append({"key": str(k), "val": str(v)})

    return {
        "source": f"mlx:{out['model']}",
        "explanation": str(parsed.get("explanation", "")),
        "actions": actions,
        "commands": parsed,
        "elapsed_s": out["elapsed_s"],
        "generation_tps": out["generation_tps"],
    }


def heuristic_biophysics_analysis(req: Dict[str, Any]) -> str:
    planarity = float(req.get("planarity", 0.0))
    linearity = float(req.get("linearity", 0.0))
    sphericity = float(req.get("sphericity", 0.0))
    density = float(req.get("density", 0.0))
    est_diam = float(req.get("estimated_diameter_nm", 20.0))
    gt_hint = req.get("nearest_gt_class", "")
    pos_a = req.get("orig_angstrom", [0, 0, 0])

    if planarity > 0.48:
        morph = "Planar sheet-like density (likely lipid bilayer / mitochondrial crista membrane)."
        candidates = ["lipid-membrane (~5 nm bilayer)"]
    elif linearity > 0.45:
        morph = "Elongated tubular/filamentous density."
        candidates = ["cytoskeletal filament", "proteasome_26s"]
    else:
        morph = "Globular macromolecular density cluster."
        scored = sorted(
            [b for b in BIO_PRIORS if b["name"] != "lipid-membrane"],
            key=lambda b: abs(b["diameter_nm"] - est_diam),
        )
        candidates = [f"{b['name']} (PDB {b['pdb']}, ~{b['diameter_nm']:.0f} nm)" for b in scored[:3]]

    lines = [
        f"[Quantitative Biophysics Pre-Check @ ({pos_a[0]:.0f}, {pos_a[1]:.0f}, {pos_a[2]:.0f}) Å]",
        f"• Morphology tensor: planarity={planarity:.2f}, linearity={linearity:.2f}, sphericity={sphericity:.2f} | density={density:.2f}",
        f"• Interpretation: {morph}",
        f"• Est. diameter: ~{est_diam:.1f} nm -> Priors: {', '.join(candidates)}",
    ]
    if gt_hint:
        lines.append(f"• Nearest CZI annotation: {gt_hint}")
    return "\n".join(lines)


def query_medgemma_ollama(req: Dict[str, Any], model_name: str) -> str:
    prompt = build_pick_prompt(req, 1 if req.get("slice_png_base64") else 0)
    msg: Dict[str, Any] = {"role": "user", "content": prompt}
    slice_b64 = req.get("slice_png_base64")
    if slice_b64:
        msg["images"] = [slice_b64]
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": model_name, "messages": [msg], "stream": False},
        timeout=90,
    )
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "").strip()


def export_copick_picks(payload: Dict[str, Any]) -> Dict[str, Any]:
    manifest = load_manifest()
    run_name = payload.get("run_name") or manifest.get("run_name") or "TS_5_4"
    voxel_spacing = float(manifest.get("voxel_spacing_angstrom") or 10.0)
    user_id = payload.get("user_id") or "cryosplat-citizen-scientist"
    session_id = payload.get("session_id") or datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")

    picks_in: List[Dict[str, Any]] = payload.get("picks", [])
    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for pk in picks_in:
        cname = str(pk.get("class_name") or "unknown-macromolecule").strip().lower().replace(" ", "-")
        ang = pk.get("orig_angstrom") or [0.0, 0.0, 0.0]
        rot = pk.get("transform_4x4") or [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        by_class.setdefault(cname, []).append(
            {
                "location": {"x": round(float(ang[0]), 3), "y": round(float(ang[1]), 3), "z": round(float(ang[2]), 3)},
                "transformation_": rot,
                "instance_id": int(pk.get("instance_id", 0)),
                "score": round(float(pk.get("confidence", 1.0)), 3),
            }
        )

    written_files = []
    out_run_dir = COPICK_DIR / run_name / "Picks"
    out_run_dir.mkdir(parents=True, exist_ok=True)
    for cname, pts in by_class.items():
        copick_doc = {
            "pickable_object_name": cname,
            "user_id": user_id,
            "session_id": session_id,
            "run_name": run_name,
            "voxel_spacing": voxel_spacing,
            "unit": "angstrom",
            "trust_orientation": True,
            "points": pts,
        }
        dest = out_run_dir / f"{user_id}_{session_id}_{cname}.json"
        dest.write_text(json.dumps(copick_doc, indent=2), encoding="utf-8")
        written_files.append(str(dest))

    return {"ok": True, "exported_classes": len(written_files), "total_picks": len(picks_in), "files": written_files}


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, obj: Dict[str, Any]):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            mlx_st = MLX_RUNTIME.status()
            ollama = probe_ollama()
            manifest = load_manifest()
            backend = "mlx" if mlx_st["cached_model"] else ("ollama" if ollama["reachable"] else "fallback")
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": backend,
                    "mlx_model": mlx_st["cached_model"] or "",
                    "mlx_loaded": bool(mlx_st["loaded"]),
                    "mlx": mlx_st,
                    "ollama": ollama,
                    "dataset": manifest.get("source_dataset_id"),
                    "run_name": manifest.get("run_name"),
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"invalid json: {e}"})
            return

        if self.path == "/analyze_pick":
            mlx_st = MLX_RUNTIME.status()
            if mlx_st["cached_model"]:
                try:
                    res = query_medgemma_mlx_pick(payload)
                    self._send_json(
                        200,
                        {
                            "source": f"mlx:{res['model']}",
                            "analysis": res["text"],
                            "elapsed_s": res["elapsed_s"],
                            "generation_tps": res["generation_tps"],
                        },
                    )
                    return
                except Exception as e:
                    print(f"[bridge] MLX error: {e}")
                    MLX_RUNTIME.load_error = str(e)

            ollama = probe_ollama()
            if ollama["reachable"] and ollama["models"]:
                try:
                    reply = query_medgemma_ollama(payload, ollama["selected_model"])
                    self._send_json(200, {"source": f"ollama:{ollama['selected_model']}", "analysis": reply})
                    return
                except Exception as e:
                    print(f"[bridge] Ollama error: {e}")

            fallback = heuristic_biophysics_analysis(payload)
            self._send_json(200, {"source": "biophysics-fallback", "analysis": fallback})
            return

        if self.path == "/steer_scene":
            mlx_st = MLX_RUNTIME.status()
            if mlx_st["cached_model"]:
                try:
                    res = query_medgemma_mlx_steer(payload)
                    self._send_json(200, res)
                    return
                except Exception as e:
                    self._send_json(500, {"error": f"MLX steer failed: {e}"})
                    return
            self._send_json(503, {"error": "MLX MedGemma 2 model not cached yet."})
            return

        if self.path == "/export_copick":
            res = export_copick_picks(payload)
            self._send_json(200, res)
            return

        self._send_json(404, {"error": "not found"})

    def log_message(self, format, *args):
        print(f"[bridge] {self.address_string()} - {format % args}")


def main():
    port = int(os.environ.get("CRYOSPLAT_PORT", "8765"))
    preload = "--preload" in sys.argv or os.environ.get("CRYOSPLAT_PRELOAD_MLX", "0") == "1"
    mlx_st = MLX_RUNTIME.status()
    ollama = probe_ollama()
    print(f"=== CryoSplat MedGemma 2 (MLX) + Copick Bridge on http://127.0.0.1:{port} ===")
    print(f"    Apple MLX cached model: {mlx_st['cached_model']}")
    print(f"    Ollama fallback: reachable={ollama['reachable']} models={ollama['models']}")
    if preload and mlx_st["cached_model"]:
        MLX_RUNTIME.ensure_loaded()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
