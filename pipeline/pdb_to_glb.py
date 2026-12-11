#!/usr/bin/env python3
"""
pdb_to_glb.py (v0.2) — Headless Blender 5.3 Sculptural Bio-Mesh Foundry for CryoSplat.

Run with:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python pdb_to_glb.py

Converts ALL 7 real RCSB PDB macromolecular biological assemblies into smooth,
organic, ChimeraX-style surface meshes at exact physical scale (1 Unity unit = 10 nm):
  - ribosome_80s      (4UG0)           ~29 nm  Human 80S Ribosome
  - apo_ferritin      (4V1W)           ~12 nm  Apo-ferritin 24-mer hollow cage
  - beta_galactosidase(6X1Q)           ~17 nm  Beta-galactosidase tetramer
  - thyroglobulin     (6SCJ)           ~22 nm  Human Thyroglobulin butterfly dimer
  - beta_amylase      (1FA2)           ~10 nm  Beta-amylase enzyme
  - pp7_vlp           (1DWN-assembly1) ~28 nm  Full 180-chain icosahedral PP7 viral capsid!
  - atp_synthase      (6ZPO)           ~22 nm  Mitochondrial F1Fo ATP Synthase motor!

Zero fake spheres, zero blocky voxels: extracts dense heavy atoms, applies fine-grid
Points-to-Volume + Volume-to-Mesh + 6-pass Laplacian/Smooth surface refinement!
"""

import os
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
PDB_DIR = ROOT / "data" / "pdb"
OUT_DIR = ROOT / "assets" / "molecules"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1 Unity unit = 10 nm = 100 Angstroms
UNITY_UNITS_PER_ANGSTROM = 0.01

MOLECULE_SPECS = [
    {
        "key": "ribosome_80s",
        "cif": "4UG0.cif",
        "color_a": (0.98, 0.36, 0.62, 1.0),
        "color_b": (0.30, 0.86, 0.96, 1.0),
        "atom_radius_a": 6.5,
        "voxel_size_u": 0.042,
        "smooth_iters": 6,
        "decimate_ratio": 0.55,
    },
    {
        "key": "apo_ferritin",
        "cif": "4V1W.cif",
        "color_a": (0.22, 0.94, 0.78, 1.0),
        "color_b": (0.14, 0.72, 0.66, 1.0),
        "atom_radius_a": 5.0,
        "voxel_size_u": 0.025,
        "smooth_iters": 6,
        "decimate_ratio": 0.60,
    },
    {
        "key": "beta_galactosidase",
        "cif": "6X1Q.cif",
        "color_a": (1.00, 0.74, 0.22, 1.0),
        "color_b": (0.92, 0.48, 0.16, 1.0),
        "atom_radius_a": 5.2,
        "voxel_size_u": 0.030,
        "smooth_iters": 6,
        "decimate_ratio": 0.60,
    },
    {
        "key": "thyroglobulin",
        "cif": "6SCJ.cif",
        "color_a": (0.36, 0.88, 0.48, 1.0),
        "color_b": (0.20, 0.68, 0.42, 1.0),
        "atom_radius_a": 5.8,
        "voxel_size_u": 0.034,
        "smooth_iters": 6,
        "decimate_ratio": 0.60,
    },
    {
        "key": "beta_amylase",
        "cif": "1FA2.cif",
        "color_a": (0.68, 0.54, 1.00, 1.0),
        "color_b": (0.50, 0.36, 0.90, 1.0),
        "atom_radius_a": 4.8,
        "voxel_size_u": 0.024,
        "smooth_iters": 6,
        "decimate_ratio": 0.65,
    },
    {
        "key": "pp7_vlp",
        "cif": "1DWN-assembly1.cif",
        "color_a": (1.00, 0.34, 0.28, 1.0),
        "color_b": (0.96, 0.60, 0.30, 1.0),
        "atom_radius_a": 6.2,
        "voxel_size_u": 0.044,
        "smooth_iters": 6,
        "decimate_ratio": 0.50,
    },
    {
        "key": "atp_synthase",
        "cif": "6ZPO.cif",
        "color_a": (0.98, 0.82, 0.26, 1.0),
        "color_b": (0.26, 0.84, 0.98, 1.0),
        "atom_radius_a": 5.8,
        "voxel_size_u": 0.042,
        "smooth_iters": 5,
        "decimate_ratio": 0.30,
    },
]


def parse_cif_dense_atoms(cif_path: Path, max_atoms: int = 26000):
    """Extract dense structural atoms (CA, CB, C, N, P, C4') for continuous organic surfaces."""
    cols = []
    in_atom_loop = False
    reading_rows = False
    atoms = []

    idx_group = idx_atom = idx_chain = idx_x = idx_y = idx_z = -1
    keep_atoms = {"CA", "CB", "C", "N", "P", "C4'"}

    with open(cif_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s == "loop_":
                if reading_rows and atoms:
                    break
                cols = []
                in_atom_loop = False
                reading_rows = False
                continue
            if s.startswith("_atom_site."):
                in_atom_loop = True
                cols.append(s)
                continue
            if in_atom_loop and not s.startswith("_"):
                if not reading_rows:
                    col_map = {c: i for i, c in enumerate(cols)}
                    idx_group = col_map.get("_atom_site.group_PDB", 0)
                    idx_atom = col_map.get("_atom_site.label_atom_id", -1)
                    idx_chain = col_map.get("_atom_site.auth_asym_id", col_map.get("_atom_site.label_asym_id", -1))
                    idx_x = col_map.get("_atom_site.Cartn_x", -1)
                    idx_y = col_map.get("_atom_site.Cartn_y", -1)
                    idx_z = col_map.get("_atom_site.Cartn_z", -1)
                    reading_rows = True
                if s.startswith("data_") or s.startswith("_"):
                    break
                parts = s.split()
                if len(parts) < max(idx_x, idx_y, idx_z) + 1:
                    continue
                if parts[idx_group] != "ATOM":
                    continue
                atom_name = parts[idx_atom].strip('"').strip("'") if idx_atom >= 0 else ""
                if atom_name not in keep_atoms:
                    continue
                try:
                    x = float(parts[idx_x])
                    y = float(parts[idx_y])
                    z = float(parts[idx_z])
                except ValueError:
                    continue
                chain = parts[idx_chain] if idx_chain >= 0 else "A"
                is_rna = atom_name in ("P", "C4'")
                atoms.append((x, y, z, chain, is_rna))

    if len(atoms) > max_atoms:
        stride = max(1, len(atoms) // max_atoms)
        atoms = atoms[::stride]
    return atoms


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name: str, rgba):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = 0.32
    return mat


def build_smooth_molecular_surface(name: str, points_u, radius_u: float, voxel_size_u: float, smooth_iters: int, decimate_ratio: float, mat):
    mesh = bpy.data.meshes.new(name + "_pts")
    mesh.from_pydata(points_u, [], [])
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj

    gn = obj.modifiers.new(name="MolSurface", type="NODES")
    tree = bpy.data.node_groups.new(name + "_GN", "GeometryNodeTree")
    gn.node_group = tree

    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = tree.nodes.new("NodeGroupInput")
    n_out = tree.nodes.new("NodeGroupOutput")
    n_m2p = tree.nodes.new("GeometryNodeMeshToPoints")
    n_p2v = tree.nodes.new("GeometryNodePointsToVolume")
    n_v2m = tree.nodes.new("GeometryNodeVolumeToMesh")
    n_smooth = tree.nodes.new("GeometryNodeSetShadeSmooth")
    n_setmat = tree.nodes.new("GeometryNodeSetMaterial")

    if hasattr(n_p2v, "resolution_mode"):
        n_p2v.resolution_mode = "VOXEL_SIZE"
    elif "Resolution Mode" in n_p2v.inputs:
        for val in ("VOXEL_SIZE", "Size"):
            try:
                n_p2v.inputs["Resolution Mode"].default_value = val
                break
            except Exception:
                pass
    if "Voxel Size" in n_p2v.inputs:
        n_p2v.inputs["Voxel Size"].default_value = voxel_size_u
    if "Radius" in n_p2v.inputs:
        n_p2v.inputs["Radius"].default_value = radius_u
    if "Density" in n_p2v.inputs:
        n_p2v.inputs["Density"].default_value = 1.0

    if hasattr(n_v2m, "resolution_mode"):
        n_v2m.resolution_mode = "GRID"
    elif "Resolution Mode" in n_v2m.inputs:
        for val in ("GRID", "Grid"):
            try:
                n_v2m.inputs["Resolution Mode"].default_value = val
                break
            except Exception:
                pass
    if "Threshold" in n_v2m.inputs:
        n_v2m.inputs["Threshold"].default_value = 0.22

    n_setmat.inputs["Material"].default_value = mat

    links = tree.links
    links.new(n_in.outputs["Geometry"], n_m2p.inputs["Mesh"])
    links.new(n_m2p.outputs["Points"], n_p2v.inputs["Points"])
    links.new(n_p2v.outputs["Volume"], n_v2m.inputs["Volume"])
    links.new(n_v2m.outputs["Mesh"], n_smooth.inputs["Geometry"])
    links.new(n_smooth.outputs["Geometry"], n_setmat.inputs["Geometry"])
    links.new(n_setmat.outputs["Geometry"], n_out.inputs["Geometry"])

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")

    # Apply multi-pass organic surface smoothing BEFORE gentle decimation -> zero blocky facets!
    if smooth_iters > 0 and len(obj.data.vertices) > 100:
        sm = obj.modifiers.new(name="OrganicSmooth", type="SMOOTH")
        sm.factor = 0.55
        sm.iterations = smooth_iters
        bpy.ops.object.modifier_apply(modifier=sm.name)

    if decimate_ratio < 0.99 and len(obj.data.polygons) > 6000:
        dec = obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec.ratio = decimate_ratio
        bpy.ops.object.modifier_apply(modifier=dec.name)

    # Smooth normals across all polygons
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    return obj


def process_molecule(spec):
    cif_path = PDB_DIR / spec["cif"]
    if not cif_path.exists():
        print(f"  [skip] Missing {cif_path}")
        return

    print(f"\n[blender] Processing {spec['key']} from {cif_path.name}...")
    atoms = parse_cif_dense_atoms(cif_path)
    if not atoms:
        print(f"  [warn] No atoms parsed in {cif_path.name}")
        return

    cx = sum(a[0] for a in atoms) / len(atoms)
    cy = sum(a[1] for a in atoms) / len(atoms)
    cz = sum(a[2] for a in atoms) / len(atoms)

    has_rna = any(a[4] for a in atoms)
    chains = sorted(set(a[3] for a in atoms))
    even_chains = set(chains[0::2])

    pts_a = []
    pts_b = []
    for x, y, z, ch, is_rna in atoms:
        p = (
            (x - cx) * UNITY_UNITS_PER_ANGSTROM,
            (y - cy) * UNITY_UNITS_PER_ANGSTROM,
            (z - cz) * UNITY_UNITS_PER_ANGSTROM,
        )
        if has_rna:
            (pts_a if is_rna else pts_b).append(p)
        else:
            (pts_a if ch in even_chains else pts_b).append(p)

    all_p = pts_a + pts_b
    xs = [p[0] for p in all_p]
    ys = [p[1] for p in all_p]
    zs = [p[2] for p in all_p]
    diam_nm = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) * 10.0
    print(f"  [atoms] {len(atoms):,} atoms ({len(pts_a):,} A, {len(pts_b):,} B) | span ~{diam_nm:.1f} nm")

    clear_scene()
    radius_u = spec["atom_radius_a"] * UNITY_UNITS_PER_ANGSTROM

    created = []
    if pts_a:
        mat_a = make_material(spec["key"] + "_SubunitA", spec["color_a"])
        created.append(
            build_smooth_molecular_surface(
                spec["key"] + "_SubunitA", pts_a, radius_u, spec["voxel_size_u"], spec["smooth_iters"], spec["decimate_ratio"], mat_a
            )
        )
    if pts_b:
        mat_b = make_material(spec["key"] + "_SubunitB", spec["color_b"])
        created.append(
            build_smooth_molecular_surface(
                spec["key"] + "_SubunitB", pts_b, radius_u, spec["voxel_size_u"], spec["smooth_iters"], spec["decimate_ratio"], mat_b
            )
        )

    total_tris = sum(len(o.data.polygons) for o in created)
    out_glb = OUT_DIR / f"{spec['key']}.glb"
    out_fbx = OUT_DIR / f"{spec['key']}.fbx"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB", use_selection=True, export_apply=True)
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Z",
        axis_up="Y",
        mesh_smooth_type="FACE",
    )
    print(f"  [export] {out_glb.name} ({out_glb.stat().st_size / 1e3:.1f} KB) + {out_fbx.name} ({out_fbx.stat().st_size / 1e3:.1f} KB, ~{total_tris:,} polys)")


def main():
    print("=== CryoSplat v0.2 Sculptural Blender Bio-Mesh Foundry ===")
    for spec in MOLECULE_SPECS:
        process_molecule(spec)
    print("=== Blender v0.2 export complete ===")


if __name__ == "__main__":
    main()
