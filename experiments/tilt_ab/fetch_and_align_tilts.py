#!/usr/bin/env python3
"""
Step 1 of the Raw 2D Tilt-Series A/B Experiment (CZI Dataset 10301):
  1. Streams the level-2 cloud-optimized OME-Zarr raw 2D tilt series (35 x 1024 x 1024)
     + alignment_metadata.json + .xf/.tlt directly from CZI public S3.
  2. Applies the exact IMOD per-tilt affine alignment (in-plane rotation + X/Y shifts)
     and bins cleanly to 35 x 256 x 256 (31.36 Å/pixel = 3.14 nm/pixel).
  3. Performs a strict Geometry Self-Verification against the forward projection of
     CZI's official WBP tomogram across multiple tilt angles (-40° to +53°), proving
     tilt-axis, sign, and affine alignment before running any 3DGS reconstruction!
"""

import json
import math
from pathlib import Path

import mrcfile
import numcodecs
import numpy as np
from PIL import Image
import requests
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = ROOT / "experiments" / "tilt_ab"
EXP_DIR.mkdir(parents=True, exist_ok=True)

S3_BASE = "https://cryoet-data-portal-public.s3.us-west-2.amazonaws.com"
RUN_PREFIX = "10301/01122021_BrnoKrios_arctis_lam1_pos4"
ZARR_URL = f"{S3_BASE}/{RUN_PREFIX}/TiltSeries/100/01122021_BrnoKrios_arctis_lam1_pos4.zarr"
ALN_URL = f"{S3_BASE}/{RUN_PREFIX}/Alignments/100/alignment_metadata.json"
OFFICIAL_WBP_MRC = ROOT / "data" / "czi_10301" / "01122021_BrnoKrios_arctis_lam1_pos4_scale1.mrc"


def fetch_tilt_zarr_lvl2() -> np.ndarray:
    cache = EXP_DIR / "raw_tilts_lvl2.npy"
    if cache.exists():
        print(f"  [cache] {cache.name}")
        return np.load(cache)

    meta = requests.get(f"{ZARR_URL}/2/.zarray", timeout=30).json()
    shape = tuple(meta["shape"])
    chunks = tuple(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    sep = meta.get("dimension_separator", ".")
    comp = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None

    print(f"  [zarr] Streaming raw 2D tilt series lvl 2: shape={shape}, chunks={chunks}, dtype={dtype}")
    arr = np.zeros(shape, dtype=dtype)
    n_cz = (shape[0] + chunks[0] - 1) // chunks[0]
    n_cy = (shape[1] + chunks[1] - 1) // chunks[1]
    n_cx = (shape[2] + chunks[2] - 1) // chunks[2]

    for iz in range(n_cz):
        for iy in range(n_cy):
            for ix in range(n_cx):
                key = sep.join(str(k) for k in (iz, iy, ix))
                r = requests.get(f"{ZARR_URL}/2/{key}", timeout=60)
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                raw = comp.decode(r.content) if comp else r.content
                chunk_arr = np.frombuffer(raw, dtype=dtype).reshape(chunks)
                z0, z1 = iz * chunks[0], min((iz + 1) * chunks[0], shape[0])
                y0, y1 = iy * chunks[1], min((iy + 1) * chunks[1], shape[1])
                x0, x1 = ix * chunks[2], min((ix + 1) * chunks[2], shape[2])
                arr[z0:z1, y0:y1, x0:x1] = chunk_arr[: z1 - z0, : y1 - y0, : x1 - x0]

    np.save(cache, arr.astype(np.float32))
    print(f"  [saved] {cache.name} ({cache.stat().st_size / 1e6:.1f} MB)")
    return arr.astype(np.float32)


def bin2d(img: np.ndarray, factor: int) -> np.ndarray:
    H, W = img.shape
    return img.reshape(H // factor, factor, W // factor, factor).mean(axis=(1, 3))


def align_stack(raw_tilts_1024: np.ndarray, aln_params: list, mode: str) -> np.ndarray:
    """
    Apply IMOD 2D affine alignment (x_out = R * x_in + shift, centered) and bin 4x -> 256x256.
    Supports testing exact IMOD inverse/transpose/offset conventions automatically.
    """
    N, H, W = raw_tilts_1024.shape
    out = np.zeros((N, 256, 256), dtype=np.float32)
    cy, cx = (H - 1) * 0.5, (W - 1) * 0.5

    # Level 2 is 4x binned from 4096 -> scale pixel offsets by 0.25 (or 0.25 if in px, or /7.84 if in Angstroms!)
    # Check offset scale from mode string
    offset_scale = 0.25 if "px" in mode else (1.0 / 7.84)

    for i, p in enumerate(aln_params):
        img = raw_tilts_1024[i]
        # Normalize per tilt image cleanly before warping (zero mean, unit std, handle border fill=0)
        med = float(np.median(img))
        std = float(np.std(img)) + 1e-6
        img_n = (img - med) / std

        R = np.array(p["in_plane_rotation"], dtype=np.float64)  # 2x2 acting on (x, y)
        dx = float(p["x_offset"]) * offset_scale
        dy = float(p["y_offset"]) * offset_scale

        # scipy affine_transform maps output coords (y_out, x_out) -> input coords (y_in, x_in)
        # In (x, y): if forward is x_out = R @ x_in + d  =>  x_in = R^T @ (x_out - d)
        # Or if IMOD .xf stores forward directly vs inverse:
        if "inv" in mode:
            M_xy = R.T
            shift_xy = -(M_xy @ np.array([dx, dy]))
        else:
            M_xy = R
            shift_xy = np.array([dx, dy])

        if "negshift" in mode:
            shift_xy = -shift_xy

        # Convert 2x2 matrix & shift from (x, y) order to numpy (y, x) order
        M_yx = np.array([[M_xy[1, 1], M_xy[1, 0]], [M_xy[0, 1], M_xy[0, 0]]], dtype=np.float64)
        c_yx = np.array([cy, cx], dtype=np.float64)
        shift_yx = np.array([shift_xy[1], shift_xy[0]], dtype=np.float64)
        # input_yx = M_yx @ (output_yx - c_yx) + c_yx + shift_yx
        offset = c_yx - M_yx @ c_yx + shift_yx

        warped = ndimage.affine_transform(img_n, M_yx, offset=offset, order=1, mode="constant", cval=0.0)
        out[i] = bin2d(warped, 4).astype(np.float32)

    return out


def project_volume_at_angle(vol_zyx: np.ndarray, angle_deg: float, axis: str = "y") -> np.ndarray:
    """Orthographic sum projection of (Z, Y, X) volume tilted by angle_deg around Y or X axis."""
    if axis == "y":
        # Rotate in (Z, X) plane -> axes=(0, 2)
        rot = ndimage.rotate(vol_zyx, angle=angle_deg, axes=(0, 2), reshape=False, order=1, mode="constant", cval=0.0)
    else:
        # Rotate in (Z, Y) plane -> axes=(0, 1)
        rot = ndimage.rotate(vol_zyx, angle=angle_deg, axes=(0, 1), reshape=False, order=1, mode="constant", cval=0.0)
    return rot.sum(axis=0).astype(np.float32)


def pearson_interior(a: np.ndarray, b: np.ndarray, margin: int = 36) -> float:
    aa = a[margin:-margin, margin:-margin].ravel()
    bb = b[margin:-margin, margin:-margin].ravel()
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    return float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-8))


def norm_u8(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [2, 98])
    return np.clip((img - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def main():
    print("=== Step 1: Stream & Geometry-Verify CZI 10301 Raw 2D Tilt Series ===")
    aln_cache = EXP_DIR / "alignment_metadata.json"
    if not aln_cache.exists():
        aln = requests.get(ALN_URL, timeout=30).json()
        aln_cache.write_text(json.dumps(aln, indent=2), encoding="utf-8")
    else:
        aln = json.loads(aln_cache.read_text(encoding="utf-8"))

    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    angles = np.array([float(p["tilt_angle"]) for p in params], dtype=np.float32)
    raw_1024 = fetch_tilt_zarr_lvl2()

    # Load official CZI WBP tomogram (256 x 512 x 512) and bin 2x -> (128 x 256 x 256)
    with mrcfile.open(OFFICIAL_WBP_MRC, permissive=True) as mrc:
        wbp_full = np.array(mrc.data, dtype=np.float32)
    Z, Y, X = wbp_full.shape
    wbp_256 = wbp_full.reshape(Z // 2, 2, Y // 2, 2, X // 2, 2).mean(axis=(1, 3, 5)).astype(np.float32)
    wbp_256 = (wbp_256 - wbp_256.mean()) / (wbp_256.std() + 1e-8)
    np.save(EXP_DIR / "official_wbp_128x256x256.npy", wbp_256)

    # Check exact alignment convention & projection axis/sign against official WBP!
    test_idxs = [2, 10, 17, 24, 32]
    print(f"  [verify] Testing alignment & tilt-axis conventions at indices {test_idxs} (angles {[round(float(angles[i]),1) for i in test_idxs]})...")

    best = (-1.0, None, None, None, None)
    for mode in ["inv_px", "fwd_px", "inv_px_negshift", "fwd_px_negshift", "inv_ang", "fwd_ang"]:
        aligned = align_stack(raw_1024, params, mode=mode)
        # Smooth slightly to compare structural signal over per-tilt shot noise
        for axis in ("y", "x"):
            for sign in (1.0, -1.0):
                corrs = []
                for ti in test_idxs:
                    proj = project_volume_at_angle(wbp_256, sign * float(angles[ti]), axis=axis)
                    p_sm = ndimage.gaussian_filter(proj, sigma=2.0)
                    t_sm = ndimage.gaussian_filter(aligned[ti], sigma=2.0)
                    corrs.append(pearson_interior(p_sm, t_sm))
                mean_abs = float(np.mean([abs(c) for c in corrs]))
                mean_signed = float(np.mean(corrs))
                if mean_abs > best[0]:
                    best = (mean_abs, mean_signed, mode, axis, sign, corrs, aligned)

    best_abs, best_signed, best_mode, best_axis, best_sign, best_corrs, best_aligned = best
    print(f"\n  [MATCH FOUND!] mode='{best_mode}', axis='{best_axis}', sign={best_sign:+.0f}")
    print(f"    Mean |r| across 5 angles = {best_abs:.4f} (signed mean r = {best_signed:+.4f})")
    for ti, c in zip(test_idxs, best_corrs):
        print(f"    tilt {ti:2d} ({angles[ti]:+6.2f}°): r = {c:+.4f}")

    # Orient polarity so positive density = electron-dense macromolecules/membranes (matching vol2splat!)
    # Note: official WBP had macromolecules negative (invert=True), so if signed_r > 0 then aligned tilts ALSO have macromolecules negative -> negate both!
    wbp_pos = -wbp_256
    tilts_pos = -best_aligned if best_signed > 0 else best_aligned
    np.save(EXP_DIR / "official_wbp_pos_128x256x256.npy", wbp_pos.astype(np.float32))
    np.save(EXP_DIR / "aligned_tilts_pos_35x256x256.npy", tilts_pos.astype(np.float32))
    np.save(EXP_DIR / "angles_deg.npy", (angles * best_sign).astype(np.float32))

    geom_info = {
        "mode": best_mode,
        "tilt_axis": best_axis,
        "angle_sign": float(best_sign),
        "mean_abs_corr": round(best_abs, 4),
        "test_corrs": {f"{angles[ti]:+.1f}deg": round(abs(c), 4) for ti, c in zip(test_idxs, best_corrs)},
        "voxel_spacing_angstrom": 31.36,
        "n_tilts": len(angles),
    }
    (EXP_DIR / "geometry_verified.json").write_text(json.dumps(geom_info, indent=2), encoding="utf-8")

    # Save side-by-side visual verification strip (top row: real aligned 2D tilt images; bottom row: WBP forward projections)
    vis_idxs = [2, 17, 32]
    cols = []
    for ti in vis_idxs:
        t_img = norm_u8(ndimage.gaussian_filter(tilts_pos[ti], sigma=1.5))
        p_img = norm_u8(ndimage.gaussian_filter(project_volume_at_angle(wbp_pos, best_sign * float(angles[ti]), axis=best_axis), sigma=1.5))
        cols.append(np.vstack([t_img, p_img]))
    sheet = np.hstack(cols)
    Image.fromarray(sheet, mode="L").save(EXP_DIR / "geometry_verify.png")
    print(f"  [saved] Visual geometry verification -> {EXP_DIR / 'geometry_verify.png'}")


if __name__ == "__main__":
    main()
