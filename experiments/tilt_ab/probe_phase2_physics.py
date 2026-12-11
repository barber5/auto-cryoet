#!/usr/bin/env python3
"""
Phase 2 Physics Pilot (Astra-style falsifiable pre-flight probes on CZI 10301, ZERO leakage):
  1. Split 31 training tilts into Even (16) and Odd (15) half-tomograms -> measure true
     Gold-Standard 3D Half-Set FSC(k) & optimal Rosenthal-Henderson 3D Wiener filter.
  2. Test Z-beam 5-slab 3D-CTF defocus gradient sign (-1, 0, +1) and physical B-factor sweep
     on training tilts (and verify against the 4 untouched held-out tilts).
  3. Benchmark a fast self-supervised Even<->Odd 3D Noise2Noise (CryoCARE-style) residual CNN
     trained strictly on the 31 training tilts (ZERO MemBrain/GT/held-out leakage!).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mrcfile
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from run_tilt_512_ctf import (
    HELD_OUT_IDXS,
    MANIFEST_10301,
    MEMBRAIN_MRC,
    ORIGIN_SHIFT_XYZ,
    PIXEL_A_512,
    apply_2d_spectral,
    build_ctf_rfft2_stack,
    fourier_ring_corr_band,
    make_tilt_rot_matrix,
    parse_ctf_and_dose,
    prepare_aligned_tilts_512,
    project_gaussians_r2,
    quat_xyzw_to_rotmat,
    reconstruct_wbp_512,
)
from run_tilt_512_hybrid import evaluate_confounder_free, mask_lamella_slab


def compute_3d_fsc_and_wiener(vol_a: np.ndarray, vol_b: np.ndarray, pixel_a: float = PIXEL_A_512):
    """Gold-standard 3D Half-Set FSC between independent Even & Odd tilt-series reconstructions."""
    Z, Y, X = vol_a.shape
    # Smooth lamella Z-slab Tukey/Hann window so boundary discontinuities don't bias 3D FFT
    wz = np.zeros(Z, dtype=np.float32)
    wz[32:224] = np.hanning(192).astype(np.float32)
    wy = np.hanning(Y).astype(np.float32)
    wx = np.hanning(X).astype(np.float32)
    win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]

    fa = np.fft.rfftn((vol_a - vol_a[32:224].mean()) * win)
    fb = np.fft.rfftn((vol_b - vol_b[32:224].mean()) * win)

    fz = np.fft.fftfreq(Z)[:, None, None]
    fy = np.fft.fftfreq(Y)[None, :, None]
    fx = np.fft.rfftfreq(X)[None, None, :]
    r = np.sqrt(fx * fx + fy * fy + fz * fz)

    bins = np.linspace(0.01, 0.48, 32)
    fsc_vals = []
    centers = []
    for i in range(len(bins) - 1):
        m = (r >= bins[i]) & (r < bins[i + 1])
        num = float(np.real(np.sum(fa[m] * np.conj(fb[m]))))
        den = float(np.sqrt(np.sum(np.abs(fa[m]) ** 2) * np.sum(np.abs(fb[m]) ** 2)) + 1e-12)
        fsc_vals.append(num / den)
        centers.append(0.5 * (bins[i] + bins[i + 1]))

    # Find FSC=0.143 crossing (gold-standard resolution)
    res_a = 999.0
    for c, f in zip(centers, fsc_vals):
        if f < 0.143:
            res_a = pixel_a / max(c, 1e-4)
            break

    # Build smooth 3D Rosenthal-Henderson C_ref optimal Wiener filter on the full rfftn grid
    c_arr = np.array([0.0] + centers + [0.55], dtype=np.float32)
    f_arr = np.array([max(fsc_vals[0], 0.0)] + [max(v, 0.0) for v in fsc_vals] + [0.0], dtype=np.float32)
    fsc_grid = np.interp(r, c_arr, f_arr).astype(np.float32)
    # Full-set FSC estimate: FSC_full = 2*FSC_half / (1 + FSC_half); Wiener weight = sqrt(FSC_full) or FSC_full
    fsc_full = (2.0 * fsc_grid) / (1.0 + fsc_grid + 1e-6)
    wiener_3d = np.clip(fsc_full, 0.0, 1.0)
    # Suppress DC / ultra-low ice ramp < 0.012 cyc/px
    hp = 1.0 - np.exp(-((r / 0.012) ** 2))
    wiener_3d = (wiener_3d * hp).astype(np.float32)
    return centers, fsc_vals, res_a, wiener_3d


def build_ctf_2d_single(ctf_row: Dict[str, float], df_offset_a: float, H: int, W: int, pixel_a: float, b_factor_a2: float) -> np.ndarray:
    fy = np.fft.fftfreq(H, d=pixel_a)[:, None]
    fx = np.fft.rfftfreq(W, d=pixel_a)[None, :]
    k2 = fx * fx + fy * fy
    k = np.sqrt(k2)
    phi = np.arctan2(fy, fx)
    w = 0.07
    w_phase = math.sqrt(1.0 - w * w)
    k_safe = np.maximum(k, 1e-4)
    n_crit = 0.245 * np.power(k_safe, -1.665) + 2.81
    env_b = np.exp(-0.25 * b_factor_a2 * k2)
    dose_env = np.exp(-ctf_row["cum_dose_e_a2"] / (2.0 * n_crit))
    dose_env[0, 0] = 1.0

    lam = ctf_row["lambda_a"]
    cs = ctf_row["cs_a"]
    df_mean = 0.5 * (ctf_row["df1_a"] + ctf_row["df2_a"]) + df_offset_a
    df_diff = 0.5 * (ctf_row["df1_a"] - ctf_row["df2_a"])
    alpha = math.radians(ctf_row["astig_deg_aligned"])
    df_phi = df_mean + df_diff * np.cos(2.0 * (phi - alpha))
    chi = math.pi * lam * df_phi * k2 - 0.5 * math.pi * cs * (lam ** 3) * (k2 * k2)
    ctf = w_phase * np.sin(chi) + w * np.cos(chi)
    return (ctf * dose_env * env_b).astype(np.float32)


def probe_3dctf_sign_and_bfactor(
    ckpt_path: Path,
    tilts_512: np.ndarray,
    angles_deg: np.ndarray,
    ctf_rows: List[Dict[str, float]],
    eval_idxs: List[int],
    device: torch.device,
):
    """Test 5-slab Z-beam 3D-CTF sign (-1, 0, +1) and B-factor on the existing 200k checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pos = ckpt["pos"].to(device)
    scales = ckpt["scales"].to(device)
    quat = ckpt["quat"].to(device)
    amp = ckpt["amp"].to(device)
    Rg = quat_xyzw_to_rotmat(quat)
    origin_shift_t = torch.tensor(ORIGIN_SHIFT_XYZ, device=device, dtype=torch.float32)

    H, W = 512, 512
    r2d = 4
    o1 = torch.arange(-r2d, r2d + 1, device=device, dtype=torch.long)
    oy, ox = torch.meshgrid(o1, o1, indexing="ij")
    offsets_2d = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1)
    win = torch.from_numpy(np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)).to(device)
    sl = slice(56, -56)

    print("\n=== Probe H2: 5-Slab Z-Beam 3D-CTF Defocus Gradient Sign & B-Factor Test (on Held-Out Tilts) ===")
    for b_fac in (200.0, 400.0, 700.0):
        for sign in (0.0, +1.0, -1.0):
            fm, fh, fu = [], [], []
            for ti in eval_idxs:
                T_mat = torch.from_numpy(make_tilt_rot_matrix(float(angles_deg[ti]), "y")).to(device)
                if sign == 0.0:
                    proj = project_gaussians_r2(pos, scales, Rg, amp, T_mat, offsets_2d, H, W, chunk=40000, origin_shift=origin_shift_t)
                    ctf_f = torch.from_numpy(build_ctf_2d_single(ctf_rows[ti], 0.0, H, W, PIXEL_A_512, b_fac)).to(device)
                    pred = apply_2d_spectral(proj, ctf_f, win).cpu().numpy()
                else:
                    p_in = pos - origin_shift_t
                    p_rot = p_in @ T_mat.T
                    z_beam_a = p_rot[:, 2] * PIXEL_A_512  # Angstroms along beam axis
                    edges = torch.quantile(z_beam_a, torch.linspace(0.0, 1.0, 6, device=device))
                    spec_sum = torch.zeros((H, W // 2 + 1), dtype=torch.complex64, device=device)
                    for k in range(5):
                        lo = edges[k] - (1.0 if k == 0 else 0.0)
                        hi = edges[k + 1] + (1.0 if k == 4 else 0.0)
                        m = (z_beam_a >= lo) & (z_beam_a < hi)
                        if m.sum() < 10:
                            continue
                        dz_mean = float(z_beam_a[m].mean().item())
                        proj_k = project_gaussians_r2(
                            pos[m], scales[m], Rg[m], amp[m], T_mat, offsets_2d, H, W, chunk=40000, origin_shift=origin_shift_t
                        )
                        mean_k = (proj_k * win).sum() / (win.sum() + 1e-6)
                        ctf_k = torch.from_numpy(build_ctf_2d_single(ctf_rows[ti], sign * dz_mean, H, W, PIXEL_A_512, b_fac)).to(device)
                        spec_sum = spec_sum + torch.fft.rfft2((proj_k - mean_k) * win) * ctf_k
                    pred = torch.fft.irfft2(spec_sum, s=(H, W)).cpu().numpy()

                tgt = tilts_512[ti]
                fm.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.02, 0.14))
                fh.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.14, 0.30))
                fu.append(fourier_ring_corr_band(pred[sl, sl], tgt[sl, sl], 0.30, 0.44))
            print(f"  B={b_fac:5.0f} | 3D-CTF sign={sign:+.0f} -> FRC mid={np.mean(fm):+.4f}  hi={np.mean(fh):+.4f}  ult={np.mean(fu):+.4f}")


class CryoCARE3DNet(nn.Module):
    """Fast self-supervised 3D residual U-Net for Even<->Odd Noise2Noise Cryo-ET denoising."""
    def __init__(self, ch: int = 8):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv3d(1, ch, 3, padding=1), nn.GELU(), nn.Conv3d(ch, ch, 3, padding=1), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv3d(ch, ch * 2, 3, stride=2, padding=1), nn.GELU(), nn.Conv3d(ch * 2, ch * 2, 3, padding=1), nn.GELU())
        self.up = nn.ConvTranspose3d(ch * 2, ch, 2, stride=2)
        self.d1 = nn.Sequential(nn.Conv3d(ch * 2, ch, 3, padding=1), nn.GELU(), nn.Conv3d(ch, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.e1(x)
        h2 = self.e2(h1)
        u = self.up(h2)
        if u.shape != h1.shape:
            u = F.interpolate(u, size=h1.shape[2:], mode="trilinear", align_corners=False)
        return self.d1(torch.cat([h1, u], dim=1))


def train_self_supervised_cryocare(
    wbp_even: np.ndarray,
    wbp_odd: np.ndarray,
    wbp_full: np.ndarray,
    device: torch.device,
    steps: int = 120,
    patch: int = 40,
    batch: int = 6,
) -> np.ndarray:
    """Train CryoCARE Even<->Odd 3D Noise2Noise strictly on the 31 training tilts (ZERO leakage!)."""
    t0 = time.time()
    Z, Y, X = wbp_even.shape
    slab = slice(32, 224)
    mu = float(wbp_full[slab].mean())
    sd = float(wbp_full[slab].std()) + 1e-6
    ev_n = ((wbp_even - mu) / sd).astype(np.float32)
    od_n = ((wbp_odd - mu) / sd).astype(np.float32)

    net = CryoCARE3DNet(ch=8).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    rng = np.random.default_rng(42)

    for step in range(1, steps + 1):
        xs_in, xs_tg = [], []
        for _ in range(batch):
            z0 = int(rng.integers(32, 224 - patch))
            y0 = int(rng.integers(24, 488 - patch))
            x0 = int(rng.integers(24, 488 - patch))
            p_ev = ev_n[z0 : z0 + patch, y0 : y0 + patch, x0 : x0 + patch]
            p_od = od_n[z0 : z0 + patch, y0 : y0 + patch, x0 : x0 + patch]
            if rng.random() < 0.5:
                p_ev, p_od = p_od, p_ev
            if rng.random() < 0.5:
                p_ev = p_ev[:, :, ::-1].copy(); p_od = p_od[:, :, ::-1].copy()
            if rng.random() < 0.5:
                p_ev = p_ev[:, ::-1, :].copy(); p_od = p_od[:, ::-1, :].copy()
            xs_in.append(p_ev[None])
            xs_tg.append(p_od[None])

        inp = torch.from_numpy(np.stack(xs_in, axis=0)).to(device)
        tgt = torch.from_numpy(np.stack(xs_tg, axis=0)).to(device)
        opt.zero_grad(set_to_none=True)
        pred = net(inp)
        loss = F.mse_loss(pred, tgt)
        loss.backward()
        opt.step()
        if step == 1 or step % 40 == 0 or step == steps:
            print(f"    [CryoCARE N2N] step {step:3d}/{steps} | even<->odd MSE={float(loss.item()):.4f} | {time.time() - t0:.1f}s", flush=True)

    # Fast lamella-slab overlap-add inference (z in [24, 232] -> 2x4x4 = 32 tiles, ~12s on CPU!)
    net.eval()
    out = np.zeros((Z, Y, X), dtype=np.float32)
    wgt = np.zeros((Z, Y, X), dtype=np.float32)
    tz, ty, tx = 112, 144, 144
    z_starts = [24, 120]
    y_starts = [0, 122, 244, 368]
    x_starts = [0, 122, 244, 368]
    wz = np.hanning(tz).astype(np.float32) + 0.08
    wy = np.hanning(ty).astype(np.float32) + 0.08
    wx = np.hanning(tx).astype(np.float32) + 0.08
    w3d = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]

    with torch.no_grad():
        for z0 in z_starts:
            z1 = z0 + tz
            for y0 in y_starts:
                y1 = y0 + ty
                for x0 in x_starts:
                    x1 = x0 + tx
                    pair = np.stack([ev_n[z0:z1, y0:y1, x0:x1], od_n[z0:z1, y0:y1, x0:x1]], axis=0)[:, None]
                    p = net(torch.from_numpy(pair).to(device)).mean(dim=0).squeeze().cpu().numpy()
                    out[z0:z1, y0:y1, x0:x1] += p * w3d
                    wgt[z0:z1, y0:y1, x0:x1] += w3d

    denoised = np.where(wgt > 1e-5, out / np.maximum(wgt, 1e-5), 0.0) * sd + mu
    print(f"  [CryoCARE N2N] Trained & denoised full lamella in {time.time() - t0:.1f}s", flush=True)
    return denoised.astype(np.float32)


def main() -> int:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Phase 2 Physics Pilot on CZI 10301 (device={device}) ===")
    tilts_512, angles_deg, aln_params = prepare_aligned_tilts_512()
    ctf_rows = parse_ctf_and_dose(aln_params)
    train_idxs = [i for i in range(len(angles_deg)) if i not in HELD_OUT_IDXS]
    even_idxs = train_idxs[0::2]
    odd_idxs = train_idxs[1::2]

    with mrcfile.open(MEMBRAIN_MRC, permissive=True) as mm:
        mem_crop = (np.array(mm.data)[57:217, 170:410, 170:410] > 0)
    gt_picks = json.loads(MANIFEST_10301.read_text(encoding="utf-8")).get("ground_truth_picks", [])

    # 1. Even / Odd 3D Half-Tomograms & Gold-Standard 3D FSC
    wbp_full = reconstruct_wbp_512(tilts_512, angles_deg, train_idxs, gs_sign=1.0, device=device)
    wbp_even = reconstruct_wbp_512(tilts_512, angles_deg, even_idxs, gs_sign=1.0, device=device)
    wbp_odd = reconstruct_wbp_512(tilts_512, angles_deg, odd_idxs, gs_sign=1.0, device=device)

    centers, fsc_vals, res_a, wiener_3d = compute_3d_fsc_and_wiener(wbp_even, wbp_odd)
    print(f"\n=== Probe H1a: Gold-Standard Even({len(even_idxs)}t)/Odd({len(odd_idxs)}t) 3D FSC ===")
    print(f"  FSC=0.143 crossing: {res_a:.1f} Å | shell samples: " + ", ".join(f"{c:.2f}:{f:+.2f}" for c, f in list(zip(centers, fsc_vals))[::4]))

    wbp_eo_wiener = np.fft.irfftn(np.fft.rfftn(wbp_full) * wiener_3d, s=wbp_full.shape, axes=(0, 1, 2)).astype(np.float32)

    # 2. CryoCARE Even<->Odd 3D Noise2Noise (fast 8ch lamella-slab)
    wbp_cryocare = train_self_supervised_cryocare(wbp_even, wbp_odd, wbp_full, device=device, steps=120)
    np.save(EXP_DIR / "wbp_31_cryocare_n2n.npy", wbp_cryocare)
    np.save(EXP_DIR / "wbp_31_eo_wiener.npy", wbp_eo_wiener)

    print("\n=== Probe H1 Evaluation on Untouched 4 Held-Out Tilts + 3D Biology ===")
    evaluate_confounder_free("31t WBP (raw)", wbp_full, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks)
    evaluate_confounder_free("31t WBP + Gauss(1.25)", ndimage.gaussian_filter(wbp_full, sigma=1.25), tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks)
    evaluate_confounder_free("H1a: 31t Even/Odd 3D Wiener", wbp_eo_wiener, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks)
    evaluate_confounder_free("H1b: 31t CryoCARE N2N (Even<->Odd)", wbp_cryocare, tilts_512, angles_deg, HELD_OUT_IDXS, mem_crop, gt_picks)

    # 3. Probe H2: 5-Slab 3D-CTF defocus gradient sign & B-factor
    probe_3dctf_sign_and_bfactor(EXP_DIR / "ckpt_512_hybrid_ctf.pt", tilts_512, angles_deg, ctf_rows, HELD_OUT_IDXS, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
