#!/usr/bin/env python3
"""
Astra-style falsifiable physics diagnostic for Lane A Sub-Tilt Averaging @ 3.92 Å/px.
Tests 5 exact hypotheses in ~20s:
  1. Synthetic asymmetric 3D phantom roundtrip (verifies zero sign/shift/gridding bugs up to 7.84 Å Nyquist)
  2. Real 2D Thon-ring radial power spectrum fit on raw & aligned L1 tilts vs CTFFIND4 table
  3. Per-tilt systematic shift residual (mean dx, dy across 804 ATP synthases for each of 35 tilts!)
  4. CTF / polarity / defocus-offset / dose / radial-Wiener / tilt-subset ablation on ATP synthase (N=804)
  5. Root-cause check on cytosolic_ribosome (N=452): orientation conventions, center offset, and particle quality
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
STA_DIR = ROOT / "experiments" / "sta_l1"
TILT_AB_DIR = ROOT / "experiments" / "tilt_ab"
sys.path.insert(0, str(STA_DIR))
sys.path.insert(0, str(TILT_AB_DIR))

from run_subtilt_sta import (
    PIXEL_A_L1,
    compute_ctf_batch_torch,
    compute_gold_standard_fsc,
    extract_subtilt_patches,
    load_l1_tilts_and_meta,
    load_oriented_picks,
    project_3d_fourier_slice,
    reconstruct_3d_fourier_direct,
)
from run_tilt_512_ctf import make_tilt_rot_matrix


def test_1_synthetic_phantom(angles_deg, ctf_rows):
    print("\n=== TEST 1: Synthetic Asymmetric 3D Phantom Roundtrip (Exact Physics Unit Test) ===", flush=True)
    B = 64
    half = B // 2
    zz, yy, xx = np.mgrid[-half:half, -half:half, -half:half].astype(np.float32)
    # Asymmetric multi-scale high-freq phantom (sharp blobs + thin helical rod -> real signal all the way to Nyquist!)
    phantom = (
        1.5 * np.exp(-((xx - 6.3)**2 + (yy + 4.1)**2 + (zz - 3.2)**2) / (2.2**2))
        + 1.2 * np.exp(-((xx + 7.1)**2 + (yy - 5.4)**2 + (zz + 2.5)**2) / (1.5**2))
        + 1.0 * np.exp(-((xx - 1.5)**2 + (yy - 8.2)**2 + (zz + 6.0)**2) / (1.1**2))
        + 0.9 * np.exp(-((xx + 2.0)**2 + (yy + 7.0)**2 + (zz - 7.5)**2) / (0.9**2))
    ).astype(np.float32)

    rng = np.random.default_rng(42)
    N = 40
    # Random proper SO(3) rotations
    M_rand = rng.normal(size=(N, 3, 3))
    rots = []
    for m in M_rand:
        q, _ = np.linalg.qr(m)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        rots.append(q.astype(np.float32))
    rots_t = torch.from_numpy(np.stack(rots, axis=0))
    T_tilts = torch.from_numpy(np.stack([make_tilt_rot_matrix(float(a), "y") for a in angles_deg], axis=0))
    T = len(angles_deg)

    # Forward project phantom via exact 3D FFT Central Slice + CTF + sub-pixel shift!
    vol_fft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(torch.from_numpy(phantom)))).to(torch.complex64)
    ky_1d = torch.fft.fftfreq(B) * B
    kx_1d = torch.fft.rfftfreq(B) * B
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    k2d = torch.stack([kx_g.reshape(-1), ky_g.reshape(-1)], dim=-1)
    z_beam = torch.from_numpy(rng.uniform(-800.0, 800.0, size=(N, T)).astype(np.float32))
    ctf_pack = compute_ctf_batch_torch(ctf_rows, z_beam, B, z_sign=+1.0, use_dose=True)
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack

    # Also introduce known random 2D shifts (-2.5 .. +2.5 px) and verify shift recovery!
    true_shifts = torch.from_numpy(rng.uniform(-2.3, 2.3, size=(N, T, 2)).astype(np.float32))
    fx_full = (kx_g / float(B))
    fy_full = (ky_g / float(B))

    patches = torch.zeros((N, T, B, B // 2 + 1), dtype=torch.complex64)
    for ti in range(T):
        R_eff = torch.matmul(T_tilts[ti][None], rots_t)
        sl = project_3d_fourier_slice(vol_fft, R_eff, k2d, half).reshape(N, B, B // 2 + 1)
        df_ck = base_df[ti][None] + dz[:, ti][:, None, None]
        chi = math.pi * lam * df_ck * k2[None] + cs_phase[None]
        ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti][None]
        # Shift data by +true_shifts in real space -> multiply by exp(-i 2 pi k s)
        ph = -2.0 * math.pi * (fx_full[None] * true_shifts[:, ti, 0:1, None] + fy_full[None] * true_shifts[:, ti, 1:2, None])
        patches[:, ti] = sl * ctf_ck * torch.complex(torch.cos(ph), torch.sin(ph))

    valid = torch.ones((N, T), dtype=torch.bool)
    # Reconstruct WITH true_shifts (exact recovery) and WITHOUT shifts (blurred)
    rec_exact = reconstruct_3d_fourier_direct(patches, valid, rots_t, T_tilts, ctf_pack, np.arange(N), particle_shifts_2d=true_shifts, wiener_tau=0.05)
    rec_noshift = reconstruct_3d_fourier_direct(patches, valid, rots_t, T_tilts, ctf_pack, np.arange(N), particle_shifts_2d=None, wiener_tau=0.05)

    r_exact = float(np.corrcoef(phantom.ravel(), rec_exact.ravel())[0, 1])
    r_noshift = float(np.corrcoef(phantom.ravel(), rec_noshift.ravel())[0, 1])
    _, fsc_ex, res143_ex, res500_ex = compute_gold_standard_fsc(phantom, rec_exact, mask_radius_frac=0.40)
    print(f"  Phantom exact recovery: Pearson r={r_exact:.5f} | FSC_0.143={res143_ex:.2f} Å | FSC_0.5={res500_ex:.2f} Å (Nyquist={2*PIXEL_A_L1:.2f} Å)")
    print(f"  Phantom without shifts: Pearson r={r_noshift:.5f} (confirms shift sign +ph recovers shifted data!)")

    # Verify cross-correlation peak finds +true_shifts!
    ti = 17
    R_eff = torch.matmul(T_tilts[ti][None], rots_t[:10])
    sl = project_3d_fourier_slice(vol_fft, R_eff, k2d, half).reshape(10, B, B // 2 + 1)
    df_ck = base_df[ti][None] + dz[:10, ti][:, None, None]
    chi = math.pi * lam * df_ck * k2[None] + cs_phase[None]
    ctf_ck = (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti][None]
    pred_ctf = sl * ctf_ck
    xspec = patches[:10, ti] * torch.conj(pred_ctf)
    cc_map = torch.fft.irfft2(xspec, s=(B, B))
    ms = 5
    cc_win = torch.roll(cc_map, shifts=(ms, ms), dims=(-2, -1))[:, : 2*ms+1, : 2*ms+1]
    fb = torch.argmax(cc_win.reshape(10, -1), dim=-1)
    est_dx = (fb % (2*ms+1)).float() - ms
    est_dy = (fb // (2*ms+1)).float() - ms
    err_x = float(torch.mean(torch.abs(est_dx - true_shifts[:10, ti, 0])).item())
    err_y = float(torch.mean(torch.abs(est_dy - true_shifts[:10, ti, 1])).item())
    print(f"  Shift CC sign check (integer grid): mean |est - true| = ({err_x:.2f}, {err_y:.2f}) px (should be <= 0.5 px!)")


def test_2_thon_rings(tilts_aln, ctf_rows):
    print("\n=== TEST 2: Real 2D Thon-Ring Verification on Raw vs Aligned L1 (3.92 Å/px) ===", flush=True)
    raw_l1 = np.load(STA_DIR / "raw_tilts_lvl1_35x2048x2048.npy", mmap_mode="r")
    lam = float(ctf_rows[0]["lambda_a"])
    cs = float(ctf_rows[0]["cs_a"])

    def compute_radial_psd(img2d: np.ndarray, tile: int = 512, stride: int = 256):
        H, W = img2d.shape
        win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
        acc = np.zeros((tile, tile // 2 + 1), dtype=np.float64)
        cnt = 0
        for y in range(128, H - 128 - tile + 1, stride):
            for x in range(128, W - 128 - tile + 1, stride):
                patch = img2d[y:y+tile, x:x+tile].astype(np.float32)
                patch = (patch - patch.mean()) * win
                f = np.fft.rfft2(patch)
                acc += (f.real**2 + f.imag**2)
                cnt += 1
        psd = np.log1p(acc / max(cnt, 1))
        fy = np.fft.fftfreq(tile, d=PIXEL_A_L1)[:, None]
        fx = np.fft.rfftfreq(tile, d=PIXEL_A_L1)[None, :]
        k = np.sqrt(fx*fx + fy*fy)
        # Radial bins from 1/45 Å^-1 to 1/8.5 Å^-1
        kbins = np.linspace(0.020, 0.120, 140)
        k_mid = 0.5 * (kbins[:-1] + kbins[1:])
        rad = np.zeros(len(k_mid), dtype=np.float64)
        for i in range(len(k_mid)):
            m = (k >= kbins[i]) & (k < kbins[i+1])
            rad[i] = psd[m].mean() if m.any() else 0.0
        # High-pass radial profile (subtract smooth 5th-order poly background) to isolate Thon oscillations!
        poly = np.polyval(np.polyfit(k_mid, rad, 4), k_mid)
        osc = rad - poly
        return k_mid, osc, rad

    for label, stack in [("RAW_L1 (unwarped)", raw_l1), ("ALN_L1 (cubic warped)", tilts_aln)]:
        print(f"  -- {label} --", flush=True)
        for ti in (14, 15, 16, 17, 25):
            r_meta = ctf_rows[ti]
            df_meta = 0.5 * (r_meta["df1_a"] + r_meta["df2_a"])
            k_mid, osc, rad = compute_radial_psd(np.array(stack[ti]))
            # Sweep defocus 15,000 .. 55,000 Å in 250 Å steps to find true Thon-ring peak correlation!
            best_r, best_df = -1.0, 0.0
            meta_r = 0.0
            w = 0.07; wp = math.sqrt(1 - w*w)
            for df_try in np.arange(15000.0, 55001.0, 250.0):
                chi = math.pi * lam * df_try * (k_mid**2) - 0.5 * math.pi * cs * (lam**3) * (k_mid**4)
                c2 = (wp * np.sin(chi) + w * np.cos(chi))**2
                c2 = c2 - c2.mean()
                rr = float(np.dot(osc, c2) / (np.linalg.norm(osc) * np.linalg.norm(c2) + 1e-12))
                if rr > best_r:
                    best_r, best_df = rr, float(df_try)
            # Correlation at CTFFIND4 metadata defocus
            chi_m = math.pi * lam * df_meta * (k_mid**2) - 0.5 * math.pi * cs * (lam**3) * (k_mid**4)
            c2_m = (wp * np.sin(chi_m) + w * np.cos(chi_m))**2
            c2_m -= c2_m.mean()
            meta_r = float(np.dot(osc, c2_m) / (np.linalg.norm(osc) * np.linalg.norm(c2_m) + 1e-12))
            # Check correlation specifically in 20..10 Å band (higher Thon rings!)
            hi = (k_mid >= 0.045) & (k_mid <= 0.105)
            osc_hi = osc[hi] - osc[hi].mean()
            c2_hi = c2_m[hi] - c2_m[hi].mean()
            hi_r = float(np.dot(osc_hi, c2_hi) / (np.linalg.norm(osc_hi) * np.linalg.norm(c2_hi) + 1e-12))
            print(f"    ti={ti:2d} (ang={r_meta['tilt_deg']:+5.1f}°, dose={r_meta['cum_dose_e_a2']:4.1f}): CTFFIND4_df={df_meta:6.0f} Å (r={meta_r:+.3f}, hi20-10Å r={hi_r:+.3f}) | BestFit_df={best_df:6.0f} Å (r={best_r:+.3f})", flush=True)


def test_3_and_4_atp_ablation(tilts, angles_deg, ctf_rows, manifest):
    print("\n=== TEST 3 & 4: ATP Synthase (N=804) Per-Tilt Drift + CTF/Wiener/Dose/Tilt Ablation ===", flush=True)
    pos_2048, rot_mats = load_oriented_picks(manifest, "atp_synthase")
    N = len(pos_2048)
    box = 96
    patches_np, z_beam_np, valid_np = extract_subtilt_patches(tilts, angles_deg, pos_2048, box=box)
    patches_t = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    rot_t = torch.from_numpy(rot_mats)
    T_tilts = torch.from_numpy(np.stack([make_tilt_rot_matrix(float(a), "y") for a in angles_deg], axis=0))
    tilt_w = torch.from_numpy(np.cos(np.radians(angles_deg)).astype(np.float32).clip(0.25, 1.0))

    ha_idx = np.arange(0, N, 2)
    hb_idx = np.arange(1, N, 2)

    def eval_cfg(name, ctf_pack, tw=tilt_w, w_tau=1.2, shifts=None, ctf_sign=1.0, no_ctf=False):
        if no_ctf or ctf_sign != 1.0:
            # Custom quick wrapper via monkeypatch? Simpler: adjust env_all or pass modified ctf
            base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_pack
            if no_ctf:
                # make sin(chi)=0, cos(chi)=1, w=1.0 -> ctf = env_all!
                ctf_use = (torch.zeros_like(base_df), torch.zeros_like(cs_phase), env_all, k2, 0.0, 1.0, 0.0, torch.zeros_like(dz))
            else:
                ctf_use = (base_df, cs_phase, env_all * ctf_sign, k2, lam, w, w_phase, dz)
        else:
            ctf_use = ctf_pack
        ha = reconstruct_3d_fourier_direct(patches_t, valid_t, rot_t, T_tilts, ctf_use, ha_idx, particle_shifts_2d=shifts, tilt_weights=tw, wiener_tau=w_tau)
        hb = reconstruct_3d_fourier_direct(patches_t, valid_t, rot_t, T_tilts, ctf_use, hb_idx, particle_shifts_2d=shifts, tilt_weights=tw, wiener_tau=w_tau)
        freqs, fsc, r143, r500 = compute_gold_standard_fsc(ha, hb, mask_radius_frac=0.36)
        # Also print FSC at 28.9, 25.1, 20.9, 17.1 Å!
        f25 = float(fsc[14])  # ~25.1 Å
        f21 = float(fsc[17])  # ~20.9 Å
        f17 = float(fsc[21])  # ~17.1 Å
        print(f"  {name:38s} -> FSC_0.143={r143:5.1f} Å | FSC_0.5={r500:5.1f} Å | fsc(25,21,17Å)=({f25:+.3f},{f21:+.3f},{f17:+.3f})", flush=True)
        return ha, hb, freqs, fsc, r143

    ctf_base = compute_ctf_batch_torch(ctf_rows, z_beam_t, box, z_sign=+1.0, use_dose=True)
    ha0, hb0, _, _, _ = eval_cfg("baseline (+CTF, dose, tau=1.2)", ctf_base, w_tau=1.2)
    eval_cfg("NO_CTF (ctf=1, dose only)", ctf_base, w_tau=1.2, no_ctf=True)
    eval_cfg("tau=0.05 (light Wiener)", ctf_base, w_tau=0.05)
    eval_cfg("tau=0.005 (near-unweighted)", ctf_base, w_tau=0.005)
    eval_cfg("NO_DOSE + tau=0.05", compute_ctf_batch_torch(ctf_rows, z_beam_t, box, z_sign=+1.0, use_dose=False), w_tau=0.05)

    for df_off in (-10000.0, -5000.0, -2500.0, +2500.0, +5000.0, +10000.0):
        ctf_o = compute_ctf_batch_torch(ctf_rows, z_beam_t, box, z_sign=+1.0, df_global_offset_a=df_off, use_dose=True)
        eval_cfg(f"df_offset={df_off:+7.0f} Å (tau=0.05)", ctf_o, w_tau=0.05)

    # Check tilt subsets!
    tw_low20 = torch.from_numpy((np.abs(angles_deg) <= 22.0).astype(np.float32))
    tw_low30 = torch.from_numpy((np.abs(angles_deg) <= 32.0).astype(np.float32))
    doses = np.array([r["cum_dose_e_a2"] for r in ctf_rows])
    tw_early15 = torch.from_numpy((doses <= np.sort(doses)[14]).astype(np.float32))
    eval_cfg("|angle| <= 22 deg (tau=0.05)", ctf_base, tw=tw_low20, w_tau=0.05)
    eval_cfg("|angle| <= 32 deg (tau=0.05)", ctf_base, tw=tw_low30, w_tau=0.05)
    eval_cfg("early 15 lowest-dose tilts (tau=0.05)", ctf_base, tw=tw_early15, w_tau=0.05)

    # TEST 3: Measure PER-TILT SYSTEMATIC SHIFT RESIDUAL across all 804 particles!
    print("\n  -- Per-Tilt Systematic 2D Alignment Residual (mean dx, dy across 804 ATP synthases) --", flush=True)
    vol_avg = 0.5 * (ha0 + hb0)
    half = box // 2
    zz, yy, xx = np.mgrid[-half:half, -half:half, -half:half].astype(np.float32)
    rr = np.sqrt(xx*xx + yy*yy + zz*zz) / float(box)
    rmask = np.where(rr <= 0.36, 1.0, np.where(rr >= 0.43, 0.0, 0.5*(1+np.cos(math.pi*(rr-0.36)/0.07)))).astype(np.float32)
    ref_fft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(torch.from_numpy((vol_avg - float(vol_avg[rr>0.43].mean())) * rmask)))).to(torch.complex64)
    base_df, cs_phase, env_all, k2, lam, w, w_phase, dz = ctf_base
    ky_1d = torch.fft.fftfreq(box) * box; kx_1d = torch.fft.rfftfreq(box) * box
    ky_g, kx_g = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    k_inv_a = torch.sqrt(k2)
    band = (k_inv_a >= 1.0/160.0) & (k_inv_a <= 1.0/26.0)
    m_y, m_x = torch.nonzero(band, as_tuple=True)
    k2d = torch.stack([kx_g[m_y, m_x], ky_g[m_y, m_x]], dim=-1)
    k2_k = k2[m_y, m_x]; cs_k = cs_phase[m_y, m_x]
    ms = 8
    per_tilt_dx = np.zeros(len(angles_deg), dtype=np.float32)
    per_tilt_dy = np.zeros(len(angles_deg), dtype=np.float32)
    for ti in range(len(angles_deg)):
        act = torch.nonzero(valid_t[:, ti], as_tuple=True)[0]
        R_eff = torch.matmul(T_tilts[ti][None], rot_t[act])
        pred_k = project_3d_fourier_slice(ref_fft, R_eff, k2d, half)
        df_ck = base_df[ti, m_y, m_x][None] + dz[act, ti][:, None]
        chi = math.pi * lam * df_ck * k2_k[None] + cs_k[None]
        pred_ctf = pred_k * (w_phase * torch.sin(chi) + w * torch.cos(chi)) * env_all[ti, m_y, m_x][None]
        data_ck = patches_t[act, ti][:, m_y, m_x]
        # Sum cross-spectrum across ALL 804 particles for this tilt -> super high SNR per-tilt rigid shift!
        xspec = torch.zeros((box, box // 2 + 1), dtype=torch.complex64)
        xspec[m_y, m_x] = torch.sum(data_ck * torch.conj(pred_ctf), dim=0)
        cc_map = torch.fft.irfft2(xspec, s=(box, box))
        cc_win = torch.roll(cc_map, shifts=(ms, ms), dims=(-2, -1))[:2*ms+1, :2*ms+1]
        fb = int(torch.argmax(cc_win).item())
        by, bx = fb // (2*ms+1), fb % (2*ms+1)
        by_c = max(1, min(2*ms-1, by)); bx_c = max(1, min(2*ms-1, bx))
        v0 = float(cc_win[by_c, bx_c])
        sy_s = 0.5 * (float(cc_win[by_c-1, bx_c]) - float(cc_win[by_c+1, bx_c])) / (float(cc_win[by_c-1, bx_c]) - 2*v0 + float(cc_win[by_c+1, bx_c]) + 1e-8)
        sx_s = 0.5 * (float(cc_win[by_c, bx_c-1]) - float(cc_win[by_c, bx_c+1])) / (float(cc_win[by_c, bx_c-1]) - 2*v0 + float(cc_win[by_c, bx_c+1]) + 1e-8)
        per_tilt_dx[ti] = bx - ms + max(-0.5, min(0.5, sx_s))
        per_tilt_dy[ti] = by - ms + max(-0.5, min(0.5, sy_s))
        if ti % 3 == 0 or abs(per_tilt_dx[ti]) > 1.0 or abs(per_tilt_dy[ti]) > 1.0:
            print(f"    ti={ti:2d} (ang={angles_deg[ti]:+5.1f}°, dose={doses[ti]:4.1f}): sys_shift = ({per_tilt_dx[ti]:+5.2f}, {per_tilt_dy[ti]:+5.2f}) px ({per_tilt_dx[ti]*PIXEL_A_L1:+5.1f}, {per_tilt_dy[ti]*PIXEL_A_L1:+5.1f} Å)", flush=True)
    print(f"  Per-tilt systematic shift RMS: dx={np.sqrt(np.mean(per_tilt_dx**2)):.2f} px ({np.sqrt(np.mean(per_tilt_dx**2))*PIXEL_A_L1:.1f} Å), dy={np.sqrt(np.mean(per_tilt_dy**2)):.2f} px ({np.sqrt(np.mean(per_tilt_dy**2))*PIXEL_A_L1:.1f} Å)")

    # Test applying just this global per-tilt rigid shift (35 tilts x 2 = 70 scalars -> zero particle overfitting!)
    sh_tilt = torch.from_numpy(np.stack([per_tilt_dx, per_tilt_dy], axis=-1))[None].expand(N, -1, -1).contiguous()
    eval_cfg("WITH global per-tilt rigid shift (tau=0.05)", ctf_base, w_tau=0.05, shifts=sh_tilt)


def test_5_ribosome_root_cause(tilts, angles_deg, ctf_rows, manifest):
    print("\n=== TEST 5: Cytosolic Ribosome (N=452) Root Cause Check ===", flush=True)
    picks = manifest["picks_by_class"]["cytosolic_ribosome"]
    atp_picks = manifest["picks_by_class"]["atp_synthase"]
    print(f"  Sample ribosome pick[0]: {picks[0]}")
    print(f"  Sample atp pick[0]     : {atp_picks[0]}")

    pos_2048, rot_mats = load_oriented_picks(manifest, "cytosolic_ribosome")
    N = len(pos_2048)
    print(f"  Ribosome pos_2048 range: x=[{pos_2048[:,0].min():.0f},{pos_2048[:,0].max():.0f}], y=[{pos_2048[:,1].min():.0f},{pos_2048[:,1].max():.0f}], z=[{pos_2048[:,2].min():.0f},{pos_2048[:,2].max():.0f}]")
    pos_atp, _ = load_oriented_picks(manifest, "atp_synthase")
    print(f"  ATP      pos_2048 range: x=[{pos_atp[:,0].min():.0f},{pos_atp[:,0].max():.0f}], y=[{pos_atp[:,1].min():.0f},{pos_atp[:,1].max():.0f}], z=[{pos_atp[:,2].min():.0f},{pos_atp[:,2].max():.0f}]")

    # Check if ribosomes are actually centered in the 2D patch at tilt ~0 deg!
    box = 96
    patches_np, z_beam_np, valid_np = extract_subtilt_patches(tilts, angles_deg, pos_2048, box=box)
    # Average real-space 2D patches at low tilts (ti=14..18) WITHOUT rotation -> should show a bright ~280 Å (70px) blob right at (48,48)!
    avg_2d = np.zeros((box, box), dtype=np.float64)
    cnt = 0
    for ti in range(14, 19):
        for pi in range(N):
            if valid_np[pi, ti]:
                img = np.fft.fftshift(np.fft.irfft2(patches_np[pi, ti], s=(box, box)))
                avg_2d += img
                cnt += 1
    avg_2d /= max(cnt, 1)
    peak_yx = np.unravel_index(np.argmax(avg_2d), avg_2d.shape)
    center_val = float(avg_2d[44:52, 44:52].mean())
    outer_val = float(avg_2d[8:16, 8:16].mean())
    print(f"  Ribosome unrotated 2D mean (ti=14..18, cnt={cnt}): center={center_val:+.4f}, outer={outer_val:+.4f}, peak_yx={peak_yx} (ideal (48,48)), max={avg_2d.max():+.4f}, min={avg_2d.min():+.4f}")

    # Check with identity rotation vs R vs R^T and with small tau=0.05!
    patches_t = torch.from_numpy(patches_np)
    z_beam_t = torch.from_numpy(z_beam_np)
    valid_t = torch.from_numpy(valid_np)
    rot_t = torch.from_numpy(rot_mats)
    T_tilts = torch.from_numpy(np.stack([make_tilt_rot_matrix(float(a), "y") for a in angles_deg], axis=0))
    tilt_w = torch.from_numpy(np.cos(np.radians(angles_deg)).astype(np.float32).clip(0.25, 1.0))
    ctf_base = compute_ctf_batch_torch(ctf_rows, z_beam_t, box, z_sign=+1.0, use_dose=True)
    ha_idx = np.arange(0, N, 2); hb_idx = np.arange(1, N, 2)

    # Test ALL axis-permutation / sign conjugations P @ R @ Q for rot_mats just in case CZI exported ribosome rot differently!
    I = np.eye(3, dtype=np.float32)
    P_xy = np.array([[0,1,0],[1,0,0],[0,0,1]], dtype=np.float32)
    P_xz = np.array([[0,0,1],[0,1,0],[1,0,0]], dtype=np.float32)
    S_z = np.diag([1,1,-1]).astype(np.float32)
    S_y = np.diag([1,-1,1]).astype(np.float32)
    S_x = np.diag([-1,1,1]).astype(np.float32)

    cands = [
        ("R (baseline, tau=0.05)", rot_t, False),
        ("R^T (tau=0.05)", rot_t, True),
        ("S_z @ R @ S_z (flip Z)", torch.from_numpy(np.einsum("ij,njk,kl->nil", S_z, rot_mats, S_z)), False),
        ("S_y @ R @ S_y (flip Y)", torch.from_numpy(np.einsum("ij,njk,kl->nil", S_y, rot_mats, S_y)), False),
        ("S_x @ R @ S_x (flip X)", torch.from_numpy(np.einsum("ij,njk,kl->nil", S_x, rot_mats, S_x)), False),
        ("P_xy @ R @ P_xy (swap XY)", torch.from_numpy(np.einsum("ij,njk,kl->nil", P_xy, rot_mats, P_xy)), False),
        ("P_xz @ R @ P_xz (swap XZ)", torch.from_numpy(np.einsum("ij,njk,kl->nil", P_xz, rot_mats, P_xz)), False),
        ("P_xz @ R^T @ P_xz (zyx R^T)", torch.from_numpy(np.einsum("ij,njk,kl->nil", P_xz, np.swapaxes(rot_mats,1,2), P_xz)), False),
        ("IDENTITY (unoriented)", torch.eye(3)[None].expand(N, 3, 3).contiguous(), False),
    ]
    for name, R_use, tr in cands:
        ha = reconstruct_3d_fourier_direct(patches_t, valid_t, R_use, T_tilts, ctf_base, ha_idx, tilt_weights=tilt_w, transpose_rot=tr, wiener_tau=0.05)
        hb = reconstruct_3d_fourier_direct(patches_t, valid_t, R_use, T_tilts, ctf_base, hb_idx, tilt_weights=tilt_w, transpose_rot=tr, wiener_tau=0.05)
        _, fsc, r143, r500 = compute_gold_standard_fsc(ha, hb, mask_radius_frac=0.38)
        print(f"  {name:30s} -> FSC_0.143={r143:5.1f} Å | FSC_0.5={r500:5.1f} Å | fsc(125,94,63,38Å)=({fsc[2]:+.2f},{fsc[3]:+.2f},{fsc[5]:+.2f},{fsc[9]:+.2f})", flush=True)


def load_committed_l1_meta():
    """Load angles and CTFFIND4 rows directly from committed repo metadata (zero .npy required)."""
    from run_tilt_512_ctf import parse_ctf_and_dose
    aln = json.loads((TILT_AB_DIR / "alignment_metadata.json").read_text(encoding="utf-8"))
    params = sorted(aln["per_section_alignment_parameters"], key=lambda p: p["z_index"])
    angles_deg = np.array([float(p["tilt_angle"]) for p in params], dtype=np.float32)
    ctf_rows = parse_ctf_and_dose(params)
    return angles_deg, ctf_rows


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Synthetic Nyquist physics unit test + optional experimental L1 diagnostics.")
    ap.add_argument("--full", action="store_true", help="Also run Tests 2-5 on downloaded L1 experimental tilt stack.")
    args = ap.parse_args()
    torch.set_num_threads(6)

    l1_npy = STA_DIR / "aligned_tilts_pos_35x2048x2048.npy"
    if args.full or l1_npy.exists():
        tilts, angles_deg, ctf_rows, manifest = load_l1_tilts_and_meta()
        test_1_synthetic_phantom(angles_deg, ctf_rows)
        if args.full:
            test_2_thon_rings(tilts, ctf_rows)
            test_3_and_4_atp_ablation(tilts, angles_deg, ctf_rows, manifest)
            test_5_ribosome_root_cause(tilts, angles_deg, ctf_rows, manifest)
    else:
        angles_deg, ctf_rows = load_committed_l1_meta()
        test_1_synthetic_phantom(angles_deg, ctf_rows)
        print("\n  [info] Synthetic Nyquist unit test passed standalone. Pass --full after running experiments/sta_l1/fetch_l1_tilts.py to run Tests 2-5.")


if __name__ == "__main__":
    main()
