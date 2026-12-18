import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chdr_v7_solver import (
    build_chdr_v7_interpolator,
    simulate_v7_campaign,
    fit_v7_with_diagnostics,
)

def main():
    parser = argparse.ArgumentParser(description="ChDR-Scan v7.0 End-to-End Simulation")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "outputs",
                        help="Output directory for plots and JSON manifest (default: ./outputs)")
    parser.add_argument("--seed", type=int, default=2027, help="Random seed")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    print("=== 1. Building v7.0 Polarization-Current ChDR Models (Sellmeier UV-Fused Silica) ===")
    sp_b = build_chdr_v7_interpolator(300, 480, L_m=0.05, eps_opt=0.42)
    sp_g = build_chdr_v7_interpolator(480, 560, L_m=0.05, eps_opt=0.42)

    energies = [2.0, 3.5, 5.6]
    print("\n=== 2. Simulating 3-Energy DESY-II Campaign (with Mylar MCS propagated into tracking) ===")
    dsets = []
    mcs_angles = {}
    campaign_summary = {}
    for E in energies:
        xm, nLb, nRb, nLg, nRg, tx = simulate_v7_campaign(
            rng, sp_b, sp_g, N_raw_gap=500_000, E_gev=E,
            b0_offset_um=10.0, delta_a_um=5.0, eps_LR_ratio=1.05
        )
        dsets.append((E, xm, nLb, nRb, nLg, nRg))
        mcs_angles[E] = tx
        pass_frac = 100.0 * np.mean(np.abs(tx) < 0.2e-3)
        blue_pe = int(np.sum(nLb) + np.sum(nRb))
        green_pe = int(np.sum(nLg) + np.sum(nRg))
        campaign_summary[str(E)] = {
            "clean_events": int(len(xm)),
            "blue_pe_total": blue_pe,
            "green_pe_total": green_pe,
            "mcs_pass_0p2mrad_pct": float(pass_frac),
        }
        print(f"  E = {E:.1f} GeV: {len(xm)} clean events | Blue PE = {blue_pe} | Green PE = {green_pe} | MCS pass = {pass_frac:.4f}%")

    p_hat, errs, cov, diag = fit_v7_with_diagnostics(dsets, sp_b, sp_g)
    print("\n=== 3. 5-Parameter Nuisance MLE Recovery & Diagnostics ===")
    names = ["norm_scale", "gamma_scale", "b0_offset_um", "delta_a_um", "eps_LR_ratio"]
    truth = [1.0, 1.0, 10.0, 5.0, 1.05]
    for name, val, err, tr in zip(names, p_hat, errs, truth):
        print(f"  {name:14s}: {val:+.4f} +/- {err:.4f} (injected = {tr:+.4f})")
    print(f"  Optimizer success = {diag['success']} | Hessian PSD = {diag['is_psd']} | cond(H) = {diag['cond_H']:.2e}")

    # Save machine-readable manifest
    manifest = {
        "model_version": "v7.0",
        "seed": args.seed,
        "campaign_summary": campaign_summary,
        "fitted_parameters": {
            n: {"value": float(v), "uncertainty": float(e), "injected": float(t)}
            for n, v, e, t in zip(names, p_hat, errs, truth)
        },
        "covariance_matrix": cov.tolist(),
        "diagnostics": diag,
    }
    manifest_path = out_dir / "results_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Generate 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=160)
    b_vals = np.linspace(60, 550, 100)
    colors = {2.0: "#1f77b4", 3.5: "#2ca02c", 5.6: "#d62728"}
    for E in energies:
        axes[0].semilogy(b_vals, [sp_b.ev(b, E) for b in b_vals], color=colors[E], lw=2, label=f"Blue {E} GeV")
        axes[0].semilogy(b_vals, [sp_g.ev(b, E) for b in b_vals], color=colors[E], lw=1.4, ls="--", label=f"Green {E} GeV")
    axes[0].set_title("A. v7.0 ChDR Yield vs. Impact Parameter")
    axes[0].set_xlabel("Impact parameter b (um)")
    axes[0].set_ylabel("Mean Detected PE / electron")
    axes[0].set_ylim(1e-4, 3e-2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, ncol=2)

    _, xm_35, nLb_35, nRb_35, _, _ = dsets[1]
    bins = np.linspace(-540, 540, 28)
    bc = 0.5 * (bins[:-1] + bins[1:])
    idx = np.clip(np.searchsorted(bins, xm_35) - 1, 0, len(bc) - 1)
    nt = np.bincount(idx, minlength=len(bc))
    mLb = np.bincount(idx, weights=nLb_35, minlength=len(bc)) / np.maximum(nt, 1)
    mRb = np.bincount(idx, weights=nRb_35, minlength=len(bc)) / np.maximum(nt, 1)
    axes[1].plot(bc, mLb, "o-", ms=3.5, color="#1f77b4", label="Left Prism (Blue)")
    axes[1].plot(bc, mRb, "s-", ms=3.5, color="#ff7f0e", label="Right Prism (Blue)")
    axes[1].axvline(0, color="gray", ls=":", lw=1)
    axes[1].set_title(f"B. Dual-Prism Self-Calibration (b0={p_hat[2]:+.1f} um)")
    axes[1].set_xlabel("Telescope Track x_meas (um)")
    axes[1].set_ylabel("Mean Blue PE / electron")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    for E in energies:
        axes[2].hist(mcs_angles[E] * 1e6, bins=80, range=(-250, 250), density=True,
                     histtype="step", lw=1.8, color=colors[E], label=f"{E} GeV")
    axes[2].axvline(-200, color="k", ls="--", lw=1.2, label="|theta_x| < 200 urad cut")
    axes[2].axvline(200, color="k", ls="--", lw=1.2)
    axes[2].set_title("C. Propagated 25 um Mylar MCS")
    axes[2].set_xlabel("Scattering angle theta_x (urad)")
    axes[2].set_ylabel("Probability density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plot_path = out_dir / "chdr_simulation_results.png"
    plt.savefig(plot_path)
    print(f"\nSaved plot:     {plot_path}")
    print(f"Saved manifest: {manifest_path}")

if __name__ == "__main__":
    main()
