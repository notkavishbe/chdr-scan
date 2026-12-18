import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from chdr_v6_vacuum import (
    build_chdr_interpolator,
    simulate_vacuum_dual_prism,
    fit_v6_full_nuisance,
    M_E_GEV,
)

def simulate_mylar_mcs(rng, E_gev: float, n_particles: int = 200_000, thickness_um: float = 25.0):
    """Highland formula MCS in 25 um aluminized Mylar (X0 = 28.7 cm)."""
    X0_um = 28.7e4
    x_over_X0 = thickness_um / X0_um
    p_mev = E_gev * 1000.0
    theta0 = (13.6 / p_mev) * np.sqrt(x_over_X0) * (1.0 + 0.038 * np.log(x_over_X0))
    # Projected 1D scattering angle theta_x
    theta_x = rng.normal(0.0, theta0, size=n_particles)
    return theta0, theta_x

if __name__ == "__main__":
    rng = np.random.default_rng(2027)
    print("=== 1. Building 2D ChDR Models (L=50 mm UV-Fused Silica, n=1.46) ===")
    sp_b = build_chdr_interpolator(300, 480, L_m=0.05, n=1.46, eps_opt=0.42)
    sp_g = build_chdr_interpolator(480, 560, L_m=0.05, n=1.46, eps_opt=0.42)

    print("\n=== 2. 25 um Aluminized Mylar Window MCS Simulation ===")
    mcs_data = {}
    for E in [2.0, 3.5, 5.6]:
        theta0, tx = simulate_mylar_mcs(rng, E)
        pass_frac = 100.0 * np.mean(np.abs(tx) < 0.2e-3)
        smear_20cm = theta0 * 0.20 * 1e6  # um over 20 cm drift
        mcs_data[E] = (theta0, tx)
        print(f"  E = {E:.1f} GeV: theta_0 = {theta0*1e6:.1f} urad | 20 cm drift smear = {smear_20cm:.1f} um | pass |theta_x|<0.2 mrad = {pass_frac:.4f}%")

    print("\n=== 3. Simulating Full 3-Energy DESY-II Campaign (500k gap events/energy) ===")
    energies = [2.0, 3.5, 5.6]
    dsets = []
    for E in energies:
        xm, nLb, nRb, nLg, nRg = simulate_vacuum_dual_prism(
            rng, sp_b, sp_g, N_gap_selected=500_000, E_gev=E,
            b0_offset_um=10.0, delta_a_um=5.0, eps_LR_ratio=1.05
        )
        dsets.append((E, xm, nLb, nRb, nLg, nRg))
        print(f"  E = {E:.1f} GeV: {len(xm)} clean events | Blue PE (L+R) = {np.sum(nLb)+np.sum(nRb)} | Green PE (L+R) = {np.sum(nLg)+np.sum(nRg)}")

    p_hat, errs = fit_v6_full_nuisance(dsets, sp_b, sp_g)
    print("\n=== 4. 5-Parameter Nuisance MLE Recovery ===")
    print(f"  norm_scale:  {p_hat[0]:.4f} +/- {errs[0]:.4f} (true = 1.0000)")
    print(f"  gamma_scale: {p_hat[1]:.4f} +/- {errs[1]:.4f} (true = 1.0000)")
    print(f"  b0_offset:   {p_hat[2]:+.2f} +/- {errs[2]:.2f} um (true = +10.00 um)")
    print(f"  delta_a:     {p_hat[3]:+.2f} +/- {errs[3]:.2f} um (true = +5.00 um)")
    print(f"  eps_L/R:     {p_hat[4]:.4f} +/- {errs[4]:.4f} (true = 1.0500)")

    # Generate 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=160)

    # Panel A: ChDR Yield vs b across energies
    b_vals = np.linspace(60, 550, 100)
    colors = {2.0: "#1f77b4", 3.5: "#2ca02c", 5.6: "#d62728"}
    for E in energies:
        yb = [sp_b.ev(b, E) for b in b_vals]
        yg = [sp_g.ev(b, E) for b in b_vals]
        axes[0].semilogy(b_vals, yb, color=colors[E], lw=2, label=f"Blue {E} GeV")
        axes[0].semilogy(b_vals, yg, color=colors[E], lw=1.4, ls="--", label=f"Green {E} GeV")
    axes[0].set_title("A. 2D ChDR Yield vs. Impact Parameter")
    axes[0].set_xlabel("Impact parameter b (um)")
    axes[0].set_ylabel("Mean Detected PE / electron")
    axes[0].set_ylim(1e-4, 3e-2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, ncol=2)

    # Panel B: Left vs Right Asymmetry at 3.5 GeV (from simulated campaign)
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
    axes[1].set_title(f"B. Dual-Prism Self-Calibration (b0_hat={p_hat[2]:+.1f} um)")
    axes[1].set_xlabel("Telescope Track x_meas (um)")
    axes[1].set_ylabel("Mean Blue PE / electron")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel C: Mylar Window MCS Angle Distribution
    for E in energies:
        _, tx = mcs_data[E]
        axes[2].hist(tx * 1e6, bins=80, range=(-250, 250), density=True,
                     histtype="step", lw=1.8, color=colors[E], label=f"{E} GeV")
    axes[2].axvline(-200, color="k", ls="--", lw=1.2, label="|theta_x| < 200 urad cut")
    axes[2].axvline(200, color="k", ls="--", lw=1.2)
    axes[2].set_title("C. 25 um Mylar Window MCS Angle")
    axes[2].set_xlabel("Scattering angle theta_x (urad)")
    axes[2].set_ylabel("Probability density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_png = r"C:\Users\WINDOWS\.gemini\antigravity\scratch\chdr_scan\chdr_simulation_results.png"
    plt.savefig(out_png)
    print(f"\nSaved plot to: {out_png}")
