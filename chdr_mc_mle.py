import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

ALPHA = 1.0 / 137.035999
M_E_GEV = 0.00051099895

def sipm_pde(lam_nm: np.ndarray) -> np.ndarray:
    """Blue-sensitive low-DCR SiPM PDE."""
    pde = 0.45 * np.exp(-0.5 * ((lam_nm - 430.0) / 110.0) ** 2)
    pde = np.where((lam_nm < 320) | (lam_nm > 700), 0.0, pde)
    return pde

def build_chdr_interpolator(lam_min_nm: float, lam_max_nm: float,
                            L_m: float = 0.15, n: float = 1.49,
                            eps_opt: float = 0.38, theta_acc_rad: float = 0.25):
    """
    Precomputes exact 2D ChDR yield mu(b_m, E_gev) on a fine grid and returns
    a fast 2D spline interpolator.
    """
    b_grid_um = np.geomspace(20.0, 1200.0, 60)
    E_grid_gev = np.linspace(1.5, 6.5, 26)
    
    psi_grid = np.concatenate([
        -np.geomspace(theta_acc_rad, 1e-5, 160),
        np.linspace(-1e-5, 1e-5, 33),
        np.geomspace(1e-5, theta_acc_rad, 160),
    ])
    lam_grid = np.linspace(lam_min_nm, lam_max_nm, 40)
    LAM, PSI = np.meshgrid(lam_grid, psi_grid, indexing='ij')
    LAM_M = LAM * 1e-9
    K0 = 2.0 * np.pi / LAM_M
    PDE = sipm_pde(LAM)
    
    yield_table = np.zeros((len(b_grid_um), len(E_grid_gev)))
    for j, E_gev in enumerate(E_grid_gev):
        gamma = E_gev / M_E_GEV
        beta = np.sqrt(1.0 - 1.0 / gamma**2)
        KY = K0 * np.sqrt(n**2 - 1.0 / beta**2) * np.sin(PSI)
        KAPPA = np.sqrt((K0 / (gamma * beta))**2 + KY**2)
        FT_PER_RAD = (ALPHA / (LAM_M**2)) * (1.0 - 1.0 / (n**2 * beta**2))
        EFF = eps_opt * PDE * 0.35  # 0.35 = Fresnel/half-space boundary factor
        base = L_m * FT_PER_RAD * EFF * 1e-9
        for i, b_um in enumerate(b_grid_um):
            b_m = b_um * 1e-6
            integ = base * np.exp(-2.0 * KAPPA * b_m)
            int_psi = np.trapezoid(integ, psi_grid, axis=1)
            yield_table[i, j] = np.trapezoid(int_psi, lam_grid)
            
    spline = RectBivariateSpline(b_grid_um, E_grid_gev, yield_table, kx=3, ky=3)
    return spline

def simulate_events(rng, spline, N_triggers: int, E_gev: float,
                    sigma_beam_um: float = 800.0, beam_center_um: float = 250.0,
                    b_min_um: float = 50.0, b_max_um: float = 600.0,
                    sigma_b_um: float = 15.0, tilt_mrad: float = 0.0,
                    b0_offset_um: float = 0.0, dark_rate_per_trig: float = 8e-5,
                    halo_frac: float = 0.01, L_mm: float = 150.0):
    """
    Simulates DESY-II single-electron triggers:
    - Beam electrons drawn from Gaussian centered near prism edge.
    - Telescope measures b_meas = b_true + b0_offset + N(0, sigma_b).
    - Residual tilt smears effective b along prism length L_mm.
    - Halo clips (halo_frac) inject >30 PE bulk Cherenkov.
    """
    # True impact parameter of beam electrons
    b_true = rng.normal(beam_center_um, sigma_beam_um, size=N_triggers)
    # Measured impact parameter by upstream telescope
    b_meas = b_true + b0_offset_um + rng.normal(0.0, sigma_b_um, size=N_triggers)
    
    # Analysis window cut on telescope-measured b
    mask_win = (b_meas >= b_min_um) & (b_meas <= b_max_um) & (b_true > 0.0)
    b_true_sel = b_true[mask_win]
    b_meas_sel = b_meas[mask_win]
    n_sel = len(b_true_sel)
    
    # Effective yield averaging over residual prism tilt along L_mm
    if tilt_mrad > 0:
        # 5-point Gauss/uniform average along [-L/2*tilt, +L/2*tilt]
        half_span_um = 0.5 * L_mm * 1e3 * (tilt_mrad * 1e-3)
        offsets = np.linspace(-half_span_um, half_span_um, 7)
        mu_true = np.zeros(n_sel)
        for off in offsets:
            b_eff = np.clip(b_true_sel + off, 20.0, 1200.0)
            mu_true += spline.ev(b_eff, np.full(n_sel, E_gev)) / len(offsets)
    else:
        mu_true = spline.ev(np.clip(b_true_sel, 20.0, 1200.0), np.full(n_sel, E_gev))
    
    mu_true = np.maximum(mu_true, 0.0) + dark_rate_per_trig
    n_pe = rng.poisson(mu_true)
    
    # Inject grazing halo clips (>30 PE)
    is_halo = rng.random(n_sel) < halo_frac
    n_pe[is_halo] = rng.poisson(50.0, size=np.sum(is_halo))
    
    # Apply n_pe <= 5 PE halo-rejection cut
    keep = n_pe <= 5
    return b_meas_sel[keep], n_pe[keep]

def fit_gamma_scale_mle(b_meas_um, n_pe, spline, E_gev: float,
                        sigma_b_model_um: float = 15.0, dark_rate: float = 8e-5):
    """
    Unbinned Poisson MLE fitting (norm_scale, gamma_scale) where
    gamma_eff = gamma_scale * gamma_true, convolved with telescope smearing sigma_b_model_um
    via 5-point Gauss-Hermite quadrature.
    """
    # 5-point Gauss-Hermite nodes and weights for N(0,1)
    gh_x = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287])
    gh_w = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324]) / np.sqrt(np.pi)
    
    # Precompute smeared b grid: shape (N_events, 5)
    b_nodes = np.clip(b_meas_um[:, None] + sigma_b_model_um * np.sqrt(2.0) * gh_x[None, :], 20.0, 1200.0)
    
    def neg_log_lik(params):
        norm_scale, gamma_scale = params
        if norm_scale <= 0.1 or gamma_scale <= 0.3 or gamma_scale > 2.5:
            return 1e12
        # Scaling gamma_eff = gamma_scale * gamma_true is equivalent to evaluating at E_eff = gamma_scale * E_gev
        # (up to beta=1, which holds to 1e-7 at GeV)
        E_eff = np.clip(gamma_scale * E_gev, 1.5, 6.5)
        mu_nodes = spline.ev(b_nodes.ravel(), np.full(b_nodes.size, E_eff)).reshape(b_nodes.shape)
        mu_pred = norm_scale * (mu_nodes @ gh_w) + dark_rate
        mu_pred = np.maximum(mu_pred, 1e-12)
        # Poisson log-likelihood (ignoring constant log(n!))
        ll = np.sum(n_pe * np.log(mu_pred) - mu_pred)
        return -ll

    res = minimize(neg_log_lik, x0=[1.0, 1.0], method='Nelder-Mead',
                   options={'xatol': 1e-4, 'fatol': 1e-4})
    # Numerical Hessian for standard error on gamma_scale
    eps = 1e-3
    f0 = res.fun
    g_hat = res.x[1]
    n_hat = res.x[0]
    f_plus = neg_log_lik([n_hat, g_hat + eps])
    f_minus = neg_log_lik([n_hat, g_hat - eps])
    d2 = (f_plus - 2.0 * f0 + f_minus) / (eps**2)
    sigma_g = 1.0 / np.sqrt(max(d2, 1e-6))
    return n_hat, g_hat, sigma_g

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print("Building 2D ChDR interpolators (L = 150 mm PMMA)...")
    sp_blue_14 = build_chdr_interpolator(380, 480, L_m=0.15, theta_acc_rad=0.25)
    sp_blue_3  = build_chdr_interpolator(380, 480, L_m=0.15, theta_acc_rad=0.05)
    
    # 1. Check k_y_max sensitivity across ENTIRE b in [50, 600] um
    print("\n=== 1. Aperture Acceptance (theta_acc: 14 deg -> 2.9 deg) Across b ===")
    for b_um in [50, 100, 200, 400, 600]:
        y14 = sp_blue_14.ev(b_um, 3.0)
        y3  = sp_blue_3.ev(b_um, 3.0)
        diff_pct = 100.0 * (y3 - y14) / y14
        print(f"  b = {b_um:3d} um: y(14 deg)={y14:.5f}, y(2.9 deg)={y3:.5f} | diff = {diff_pct:+.3f}%")
        
    # 2. Pull & Coverage Test (50 pseudo-experiments, E = 3.0 GeV, 500k triggers each)
    print("\n=== 2. Pull & Coverage Test (50 pseudo-experiments, 500k triggers @ 3.0 GeV) ===")
    pulls = []
    g_hats = []
    sigmas = []
    for _ in range(50):
        b_m, n_p = simulate_events(rng, sp_blue_14, N_triggers=500_000, E_gev=3.0)
        _, g_hat, sig_g = fit_gamma_scale_mle(b_m, n_p, sp_blue_14, E_gev=3.0)
        g_hats.append(g_hat)
        sigmas.append(sig_g)
        pulls.append((g_hat - 1.0) / sig_g)
    pulls = np.array(pulls)
    g_hats = np.array(g_hats)
    print(f"  Mean gamma_scale: {np.mean(g_hats):.4f} (true=1.0000)")
    print(f"  Empirical std:    {np.std(g_hats):.4f} | Mean reported sigma: {np.mean(sigmas):.4f}")
    print(f"  Pull mean:        {np.mean(pulls):+.3f} | Pull std: {np.std(pulls):.3f}")
    
    # 3. Quantitative Systematics Sensitivity (10M triggers high-stats for clean derivative)
    print("\n=== 3. Quantitative Systematics Sensitivity (at E = 3.0 GeV) ===")
    cases = [
        ("Residual tilt (0.15 mrad)", dict(tilt_mrad=0.15), 15.0),
        ("sigma_b miscalibrated (true 20 um, model 15 um)", dict(sigma_b_um=20.0), 15.0),
        ("Zero-point offset (b0 = +10 um)", dict(b0_offset_um=10.0), 15.0),
    ]
    for name, sim_kw, mod_sig in cases:
        b_m, n_p = simulate_events(rng, sp_blue_14, N_triggers=4_000_000, E_gev=3.0, **sim_kw)
        _, g_hat, sig_g = fit_gamma_scale_mle(b_m, n_p, sp_blue_14, E_gev=3.0, sigma_b_model_um=mod_sig)
        bias_pct = 100.0 * (g_hat - 1.0)
        print(f"  {name:48s} -> bias = {bias_pct:+.2f}% (+/- {100*sig_g:.2f}%)")
