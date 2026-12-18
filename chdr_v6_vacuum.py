import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

ALPHA = 1.0 / 137.035999
M_E_GEV = 0.00051099895

def sipm_pde(lam_nm: np.ndarray) -> np.ndarray:
    """Blue-sensitive SiPM PDE."""
    pde = 0.45 * np.exp(-0.5 * ((lam_nm - 430.0) / 110.0) ** 2)
    return np.where((lam_nm < 300) | (lam_nm > 700), 0.0, pde)

def build_chdr_interpolator(lam_min_nm: float, lam_max_nm: float,
                            L_m: float = 0.05, n: float = 1.46,
                            eps_opt: float = 0.42, theta_acc_rad: float = 0.25):
    """
    Precompute 2D ChDR yield mu(b_um, E_gev) for L = 50 mm UV-fused silica (n = 1.46)
    with beveled exit face (eps_opt = 0.42 via vacuum viewport + dichroic).
    """
    b_grid_um = np.geomspace(15.0, 1200.0, 65)
    E_grid_gev = np.linspace(1.2, 7.0, 30)
    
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
        EFF = eps_opt * PDE * 0.35
        base = L_m * FT_PER_RAD * EFF * 1e-9
        for i, b_um in enumerate(b_grid_um):
            integ = base * np.exp(-2.0 * KAPPA * (b_um * 1e-6))
            int_psi = np.trapezoid(integ, psi_grid, axis=1)
            yield_table[i, j] = np.trapezoid(int_psi, lam_grid)
            
    return RectBivariateSpline(b_grid_um, E_grid_gev, yield_table, kx=3, ky=3)

def simulate_vacuum_dual_prism(rng, sp_b, sp_g, N_gap_selected: int, E_gev: float,
                               gap_half_um: float = 600.0, delta_a_um: float = 5.0,
                               b_margin_um: float = 60.0, sigma_b_um: float = 12.0,
                               b0_offset_um: float = 10.0, eps_LR_ratio: float = 1.05,
                               dark_rate: float = 2e-4, p_xtalk: float = 0.08,
                               halo_frac: float = 0.005):
    """
    Simulate N_gap_selected clean tracks inside |x_meas| <= 540 um (after upstream+downstream
    telescope angular cut |theta_x| < 0.2 mrad).
    Includes:
      - Stage offset b0_offset_um (+10 um)
      - Symmetric gap-width error delta_a_um (+5 um)
      - Left/Right optical efficiency mismatch eps_LR_ratio (1.05)
      - SiPM dark rate (2e-4 per 4 ns gate = 50 kHz DCR)
      - SiPM optical crosstalk (p_xtalk = 8% Borel/geometric cascade)
    """
    max_x = gap_half_um - b_margin_um
    # Uniform/truncated-Gaussian sampling across the 1.08 mm clean gap
    x_m = rng.uniform(-max_x, max_x, size=N_gap_selected)
    x_t = x_m - b0_offset_um + rng.normal(0.0, sigma_b_um, size=N_gap_selected)
    
    bL_true = np.clip((gap_half_um + delta_a_um) + x_t, 15.0, 1200.0)
    bR_true = np.clip((gap_half_um + delta_a_um) - x_t, 15.0, 1200.0)
    
    E_arr = np.full(N_gap_selected, E_gev)
    mu_Lb = eps_LR_ratio * np.maximum(sp_b.ev(bL_true, E_arr), 0.0) + dark_rate
    mu_Rb = np.maximum(sp_b.ev(bR_true, E_arr), 0.0) + dark_rate
    mu_Lg = eps_LR_ratio * np.maximum(sp_g.ev(bL_true, E_arr), 0.0) + dark_rate
    mu_Rg = np.maximum(sp_g.ev(bR_true, E_arr), 0.0) + dark_rate
    
    def sample_sipm(mu):
        prim = rng.poisson(mu)
        # Optical crosstalk: each primary avalanche triggers geometric/Borel secondaries
        extra = rng.negative_binomial(np.maximum(prim, 1), 1.0 - p_xtalk)
        return prim + np.where(prim > 0, extra, 0)

    n_Lb = sample_sipm(mu_Lb)
    n_Rb = sample_sipm(mu_Rb)
    n_Lg = sample_sipm(mu_Lg)
    n_Rg = sample_sipm(mu_Rg)
    
    halo_L = rng.random(N_gap_selected) < halo_frac
    halo_R = rng.random(N_gap_selected) < halo_frac
    n_Lb[halo_L] = rng.poisson(40.0, size=np.sum(halo_L))
    n_Rb[halo_R] = rng.poisson(40.0, size=np.sum(halo_R))
    
    keep = (n_Lb <= 5) & (n_Rb <= 5) & (n_Lg <= 5) & (n_Rg <= 5)
    return x_m[keep], n_Lb[keep], n_Rb[keep], n_Lg[keep], n_Rg[keep]

def fit_v6_full_nuisance(datasets, sp_b, sp_g, gap_half_um: float = 600.0,
                         sigma_b_um: float = 12.0, dark_rate: float = 2e-4, p_xtalk: float = 0.08):
    """
    Joint 4-channel MLE fitting 5 parameters:
      (norm_s, gamma_scale, b0_um, delta_a_um, eps_LR_ratio)
    Note: Mean PE with crosstalk is mu * (1 / (1 - p_xtalk)), so we scale expected PE
    by 1/(1 - p_xtalk) in the quasi-Poisson likelihood with a weak Day-1 gauge prior on delta_a (+/- 10 um).
    """
    gh_x = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287])
    gh_w = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324]) / np.sqrt(np.pi)
    xt_gain = 1.0 / (1.0 - p_xtalk)
    
    edges = np.linspace(-540.0, 540.0, 271)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned = []
    for E_gev, x_m, n_Lb, n_Rb, n_Lg, n_Rg in datasets:
        idx = np.clip(np.searchsorted(edges, x_m) - 1, 0, len(centers) - 1)
        nt = np.bincount(idx, minlength=len(centers)).astype(float)
        sLb = np.bincount(idx, weights=n_Lb, minlength=len(centers)).astype(float)
        sRb = np.bincount(idx, weights=n_Rb, minlength=len(centers)).astype(float)
        sLg = np.bincount(idx, weights=n_Lg, minlength=len(centers)).astype(float)
        sRg = np.bincount(idx, weights=n_Rg, minlength=len(centers)).astype(float)
        m = nt > 0
        binned.append((E_gev, centers[m], nt[m], sLb[m], sRb[m], sLg[m], sRg[m]))
        
    def neg_ll(params):
        norm_s, gamma_s, b0, da, eps_lr = params
        ll = -0.5 * (da / 10.0)**2  # +/- 10 um gauge-block prior
        for E_gev, xc, nt, sLb, sRb, sLg, sRg in binned:
            E_eff = np.clip(gamma_s * E_gev, 1.2, 7.0)
            x_nodes = (xc[:, None] - b0) + sigma_b_um * np.sqrt(2.0) * gh_x[None, :]
            bL_nodes = np.clip((gap_half_um + da) + x_nodes, 15.0, 1200.0)
            bR_nodes = np.clip((gap_half_um + da) - x_nodes, 15.0, 1200.0)
            
            E_arr = np.full(bL_nodes.size, E_eff)
            muLb = np.maximum(xt_gain * (norm_s * eps_lr * (sp_b.ev(bL_nodes.ravel(), E_arr).reshape(bL_nodes.shape) @ gh_w) + dark_rate), 1e-12)
            muRb = np.maximum(xt_gain * (norm_s * (sp_b.ev(bR_nodes.ravel(), E_arr).reshape(bR_nodes.shape) @ gh_w) + dark_rate), 1e-12)
            muLg = np.maximum(xt_gain * (norm_s * eps_lr * (sp_g.ev(bL_nodes.ravel(), E_arr).reshape(bL_nodes.shape) @ gh_w) + dark_rate), 1e-12)
            muRg = np.maximum(xt_gain * (norm_s * (sp_g.ev(bR_nodes.ravel(), E_arr).reshape(bR_nodes.shape) @ gh_w) + dark_rate), 1e-12)
            
            ll += np.sum(sLb * np.log(muLb) - nt * muLb) + np.sum(sRb * np.log(muRb) - nt * muRb)
            ll += np.sum(sLg * np.log(muLg) - nt * muLg) + np.sum(sRg * np.log(muRg) - nt * muRg)
        return -ll

    res = minimize(neg_ll, x0=[1.0, 1.0, 0.0, 0.0, 1.0], method='L-BFGS-B',
                   bounds=[(0.3, 2.5), (0.4, 1.8), (-40.0, 40.0), (-30.0, 30.0), (0.7, 1.4)],
                   options={'ftol': 1e-10, 'gtol': 1e-6})
    p_hat = res.x
    steps = np.array([2e-3, 2e-3, 0.3, 0.5, 2e-3])
    H = np.zeros((5, 5))
    f0 = neg_ll(p_hat)
    for i in range(5):
        for j in range(i, 5):
            ei = np.zeros(5); ei[i] = steps[i]
            ej = np.zeros(5); ej[j] = steps[j]
            if i == j:
                H[i, i] = (neg_ll(p_hat + ei) - 2.0 * f0 + neg_ll(p_hat - ei)) / (steps[i]**2)
            else:
                val = (neg_ll(p_hat + ei + ej) - neg_ll(p_hat + ei - ej)
                       - neg_ll(p_hat - ei + ej) + neg_ll(p_hat - ei - ej)) / (4.0 * steps[i] * steps[j])
                H[i, j] = H[j, i] = val
    cov = np.linalg.inv(H)
    errs = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    return p_hat, errs

if __name__ == "__main__":
    rng = np.random.default_rng(2027)
    sp_b = build_chdr_interpolator(300, 480, L_m=0.05, n=1.46, eps_opt=0.42)
    sp_g = build_chdr_interpolator(480, 560, L_m=0.05, n=1.46, eps_opt=0.42)
    
    print("=== 1. Vacuum Requirement Check (n_gas - 1 proportional to P) ===")
    for label, P_mbar in [("Air STP (1013 mbar)", 1013.25), ("Rough vac (1 mbar)", 1.0), ("High vac (1e-3 mbar)", 1e-3)]:
        n_minus_1 = 2.8e-4 * (P_mbar / 1013.25)
        two_dn = 2.0 * n_minus_1
        inv_g2_56 = 1.0 / (5.6 / M_E_GEV)**2
        print(f"  {label:22s}: 2(n-1) = {two_dn:.2e} vs 1/gamma^2(5.6 GeV) = {inv_g2_56:.2e} -> ratio = {two_dn/inv_g2_56:.2e}")

    print("\n=== 2. Derived Yields (L = 50 mm UV-Fused Silica n=1.46, E = 3.0 GeV) ===")
    for b_um in [60, 100, 200, 400]:
        print(f"  b = {b_um:3d} um -> Blue (300-480 nm): {sp_b.ev(b_um, 3.0):.5f} PE/e- | Green (480-560 nm): {sp_g.ev(b_um, 3.0):.5f} PE/e-")

    print("\n=== 3. Full 5-Parameter Nuisance Fit (6 trials, 500k gap-selected events/energy) ===")
    print("Injected: b0=+10 um, delta_a=+5 um, eps_L/R=1.05, DCR=50 kHz (2e-4/gate), xtalk=8%")
    g_hats, b0_hats, da_hats, eps_hats, sig_gs = [], [], [], [], []
    for _ in range(6):
        dsets = []
        for E in [2.0, 3.5, 5.6]:
            xm, nLb, nRb, nLg, nRg = simulate_vacuum_dual_prism(
                rng, sp_b, sp_g, N_gap_selected=500_000, E_gev=E
            )
            dsets.append((E, xm, nLb, nRb, nLg, nRg))
        p_hat, errs = fit_v6_full_nuisance(dsets, sp_b, sp_g)
        g_hats.append(p_hat[1]); sig_gs.append(errs[1])
        b0_hats.append(p_hat[2]); da_hats.append(p_hat[3]); eps_hats.append(p_hat[4])
    print(f"  gamma_scale: {np.mean(g_hats):.4f} +/- {np.std(g_hats):.4f} (Hessian err: {np.mean(sig_gs):.4f})")
    print(f"  b0_offset:   {np.mean(b0_hats):+.2f} +/- {np.std(b0_hats):.2f} um (true +10.0)")
    print(f"  delta_a:     {np.mean(da_hats):+.2f} +/- {np.std(da_hats):.2f} um (true +5.0)")
    print(f"  eps_L/R:     {np.mean(eps_hats):.4f} +/- {np.std(eps_hats):.4f} (true 1.0500)")
