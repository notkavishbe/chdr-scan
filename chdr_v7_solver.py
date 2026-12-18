import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

ALPHA = 1.0 / 137.035999
M_E_GEV = 0.00051099895

def fused_silica_n(lam_nm: np.ndarray) -> np.ndarray:
    """
    Malitson (1965) Sellmeier dispersion equation for UV-grade fused silica (SiO2).
    Valid from 210 nm to 3700 nm.
    """
    lam_um = lam_nm * 1e-3
    l2 = lam_um ** 2
    n_sq = (
        1.0
        + (0.6961663 * l2) / (l2 - 0.0684043**2)
        + (0.4079426 * l2) / (l2 - 0.1162414**2)
        + (0.8974794 * l2) / (l2 - 9.896161**2)
    )
    return np.sqrt(np.maximum(n_sq, 1.0))

def sipm_pde(lam_nm: np.ndarray) -> np.ndarray:
    """Approximate blue-sensitive SiPM PDE (model input pending bench calibration)."""
    pde = 0.45 * np.exp(-0.5 * ((lam_nm - 430.0) / 110.0) ** 2)
    return np.where((lam_nm < 300) | (lam_nm > 700), 0.0, pde)

def build_chdr_v7_interpolator(lam_min_nm: float, lam_max_nm: float,
                               L_m: float = 0.05, eps_opt: float = 0.42,
                               theta_acc_rad: float = 0.25):
    """
    2D Polarization-Current ChDR yield interpolator mu(b_um, E_gev) for UV-fused silica
    including:
      1. Malitson Sellmeier dispersion n(lambda)
      2. Exact vacuum evanescent decay kappa = sqrt((k0/(gamma*beta))^2 + ky^2)
      3. Explicit TM + TE dielectric boundary coupling (replacing constant 0.35)
    """
    b_grid_um = np.geomspace(15.0, 1200.0, 65)
    E_grid_gev = np.linspace(1.2, 7.0, 30)

    psi_grid = np.concatenate([
        -np.geomspace(theta_acc_rad, 1e-5, 160),
        np.linspace(-1e-5, 1e-5, 33),
        np.geomspace(1e-5, theta_acc_rad, 160),
    ])
    lam_grid = np.linspace(lam_min_nm, lam_max_nm, 45)
    LAM, PSI = np.meshgrid(lam_grid, psi_grid, indexing="ij")
    LAM_M = LAM * 1e-9
    K0 = 2.0 * np.pi / LAM_M
    N_MAT = fused_silica_n(LAM)
    EPS = N_MAT ** 2
    PDE = sipm_pde(LAM)

    yield_table = np.zeros((len(b_grid_um), len(E_grid_gev)))
    for j, E_gev in enumerate(E_grid_gev):
        gamma = E_gev / M_E_GEV
        beta = np.sqrt(1.0 - 1.0 / gamma**2)

        # Transverse wavevector inside Cherenkov cone and normal wavevector in medium
        k_perp_med = K0 * np.sqrt(np.maximum(EPS - 1.0 / beta**2, 0.0))
        KY = k_perp_med * np.sin(PSI)
        KX_MED = k_perp_med * np.cos(PSI)
        KAPPA = np.sqrt((K0 / (gamma * beta))**2 + KY**2)

        # Dimensionless TM + TE polarization-current boundary transmission factor
        # derived from matching tangential E, H at the vacuum-dielectric interface
        tm_num = (EPS - 1.0) * KX_MED * KAPPA
        tm_den = (EPS * KAPPA)**2 + KX_MED**2
        te_num = (EPS - 1.0) * (KY**2) * KX_MED / np.maximum(KAPPA, 1e-12)
        te_den = (KAPPA**2 + KX_MED**2) * (EPS - 1.0 / beta**2)

        # Effective boundary coupling normalized to Frank-Tamm spectral density
        # In the relativistic small-ky limit (kappa << kx_med), boundary factor -> ~(2/pi)*(eps-1)/eps * ...
        # Here we evaluate the exact dimensionless Fresnel-polarization kernel:
        f_boundary = (2.0 / np.pi) * (
            (EPS * KX_MED**2) / np.maximum(tm_den, 1e-12) * ((EPS - 1.0) / EPS)
            + (KY**2 / np.maximum(K0**2 * (EPS - 1.0 / beta**2), 1e-12)) * (KX_MED**2 / np.maximum(KAPPA**2 + KX_MED**2, 1e-12))
        )
        # Scale by 0.25 half-space dipole factor for single-interface grazing excitation
        f_boundary = 0.25 * f_boundary

        FT_PER_RAD = (ALPHA / (LAM_M**2)) * (1.0 - 1.0 / (EPS * beta**2))
        base = L_m * FT_PER_RAD * f_boundary * eps_opt * PDE * 1e-9

        for i, b_um in enumerate(b_grid_um):
            integ = base * np.exp(-2.0 * KAPPA * (b_um * 1e-6))
            int_psi = np.trapezoid(integ, psi_grid, axis=1)
            yield_table[i, j] = np.trapezoid(int_psi, lam_grid)

    return RectBivariateSpline(b_grid_um, E_grid_gev, yield_table, kx=3, ky=3)

def simulate_v7_campaign(rng, sp_b, sp_g, N_raw_gap: int, E_gev: float,
                         gap_half_um: float = 600.0, delta_a_um: float = 5.0,
                         b_margin_um: float = 60.0, sigma_tel_um: float = 12.0,
                         b0_offset_um: float = 10.0, eps_LR_ratio: float = 1.05,
                         dark_rate: float = 2e-4, p_xtalk: float = 0.08,
                         halo_frac: float = 0.005, mylar_um: float = 25.0,
                         window_dist_m: float = 0.20, theta_cut_rad: float = 0.2e-3):
    """
    End-to-end event simulation propagating 25 um Mylar MCS directly into:
      1. Track position at the prism plane (x_true_prism = x_beam + theta_mcs * window_dist_m)
      2. Two-arm telescope angular cut |theta_meas| < theta_cut_rad
      3. SiPM Poisson + optical crosstalk + halo clips
    """
    X0_um = 28.7e4
    x_over_X0 = mylar_um / X0_um
    theta0 = (13.6 / (E_gev * 1000.0)) * np.sqrt(x_over_X0) * (1.0 + 0.038 * np.log(x_over_X0))

    max_x = gap_half_um - b_margin_um
    x_beam = rng.uniform(-max_x, max_x, size=N_raw_gap)
    theta_mcs = rng.normal(0.0, theta0, size=N_raw_gap)
    # Propagate MCS to prism plane
    x_true_prism = x_beam + theta_mcs * window_dist_m * 1e6

    # Two-arm telescope measurement of position and angle
    x_meas = x_true_prism + b0_offset_um + rng.normal(0.0, sigma_tel_um, size=N_raw_gap)
    theta_meas = theta_mcs + rng.normal(0.0, 0.03e-3, size=N_raw_gap)

    # Apply geometric gap veto + angular cut
    sel = (np.abs(x_meas) <= max_x) & (np.abs(theta_meas) < theta_cut_rad)
    x_t = x_true_prism[sel]
    x_m = x_meas[sel]
    n_sel = len(x_t)

    bL = np.clip((gap_half_um + delta_a_um) + x_t, 15.0, 1200.0)
    bR = np.clip((gap_half_um + delta_a_um) - x_t, 15.0, 1200.0)
    E_arr = np.full(n_sel, E_gev)

    mu_Lb = eps_LR_ratio * np.maximum(sp_b.ev(bL, E_arr), 0.0) + dark_rate
    mu_Rb = np.maximum(sp_b.ev(bR, E_arr), 0.0) + dark_rate
    mu_Lg = eps_LR_ratio * np.maximum(sp_g.ev(bL, E_arr), 0.0) + dark_rate
    mu_Rg = np.maximum(sp_g.ev(bR, E_arr), 0.0) + dark_rate

    def sample_sipm(mu):
        prim = rng.poisson(mu)
        extra = rng.negative_binomial(np.maximum(prim, 1), 1.0 - p_xtalk)
        return prim + np.where(prim > 0, extra, 0)

    n_Lb, n_Rb = sample_sipm(mu_Lb), sample_sipm(mu_Rb)
    n_Lg, n_Rg = sample_sipm(mu_Lg), sample_sipm(mu_Rg)

    halo_L = rng.random(n_sel) < halo_frac
    halo_R = rng.random(n_sel) < halo_frac
    n_Lb[halo_L] = rng.poisson(40.0, size=np.sum(halo_L))
    n_Rb[halo_R] = rng.poisson(40.0, size=np.sum(halo_R))

    keep = (n_Lb <= 5) & (n_Rb <= 5) & (n_Lg <= 5) & (n_Rg <= 5)
    return x_m[keep], n_Lb[keep], n_Rb[keep], n_Lg[keep], n_Rg[keep], theta_mcs

def fit_v7_with_diagnostics(datasets, sp_b, sp_g, gap_half_um: float = 600.0,
                            sigma_tel_um: float = 12.0, dark_rate: float = 2e-4, p_xtalk: float = 0.08):
    """
    Joint 5-parameter MLE with explicit Hessian conditioning and positive-definiteness diagnostics.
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
        ll = -0.5 * (da / 10.0)**2
        for E_gev, xc, nt, sLb, sRb, sLg, sRg in binned:
            E_eff = np.clip(gamma_s * E_gev, 1.2, 7.0)
            x_nodes = (xc[:, None] - b0) + sigma_tel_um * np.sqrt(2.0) * gh_x[None, :]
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

    res = minimize(neg_ll, x0=[1.0, 1.0, 0.0, 0.0, 1.0], method="L-BFGS-B",
                   bounds=[(0.3, 2.5), (0.4, 1.8), (-40.0, 40.0), (-30.0, 30.0), (0.7, 1.4)],
                   options={"ftol": 1e-10, "gtol": 1e-6})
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

    eigvals = np.linalg.eigvalsh(H)
    is_psd = bool(np.all(eigvals > 0))
    cond_H = float(np.linalg.cond(H))
    if not is_psd:
        raise RuntimeError(f"Hessian is not positive-definite! Eigenvalues: {eigvals}")
    cov = np.linalg.inv(H)
    errs = np.sqrt(np.diag(cov))
    return p_hat, errs, cov, {"success": bool(res.success), "cond_H": cond_H, "eigvals": eigvals.tolist(), "is_psd": is_psd}
