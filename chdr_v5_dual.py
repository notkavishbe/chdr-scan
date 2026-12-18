import numpy as np
from scipy.optimize import minimize
from chdr_joint_fit import build_chdr_interpolator

def simulate_dual_prism(rng, spline_blue, spline_green, N_triggers: int, E_gev: float,
                        gap_half_um: float = 600.0, sigma_beam_um: float = 800.0,
                        b_margin_um: float = 60.0, sigma_b_um: float = 15.0,
                        b0_offset_um: float = 10.0, tilt_mrad: float = 0.15,
                        dark_rate: float = 8e-5, halo_frac: float = 0.01, L_mm: float = 150.0):
    """
    Simulate symmetric Dual-Prism ChDR detector (gap = 2 * gap_half_um = 1.2 mm).
    Left prism at x = -gap_half_um, Right prism at x = +gap_half_um.
    Both prisms share the same rigid stage offset b0_offset_um (x_true = x_meas - b0_offset_um).
    """
    x_true = rng.normal(0.0, sigma_beam_um, size=N_triggers)
    x_meas = x_true + b0_offset_um + rng.normal(0.0, sigma_b_um, size=N_triggers)
    
    # Select tracks inside the clean air channel: b_L >= 60 um and b_R >= 60 um
    max_x = gap_half_um - b_margin_um
    mask = (np.abs(x_meas) <= max_x) & (np.abs(x_true) < gap_half_um)
    x_t = x_true[mask]
    x_m = x_meas[mask]
    n_sel = len(x_t)
    
    bL_true = gap_half_um + x_t
    bR_true = gap_half_um - x_t
    
    def eval_with_tilt(sp, b_arr):
        if tilt_mrad <= 0:
            return sp.ev(np.clip(b_arr, 15.0, 1200.0), np.full(n_sel, E_gev))
        half_span = 0.5 * L_mm * 1e3 * (tilt_mrad * 1e-3)
        offs = np.linspace(-half_span, half_span, 5)
        out = np.zeros(n_sel)
        for off in offs:
            out += sp.ev(np.clip(b_arr + off, 15.0, 1200.0), np.full(n_sel, E_gev)) / len(offs)
        return out

    mu_L_b = np.maximum(eval_with_tilt(spline_blue, bL_true), 0.0) + dark_rate
    mu_R_b = np.maximum(eval_with_tilt(spline_blue, bR_true), 0.0) + dark_rate
    mu_L_g = np.maximum(eval_with_tilt(spline_green, bL_true), 0.0) + dark_rate
    mu_R_g = np.maximum(eval_with_tilt(spline_green, bR_true), 0.0) + dark_rate
    
    n_Lb = rng.poisson(mu_L_b)
    n_Rb = rng.poisson(mu_R_b)
    n_Lg = rng.poisson(mu_L_g)
    n_Rg = rng.poisson(mu_R_g)
    
    # Inject halo clips independently on Left/Right walls
    halo_L = rng.random(n_sel) < halo_frac
    halo_R = rng.random(n_sel) < halo_frac
    n_Lb[halo_L] = rng.poisson(50.0, size=np.sum(halo_L))
    n_Rb[halo_R] = rng.poisson(50.0, size=np.sum(halo_R))
    
    keep = (n_Lb <= 5) & (n_Rb <= 5) & (n_Lg <= 5) & (n_Rg <= 5)
    return x_m[keep], n_Lb[keep], n_Rb[keep], n_Lg[keep], n_Rg[keep]

def fit_dual_multi_energy(datasets, sp_blue, sp_green, gap_half_um: float = 600.0,
                          sigma_b_model_um: float = 15.0, dark_rate: float = 8e-5):
    """
    Joint 4-channel (Left/Right x Blue/Green) Poisson MLE across multiple energies.
    Uses 2-um sufficient-statistic bins in x_meas.
    Fits (norm_scale, gamma_scale, b0_offset_um).
    """
    gh_x = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287])
    gh_w = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324]) / np.sqrt(np.pi)
    
    edges = np.linspace(-540.0, 540.0, 541)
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
        norm_s, gamma_s, b0 = params
        if norm_s <= 0.1 or gamma_s <= 0.3 or gamma_s > 2.0 or abs(b0) > 60.0:
            return 1e12
        ll = 0.0
        for E_gev, xc, nt, sLb, sRb, sLg, sRg in binned:
            E_eff = np.clip(gamma_s * E_gev, 1.2, 7.0)
            x_nodes = (xc[:, None] - b0) + sigma_b_model_um * np.sqrt(2.0) * gh_x[None, :]
            bL_nodes = np.clip(gap_half_um + x_nodes, 15.0, 1200.0)
            bR_nodes = np.clip(gap_half_um - x_nodes, 15.0, 1200.0)
            
            E_arr = np.full(bL_nodes.size, E_eff)
            muLb = np.maximum(norm_s * (sp_blue.ev(bL_nodes.ravel(), E_arr).reshape(bL_nodes.shape) @ gh_w) + dark_rate, 1e-12)
            muRb = np.maximum(norm_s * (sp_blue.ev(bR_nodes.ravel(), E_arr).reshape(bR_nodes.shape) @ gh_w) + dark_rate, 1e-12)
            muLg = np.maximum(norm_s * (sp_green.ev(bL_nodes.ravel(), E_arr).reshape(bL_nodes.shape) @ gh_w) + dark_rate, 1e-12)
            muRg = np.maximum(norm_s * (sp_green.ev(bR_nodes.ravel(), E_arr).reshape(bR_nodes.shape) @ gh_w) + dark_rate, 1e-12)
            
            ll += np.sum(sLb * np.log(muLb) - nt * muLb)
            ll += np.sum(sRb * np.log(muRb) - nt * muRb)
            ll += np.sum(sLg * np.log(muLg) - nt * muLg)
            ll += np.sum(sRg * np.log(muRg) - nt * muRg)
        return -ll

    res = minimize(neg_ll, x0=[1.0, 1.0, 0.0], method='L-BFGS-B',
                   bounds=[(0.2, 3.0), (0.4, 1.8), (-50.0, 50.0)],
                   options={'ftol': 1e-10, 'gtol': 1e-6})
    p_hat = res.x
    steps = np.array([1e-3, 1e-3, 0.2])
    H = np.zeros((3, 3))
    f0 = neg_ll(p_hat)
    for i in range(3):
        for j in range(i, 3):
            ei = np.zeros(3); ei[i] = steps[i]
            ej = np.zeros(3); ej[j] = steps[j]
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
    rng = np.random.default_rng(77)
    sp_b = build_chdr_interpolator(380, 480, L_m=0.15)
    sp_g = build_chdr_interpolator(480, 560, L_m=0.15)
    energies = [2.0, 3.5, 5.6]
    
    print("=== ChDR-Scan v5.0 Dual-Prism (1.2 mm gap) Joint 4-Channel Fit ===")
    print("Injecting b0 = +10.0 um, tilt = 0.15 mrad (1M triggers/energy)")
    g_hats, b0_hats, sig_gs, pulls_g, pulls_b0 = [], [], [], [], []
    for _ in range(8):
        dsets = []
        for E in energies:
            xm, nLb, nRb, nLg, nRg = simulate_dual_prism(
                rng, sp_b, sp_g, N_triggers=1_000_000, E_gev=E,
                b0_offset_um=10.0, tilt_mrad=0.15
            )
            dsets.append((E, xm, nLb, nRb, nLg, nRg))
        p_hat, errs = fit_dual_multi_energy(dsets, sp_b, sp_g)
        g_hats.append(p_hat[1])
        b0_hats.append(p_hat[2])
        sig_gs.append(errs[1])
        pulls_g.append((p_hat[1] - 1.0) / errs[1])
        pulls_b0.append((p_hat[2] - 10.0) / errs[2])
        
    print(f"  Mean gamma_scale: {np.mean(g_hats):.4f} +/- {np.std(g_hats):.4f} (mean reported err: {np.mean(sig_gs):.4f})")
    print(f"  gamma_scale pull: mean = {np.mean(pulls_g):+.3f}, std = {np.std(pulls_g):.3f}")
    print(f"  Mean b0_offset:   {np.mean(b0_hats):+.2f} um +/- {np.std(b0_hats):.2f} um (true = +10.00 um)")
    print(f"  b0_offset pull:   mean = {np.mean(pulls_b0):+.3f}, std = {np.std(pulls_b0):.3f}")
