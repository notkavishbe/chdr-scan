import numpy as np
from chdr_v7_solver import fused_silica_n, build_chdr_v7_interpolator, simulate_v7_campaign, fit_v7_with_diagnostics

def test_sellmeier_dispersion():
    n_430 = fused_silica_n(np.array([430.0]))[0]
    n_520 = fused_silica_n(np.array([520.0]))[0]
    assert 1.465 < n_430 < 1.470
    assert 1.460 < n_520 < 1.463
    assert n_430 > n_520  # normal dispersion

def test_chdr_yield_monotonic_in_b():
    sp = build_chdr_v7_interpolator(300, 480, L_m=0.05)
    vals = [sp.ev(b, 3.5) for b in [60.0, 120.0, 240.0, 480.0]]
    assert all(vals[i] > vals[i + 1] > 0 for i in range(len(vals) - 1))

def test_mle_hessian_positive_definite():
    rng = np.random.default_rng(101)
    sp_b = build_chdr_v7_interpolator(300, 480, L_m=0.05)
    sp_g = build_chdr_v7_interpolator(480, 560, L_m=0.05)
    dsets = []
    for E in [2.0, 3.5, 5.6]:
        xm, nLb, nRb, nLg, nRg, _ = simulate_v7_campaign(rng, sp_b, sp_g, N_raw_gap=100_000, E_gev=E)
        dsets.append((E, xm, nLb, nRb, nLg, nRg))
    _, errs, cov, diag = fit_v7_with_diagnostics(dsets, sp_b, sp_g)
    assert diag["is_psd"] is True
    assert np.all(np.isfinite(errs))
    assert np.all(np.diag(cov) > 0)
