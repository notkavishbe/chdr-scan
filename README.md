# ChDR-Scan: High-Vacuum Dual-Prism Cherenkov Diffraction Radiation (BL4S 2027)

Python simulation suite and BL4S 2027 proposal for **ChDR-Scan (v7.0)**—measuring the transverse evanescent field of 2.0–5.6 GeV DESY-II electrons via single-photon Cherenkov Diffraction Radiation (ChDR) inside a high-vacuum ($P \le 10^{-3}\text{ mbar}$) dual-prism geometry.

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
python run_full_simulation.py
```

Outputs are written portably to `./outputs/` (configurable via `--out-dir`):
* `outputs/chdr_simulation_results.png` — 3-panel summary plot (2D ChDR yield, Left/Right self-calibration, propagated 25 $\mu$m Mylar MCS).
* `outputs/results_manifest.json` — Machine-readable manifest containing all fitted parameters, uncertainties, $5\times 5$ covariance matrix, and Hessian conditioning diagnostics.

## Repository Contents

* `chdr_v7_solver.py` — v7.0 2D polarization-current ChDR interpolator with Malitson Sellmeier dispersion $n(\lambda)$ for UV-fused silica, explicit TM/TE boundary coupling, propagated Mylar MCS tracking, and Hessian PSD/condition-number diagnostics.
* `run_full_simulation.py` — End-to-end simulation pipeline and manifest/plot generator.
* `tests/test_chdr.py` — Automated `pytest` suite (Sellmeier dispersion, monotonicity, Hessian positive-definiteness).
* `SCIENTIFIC_AUDIT.md` — Technical audit log tracking identified issues, severity, and resolution status.
* `chdr_scan_proposal.tex` / `chdr_scan_proposal.pdf` — Formal BL4S 2027 proposal draft.
* *(Earlier iterations retained for provenance)*: `chdr_physics_check.py`, `chdr_mc_mle.py`, `chdr_joint_fit.py`, `chdr_v5_dual.py`, `chdr_v6_vacuum.py`.

## Authoritative v7.0 Simulation Output (`outputs/results_manifest.json`)

From `python run_full_simulation.py` (`seed=2027`, $5\times 10^5$ raw gap events/energy at $2.0, 3.5, 5.6\text{ GeV}$):
* **Mylar MCS ($25\,\mu\text{m}$):** Propagated directly into track positions and filtered by $|\theta_x| < 0.2\text{ mrad}$ (`100.0000%` pass rate).
* **5-Parameter Nuisance MLE (Hessian PSD = `True`, `cond(H) = 1.07e+05`):**
  * `norm_scale`: `+1.0139 +/- 0.1087` (injected `+1.0000`)
  * `gamma_scale`: `+1.0565 +/- 0.0611` (injected `+1.0000`)
  * `b0_offset_um`: `+6.3493 +/- 6.2335 um` (injected `+10.0000 um`)
  * `delta_a_um`: `+8.8067 +/- 5.6343 um` (injected `+5.0000 um`)
  * `eps_LR_ratio`: `+1.0598 +/- 0.1414` (injected `+1.0500`)
