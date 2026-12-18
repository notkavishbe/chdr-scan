# ChDR-Scan: High-Vacuum Dual-Prism Cherenkov Diffraction Radiation (BL4S 2027)

Python simulation suite and BL4S 2027 proposal for **ChDR-Scan (v6.0)**—measuring the transverse evanescent field of 2.0–5.6 GeV DESY-II electrons via single-photon Cherenkov Diffraction Radiation (ChDR) inside a high-vacuum ($P \le 10^{-3}\text{ mbar}$) dual-prism geometry.

## Quick Start

```bash
pip install -r requirements.txt
python run_full_simulation.py
```

This runs the complete v6.0 simulation (~10 seconds) and outputs:
1. **25 um Aluminized Mylar Window MCS** (Highland formula vs. $|\theta_x| < 0.2\text{ mrad}$ two-arm cut)
2. **3-Energy DESY-II Campaign** ($2.0, 3.5, 5.6\text{ GeV}$; $5\times 10^5$ gap-selected events/energy)
3. **5-Parameter Nuisance Poisson-Crosstalk MLE** (floating `norm_scale`, `gamma_scale`, stage offset `b0`, symmetric gap error `delta_a`, and L/R efficiency ratio `eps_L/R`)
4. **`chdr_simulation_results.png`** (3-panel summary plot)

## Repository Contents

* `run_full_simulation.py` — End-to-end v6.0 simulation, Mylar MCS check, 5-parameter MLE, and plotting.
* `chdr_v6_vacuum.py` — 2D polarization-current ChDR interpolator ($L=50\text{ mm}$ UV-fused silica, $n=1.46$), vacuum pressure check ($P \le 10^{-3}\text{ mbar}$), SiPM DCR ($50\text{ kHz}$ in $4\text{ ns}$ gate) + $8\%$ crosstalk simulator, and 5-parameter MLE.
* `chdr_scan_proposal.tex` / `chdr_scan_proposal.pdf` — Formal BL4S 2027 scientific proposal (v6.0).
* `chdr_simulation_results.png` — Generated 3-panel results figure.
* *(Archive / earlier iterations)*: `chdr_physics_check.py`, `chdr_mc_mle.py`, `chdr_joint_fit.py`, `chdr_v5_dual.py`.

## Key Verified Results (`run_full_simulation.py`)

* **Vacuum requirement ($5.6\text{ GeV}$):** $2(n_{\text{gas}}-1) = 5.53\times 10^{-10}$ at $10^{-3}\text{ mbar}$ vs. $1/\gamma^2 = 8.33\times 10^{-9}$ ($6.6\%$ ratio, preserving evanescent regime).
* **Mylar MCS ($25\,\mu\text{m}$):** $\theta_0 = 40.9\,\mu\text{rad}$ ($2.0\text{ GeV}$), $23.4\,\mu\text{rad}$ ($3.5\text{ GeV}$), $14.6\,\mu\text{rad}$ ($5.6\text{ GeV}$); $100\%$ pass $|\theta_x| < 0.2\text{ mrad}$.
* **5-Parameter MLE Recovery (injected $b_0=+10\,\mu\text{m}$, $\delta a=+5\,\mu\text{m}$, $\epsilon_L/\epsilon_R=1.05$):**
  * `gamma_scale`: `1.0044 +/- 0.0364` (true `1.0000`)
  * `b0_offset`: `+10.97 +/- 4.21 um` (true `+10.00 um`)
  * `eps_L/R`: `1.0727 +/- 0.0979` (true `1.0500`)
