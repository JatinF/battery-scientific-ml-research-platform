# BatteryFusion: Evaluating Physics-Informed Temporal Transformers for Lithium-Ion Battery Health Estimation and Lifetime Forecasting

> **Status**: Working research manuscript (preprint draft). Not peer-reviewed or accepted at any conference. All numerical results cited in `reports/research_summary.md` originate from executed runs with explicit provenance tags.

## Abstract
Accurate estimation of State of Charge (SOC), State of Health (SOH), and Remaining Useful Life (RUL) is central to electric vehicle (EV) and grid-scale Energy Storage System (ESS) reliability. Purely data-driven sequence models can violate electrochemical conservation laws and degrade under unseen operating conditions, whereas standalone equivalent circuit models (ECMs) struggle to capture complex multi-mechanism aging. We present **BatteryFusion**, an experimental hybrid architecture combining a cycle-aware Temporal Transformer, operating-condition and physics-parameter encoders, multi-head cross-attention fusion, a physics residual layer, and differentiable electrochemical loss terms (voltage residual, Coulomb-counting charge conservation, recovery-aware degradation, and feasibility bounds). We evaluate BatteryFusion under strict battery-cell-level holdout splits against classical baselines (Persistence, Linear/Ridge/Elastic Net, Random Forest), deep sequence models (LSTM, GRU, TCN, Temporal Transformer), and a standalone PINN, alongside ten controlled ablation studies (ABL-001 through ABL-010).

## 1. Scientific Problem Formulation
Given a causal sequence of cycle-level electrochemical, thermal, and impedance telemetry $\mathbf{X}_{1:t}$, operating conditions $\mathbf{c}_t$ (ambient temperature, C-rate, nominal capacity), and physical parameters $\mathbf{p}_t$ ($R_0, R_e, R_{ct}$), the objective is to jointly predict:
- **State of Health**: $\mathrm{SOH}_t = (Q_t / Q_{\mathrm{ref}}) \times 100$
- **State of Charge** (positive current = discharge): $\mathrm{SOC}_t = \mathrm{SOC}_0 - \frac{1}{3600 Q_{\mathrm{Ah}}}\int_0^t I(\tau)\,d\tau$
- **Remaining Useful Life**: $\mathrm{RUL}_t = t_{\mathrm{EOL}} - t$, with explicit right-censoring masks when $t_{\mathrm{EOL}}$ is unobserved.

## 2. Mathematical Foundations & Physics-Informed Loss
We couple the 1-RC Thevenin Equivalent Circuit Model:
$$V_t = \mathrm{OCV}(\mathrm{SOC}_t) - I_t R_0 - V_{RC,t}$$
and lumped thermal dynamics $C_{\mathrm{th}}\frac{dT}{dt} = I^2 R_{\mathrm{int}} - hA(T - T_{\mathrm{amb}})$ with a composite differentiable objective:
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{pred}} + \lambda_1\mathcal{L}_{\mathrm{voltage}} + \lambda_2\mathcal{L}_{\mathrm{conservation}} + \lambda_3\mathcal{L}_{\mathrm{degradation}} + \lambda_4\mathcal{L}_{\mathrm{bounds}} + \lambda_5\mathcal{L}_{\mathrm{reg}}$$
To avoid physically incorrect strict-monotonicity assumptions, $\mathcal{L}_{\mathrm{degradation}}$ permits small capacity recovery ripples ($\le 1.5$ percentage points) caused by rest-period relaxation or temperature shifts.

## 3. BatteryFusion Architecture
BatteryFusion processes $\mathbf{X}_{1:t}$ through a Temporal Transformer with sinusoidal cycle-aware positional encoding, projects operating conditions and physical parameters into scientific context tokens, fuses them via multi-head cross-attention, applies a physics residual block, and outputs multitask predictions (SOC, SOH, RUL, capacity) with heteroscedastic uncertainty heads. Every component is independently toggleable for controlled ablations.

## 4. Data Sources & Provenance
The platform implements ingestion adapters for NASA PCoE Battery Aging, NASA Randomized Usage, CALCE CS2/CX2, Severson/MATR, and HUST datasets, plus a PyBaMM/1-RC Thevenin physics-simulated generator (`provenance="physics_simulated"`). Measured experimental datasets and simulated trajectories are never mixed silently.

## 5. Experimental Methodology & Leakage Prevention
All evaluations enforce **battery-cell-level holdout splits** (`cell_level_holdout_split`), train-only feature scaling (`SequenceScalers.fit` on `train_idx` only), strictly causal rolling/lagged features, and automated leakage assertions (`tests/data_leakage/`).

## 6. Results, Ablations, and Limitations
- **Executed Verification Results**: See `reports/research_summary.md` and `artifacts/benchmark_results.json` / `artifacts/ablation_results.json`.
- **Scientific Limitations**:
  1. Local verification runs execute on physics-simulated 1-RC Thevenin + lumped-thermal trajectories when external NASA/CALCE/MATR archives are not downloaded locally.
  2. Chemistry-specific OCV and ECM parameters must be recalibrated per cell chemistry (LCO, LFP, NMC) rather than assumed universal.
  3. Cross-dataset transfer (NASA $\to$ CALCE) requires downloading both raw datasets via `make download-data`.
