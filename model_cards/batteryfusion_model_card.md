# Model Card: BatteryFusion (v0.1.0)

- **Architecture**: Physics-Informed Temporal Transformer with Condition & Physics Encoders, Multi-Head Cross-Attention Fusion, Physics Residual Layer, and Multitask Uncertainty Heads.
- **Intended Use**: Lithium-ion battery SOC, SOH, Capacity, and RUL research benchmarking under cell-level holdout evaluation.
- **Out-of-Scope Use**: Uncalibrated safety-critical BMS deployment without cell-specific chemistry validation and hardware-in-the-loop testing.
- **Inputs**: Causal cycle feature sequence `[B, T, 12]`, operating conditions `[B, 4]`, physics parameters `[B, 5]`.
- **Outputs**: `soc` (%), `soh` (%), `rul` (cycles), `capacity` (Ah), and predictive std (`soc_std`, `soh_std`, `rul_std`).
- **Evaluation Protocol**: Strict cell-level holdout (`tests/data_leakage/`), multi-seed reporting, physics feasibility violation rate, and CPU inference latency.
