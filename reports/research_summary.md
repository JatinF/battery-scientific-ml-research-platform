# Executed Research Summary

- Provenance: `physics_simulated` (`pybamm_thevenin_sim`)
- Split: `cell_level_holdout` (8 cells, 320 cycles)

| Model | SOH MAE (pp) | SOC MAE (pp) | RUL MAE (cycles) | Physics Violation | Params |
|---|---:|---:|---:|---:|---:|
| persistence | 2.367 | - | - | - | 12 |
| linear_regression | 0.000 | - | - | - | 12 |
| ridge | 0.051 | - | - | - | 12 |
| elastic_net | 0.137 | - | - | - | 12 |
| random_forest | 0.067 | - | - | - | 12 |
| lstm | 90.035 | 0.279 | nan | 0.500 | 55555 |
| gru | 90.948 | 0.084 | nan | 1.000 | 42243 |
| tcn | 92.163 | 0.138 | nan | 0.356 | 15747 |
| transformer | 88.449 | 0.020 | nan | 0.500 | 68099 |
| pinn | 28.242 | 42.016 | nan | 0.000 | 5187 |
| batteryfusion | 0.970 | 0.470 | nan | 0.000 | 94344 |

## Ablation Results

| ID | Description | SOH MAE (pp) | RUL MAE | Physics Violation |
|---|---|---:|---:|---:|
| FULL | Full BatteryFusion | 0.795 | nan | 0.000 |
| ABL-001 | No physics loss | 0.806 | nan | 0.000 |
| ABL-002 | No attention mechanism | 0.928 | nan | 0.000 |
| ABL-003 | No temperature features | 0.411 | nan | 0.000 |
| ABL-004 | No impedance features | 1.014 | nan | 0.000 |
| ABL-005 | No physics encoder | 0.702 | nan | 0.000 |
| ABL-006 | No cross-attention fusion | 0.941 | nan | 0.000 |
| ABL-008 | No regularization | 0.522 | nan | 0.000 |
| ABL-009 | No multitask heads | 0.477 | nan | 0.000 |
| ABL-010 | No uncertainty heads | 0.642 | nan | 0.000 |
