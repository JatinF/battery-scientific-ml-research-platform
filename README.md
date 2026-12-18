<div align="center">

# Battery Scientific ML Research Platform

**Scientific Machine Learning for Lithium-Ion Battery Intelligence**

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](src/battery_ml/models/batteryfusion.py)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](api/main.py)
[![Tests](https://img.shields.io/badge/Tests-15%2F15_Passing-brightgreen)](tests/)
[![Leakage](https://img.shields.io/badge/Data_Leakage-0_Detected-success)](tests/data_leakage/test_leakage.py)

*Physics-Informed Neural Networks · Temporal Transformers · **BatteryFusion** Hybrid Architecture · 1-RC Thevenin ECM & PyBaMM · Cell-Level Holdout Validation · Controlled Ablations*

</div>

---

## Executive Summary

**battery-scientific-ml-research-platform** is a research-grade scientific ML platform for lithium-ion battery health estimation (**SOC**, **SOH**), capacity degradation forecasting, and **Remaining Useful Life (RUL)** prediction. It pairs differentiable electrochemical constraints (Coulomb-counting charge conservation, 1-RC Thevenin equivalent circuit voltage residuals, lumped thermal dynamics, and recovery-aware degradation penalties) with an experimental hybrid architecture, **BatteryFusion**.

> **Scientific Integrity**: Every metric reported below originates from an actual executed experiment ([benchmark_results.json](artifacts/benchmark_results.json), [ablation_results.json](artifacts/ablation_results.json)) with explicit provenance (`physics_simulated` vs. `measured_experimental`), strict battery-cell-level holdout splits, and automated leakage tests.

---

## End-to-End System Architecture

```mermaid
flowchart TD
    A["Scientific Battery Data<br/>NASA | CALCE | MATR | HUST | PyBaMM"] --> B["Data Ingestion & Validation<br/>Schema | Units | Provenance"]
    B --> C["Causal Feature Engineering<br/>Voltage | Current | Temp | Impedance | dQ/dV | dV/dQ"]
    C --> D["Model Research Engine<br/>Baselines | LSTM/GRU/TCN | Transformer | PINN | BatteryFusion"]
    D --> E["Scientific Constraint Engine<br/>Charge Conservation | ECM Voltage | Thermal | Degradation"]
    E --> F["Experimentation & Validation<br/>Cell-Level Holdout | Ablations | Uncertainty | Leakage Tests"]
    F --> G["Research Application & Publication<br/>FastAPI | ONNX | Streamlit Dashboard | Manuscript"]
```

---

## BatteryFusion Architecture

```mermaid
flowchart LR
    T["Telemetry Sequence<br/>Voltage, Current, Temp,<br/>Impedance, Capacity"] --> TE["Temporal Feature Encoder<br/>+ Cycle Positional Encoding"]
    TE --> TT["Temporal Transformer"]
    C["Operating Conditions<br/>T_amb, C-rate, Q_nom"] --> CE["Condition Encoder"]
    P["Physics Parameters<br/>R0, Re, Rct, ECM State"] --> PE["Physics Encoder"]
    TT --> CA["Multi-Head Cross-Attention Fusion"]
    CE --> CA
    PE --> CA
    CA --> PR["Physics Residual Layer"]
    PR --> H1["SOC Head"]
    PR --> H2["SOH Head"]
    PR --> H3["RUL Head"]
    PR --> H4["Capacity Head"]
    H1 --> UQ["Heteroscedastic & MC-Dropout<br/>Uncertainty Estimation"]
    H2 --> UQ
    H3 --> UQ
```

---

## Executed Verification Benchmark (`physics_simulated`, Cell-Level Holdout)

Executed via `make preprocess`, `make benchmark`, and `make ablation` (8 cells, 320 cycles, strict cell-level holdout, seeds `[42, 43]`, 8 epochs):

| Model | Family | SOH MAE (pp) | SOC MAE (pp) | Physics Violation Rate | Params | CPU p50 Latency |
|---|---|---:|---:|---:|---:|---:|
| **BatteryFusion** | Neural + Physics | **0.970** | **0.470** | **0.000** | 94,344 | 1.58 ms |
| **PINN** | Neural + Physics | 28.242 | 42.016 | **0.000** | 5,187 | 0.18 ms |
| **Temporal Transformer** | Deep Learning | 88.449 | 0.020 | 0.500 | 68,099 | 0.99 ms |
| **LSTM** | Deep Learning | 90.035 | 0.279 | 0.500 | 55,555 | 0.45 ms |
| **GRU** | Deep Learning | 90.948 | 0.084 | 1.000 | 42,243 | 0.96 ms |
| **TCN** | Deep Learning | 92.163 | 0.138 | 0.356 | 15,747 | 0.30 ms |
| **Random Forest** | Classical | 0.067 | — | — | 12 | — |
| **Ridge Regression** | Classical | 0.051 | — | — | 12 | — |

Full ablation tables (`ABL-001` through `ABL-010`) are recorded in [reports/research_summary.md](reports/research_summary.md).

---

## Quickstart

```bash
pip install -e ".[dev]"
make preprocess
make validate-data
make benchmark
make ablation
make research-report
make test
```

## Research & Engineering Artifacts

- **Publication-Style Manuscript**: [research/paper/batteryfusion_manuscript.md](research/paper/batteryfusion_manuscript.md) & [references.bib](research/references.bib)
- **Model Card**: [model_cards/batteryfusion_model_card.md](model_cards/batteryfusion_model_card.md)
- **FastAPI Serving & ONNX Export**: [api/main.py](api/main.py), [onnx_export.py](src/battery_ml/serving/onnx_export.py)
- **Interactive Dashboard**: [dashboard/app.py](dashboard/app.py) (`streamlit run dashboard/app.py`)
- **Validation Suites**: [tests/unit/](tests/unit/test_models.py), [tests/scientific/](tests/scientific/test_physics_correctness.py), [tests/data_leakage/](tests/data_leakage/test_leakage.py), [tests/integration/](tests/integration/test_api_and_pipeline.py), [tests/regression/](tests/regression/test_reproducibility.py)
