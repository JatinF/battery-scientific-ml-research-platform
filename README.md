# battery-scientific-ml-research-platform

**Scientific Machine Learning for Lithium-Ion Battery Intelligence**

Research-grade scientific machine learning platform for lithium-ion battery intelligence, combining physics-informed neural networks, temporal Transformers, electrochemical modeling, uncertainty quantification, and the experimental **BatteryFusion** hybrid architecture for battery health estimation (SOC/SOH), degradation forecasting, and remaining useful life (RUL) prediction.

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

## Architecture Highlights

- **Scientific Data Platform (`src/battery_ml/ingestion/`)**: Canonical `BatteryCycleRecord` schema, provenance manifests (`measured_experimental` vs `physics_simulated`), SHA256 checksums, and adapters for NASA PCoE, CALCE, MATR/Severson, and HUST.
- **Causal Feature Engineering (`src/battery_ml/features/`)**: Incremental capacity (`dQ/dV`), differential voltage (`dV/dQ`), thermal integrals, impedance growth, FFT energy, and strictly causal per-cell rolling/lagged sequences.
- **Electrochemical Physics (`src/battery_ml/physics/`)**: Positive-discharge Coulomb counting, chemistry-specific 1-RC Thevenin ECM, lumped thermal ODE, recovery-aware degradation penalty, PyBaMM adapter, and composite differentiable `PhysicsInformedLoss`.
- **Models (`src/battery_ml/models/`)**: Persistence, Linear/Ridge/Elastic Net, Random Forest, Gaussian Process Regression, LSTM, GRU, TCN, Temporal Transformer, Transformer Autoencoder, PINN, Masked Time-Series Transformer, Multitask Net, and **BatteryFusion**.
- **Rigorous Validation (`tests/`)**: Unit, integration, scientific correctness, data-leakage prevention, and regression suites.
- **Serving & Visualization**: FastAPI (`api/main.py`), ONNX export (`src/battery_ml/serving/onnx_export.py`), and Streamlit + Plotly dashboard (`dashboard/app.py`).
