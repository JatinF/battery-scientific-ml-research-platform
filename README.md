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

## Architecture Highlights

- **Scientific Data Platform (`src/battery_ml/ingestion/`)**: Canonical `BatteryCycleRecord` schema, provenance manifests (`measured_experimental` vs `physics_simulated`), SHA256 checksums, and adapters for NASA PCoE, CALCE, MATR/Severson, and HUST.
- **Causal Feature Engineering (`src/battery_ml/features/`)**: Incremental capacity (`dQ/dV`), differential voltage (`dV/dQ`), thermal integrals, impedance growth, FFT energy, and strictly causal per-cell rolling/lagged sequences.
- **Electrochemical Physics (`src/battery_ml/physics/`)**: Positive-discharge Coulomb counting, chemistry-specific 1-RC Thevenin ECM, lumped thermal ODE, recovery-aware degradation penalty, PyBaMM adapter, and composite differentiable `PhysicsInformedLoss`.
- **Models (`src/battery_ml/models/`)**: Persistence, Linear/Ridge/Elastic Net, Random Forest, Gaussian Process Regression, LSTM, GRU, TCN, Temporal Transformer, Transformer Autoencoder, PINN, Masked Time-Series Transformer, Multitask Net, and **BatteryFusion**.
- **Rigorous Validation (`tests/`)**: Unit, integration, scientific correctness, data-leakage prevention, and regression suites.
- **Serving & Visualization**: FastAPI (`api/main.py`), ONNX export (`src/battery_ml/serving/onnx_export.py`), and Streamlit + Plotly dashboard (`dashboard/app.py`).
