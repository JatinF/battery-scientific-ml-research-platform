# Contributing to battery-scientific-ml-research-platform

## Scientific Integrity Standards

1. **No fabricated results**: Every reported metric, figure, or table must originate from an executed experiment with traceable configuration, dataset version, random seed, and logs.
2. **Cell-level splits**: Never split adjacent cycles from the same battery cell across train and test partitions.
3. **Explicit data provenance**: Distinguish measured experimental datasets (NASA, CALCE, MATR, HUST) from physics-simulated (PyBaMM / ECM) and synthetic benchmark data.
4. **Reproducibility**: Pin random seeds, log software versions, and include unit, scientific, and leakage tests for new modules.

## Development Workflow

```bash
pip install -e ".[dev]"
pytest tests/
ruff check src/ tests/
```
