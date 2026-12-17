PYTHON ?= python
PIP ?= pip

.PHONY: install download-data validate-data preprocess \
        train-baselines train-transformer train-pinn train-batteryfusion \
        evaluate benchmark ablation cross-dataset uncertainty research-report \
        test scientific-validation leakage-validation dashboard serve

install:
	$(PIP) install -e ".[dev]"

download-data:
	$(PYTHON) -m battery_ml.cli download-data --output-dir data/raw

validate-data:
	$(PYTHON) -m battery_ml.cli validate-data --data-dir data/raw --manifest data/manifests/dataset_manifest.json

preprocess:
	$(PYTHON) -m battery_ml.cli preprocess --input-dir data/raw --output-dir data/processed

train-baselines:
	$(PYTHON) -m battery_ml.cli train --model baselines --config configs/experiments/exp001_baselines.yaml

train-transformer:
	$(PYTHON) -m battery_ml.cli train --model transformer --config configs/models/transformer.yaml

train-pinn:
	$(PYTHON) -m battery_ml.cli train --model pinn --config configs/models/pinn.yaml

train-batteryfusion:
	$(PYTHON) -m battery_ml.cli train --model batteryfusion --config configs/models/batteryfusion.yaml

evaluate:
	$(PYTHON) -m battery_ml.cli evaluate --artifacts-dir artifacts

benchmark:
	$(PYTHON) -m battery_ml.cli benchmark --config configs/experiments/benchmark_suite.yaml

ablation:
	$(PYTHON) -m battery_ml.cli ablation --config configs/ablations/ablation_suite.yaml

cross-dataset:
	$(PYTHON) -m battery_ml.cli cross-dataset --config configs/experiments/exp009_cross_dataset.yaml

uncertainty:
	$(PYTHON) -m battery_ml.cli uncertainty --artifacts-dir artifacts

research-report:
	$(PYTHON) -m battery_ml.cli research-report --artifacts-dir artifacts --output reports/research_summary.md

test:
	$(PYTHON) -m pytest tests/

scientific-validation:
	$(PYTHON) -m pytest tests/scientific/

leakage-validation:
	$(PYTHON) -m pytest tests/data_leakage/

dashboard:
	streamlit run dashboard/app.py

serve:
	uvicorn api.main:app --host 0.0.0.0 --port 8000
