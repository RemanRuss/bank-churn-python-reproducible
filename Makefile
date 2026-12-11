.DEFAULT_GOAL := all
.PHONY: all setup check-env check-data reproduce demo benchmark test clean stability memory figures verify profile verify-profile
PYTHON ?= python
PIP_ARGS ?=
REPEATS ?= 3
JOBS ?= 2
OUT ?= results/reproduction
ifeq ($(OS),Windows_NT)
VENV_PYTHON := .venv/Scripts/python.exe
else
VENV_PYTHON := .venv/bin/python
endif

setup:
	$(PYTHON) -c "from pathlib import Path; import venv; p=Path('$(VENV_PYTHON)'); venv.EnvBuilder(with_pip=True).create('.venv') if not p.exists() else None"
	$(VENV_PYTHON) -m pip install $(PIP_ARGS) -r requirements.txt

check-env: setup
	$(VENV_PYTHON) -c "import numpy, scipy, pandas, sklearn, matplotlib, psutil, pytest"

check-data:
	$(PYTHON) -c "from pathlib import Path; p=Path('data/raw/Bank Customer Churn Prediction.csv'); assert p.is_file(), 'Missing real CSV: see README.md'"

all: test benchmark profile

demo: setup check-data
	$(VENV_PYTHON) demo.py --repeats 1 --output $(OUT)/demo

benchmark: setup check-data
	$(VENV_PYTHON) demo.py --repeats $(REPEATS) --output $(OUT)/final
	$(VENV_PYTHON) extra_experiments.py --repeats $(REPEATS) --jobs $(JOBS) --output $(OUT)/extra

profile: setup check-data
	$(VENV_PYTHON) -m optimization.profile_knn --repeats $(REPEATS) --output $(OUT)/profile
	$(VENV_PYTHON) -m optimization.verify_profile --output $(OUT)/profile

verify-profile: setup
	$(VENV_PYTHON) -m optimization.verify_profile

stability: setup check-data
	$(VENV_PYTHON) extra_experiments.py --only stability --repeats $(REPEATS) --output $(OUT)/extra

memory: setup check-data
	$(VENV_PYTHON) extra_experiments.py --only memory --repeats 1 --output $(OUT)/extra

figures: setup
	$(VENV_PYTHON) -m optimization.figures --output $(OUT)/figures

verify: setup
	$(VENV_PYTHON) -m optimization.verify_results

test: setup
	$(VENV_PYTHON) -m pytest

reproduce: setup check-data
	$(VENV_PYTHON) src/pipeline/01_prepare_data.py
	$(VENV_PYTHON) src/pipeline/02_train_models.py
	$(VENV_PYTHON) src/analysis/03_make_results.py
	$(VENV_PYTHON) src/analysis/04_render_report.py

clean:
	$(PYTHON) -c "from pathlib import Path; import shutil; shutil.rmtree('results/reproduction', ignore_errors=True); [p.unlink() for pattern in ('data/processed/*.csv','data/processed/*.json','artifacts/models/*.joblib','artifacts/models/*.json','results/tables/*.csv','results/figures/*.png','results/report/*.html') for p in Path('.').glob(pattern)]"
