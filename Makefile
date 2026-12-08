# Works on Windows (cmd.exe or sh) and Linux/macOS. All tools run from .venv.
.PHONY: setup setup-dl sandbox test lint format scan corpus bench labels-bench labels-model

ifeq ($(OS),Windows_NT)
BOOTSTRAP_PY ?= py -3.11
PY := .venv/Scripts/python.exe
else
BOOTSTRAP_PY ?= python3.11
PY := .venv/bin/python
endif

PIPELINE ?= .
SPLIT ?= train

setup:
	$(BOOTSTRAP_PY) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,data,ml]"

# torch built for CUDA 12.8 (RTX 50xx / Blackwell needs it); then the rest of the dl extra.
setup-dl:
	$(PY) -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
	$(PY) -m pip install -e ".[dl]"

# The sandbox image (Phase 3): python 3.11 + pandas/sklearn/xgboost/lightgbm + the runtime tracer.
sandbox:
	docker build -t faultline-sandbox sandbox/

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy src

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

scan:
	$(PY) -m faultline.cli scan $(PIPELINE)

corpus:
	$(PY) -m faultline.cli corpus fetch

bench:
	$(PY) -m faultline.cli bench --split $(SPLIT)

labels-bench:
	$(PY) -m faultline.cli labels bench --split $(SPLIT)

labels-model:
	$(PY) -m faultline.cli labels model --eval dev
