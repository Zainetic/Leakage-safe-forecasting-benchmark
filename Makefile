ifeq ($(OS),Windows_NT)
	VENV_BIN := .venv/Scripts
	EXE := .exe
else
	VENV_BIN := .venv/bin
	EXE :=
endif

PYTHON ?= $(VENV_BIN)/python$(EXE)
RUFF ?= $(VENV_BIN)/ruff$(EXE)
PYTEST ?= $(VENV_BIN)/pytest$(EXE)

.PHONY: data verify-data bench leakage-demo probabilistic diagnostics print test test-fast report

data:
	$(PYTHON) -m scripts.download_data

verify-data:
	$(PYTHON) -m scripts.download_data --verify-manifest

bench:
	$(PYTHON) -m scripts.run_benchmark

leakage-demo:
	$(PYTHON) -m scripts.run_leakage_demo

probabilistic:
	$(PYTHON) -m scripts.run_probabilistic

diagnostics:
	$(PYTHON) -m scripts.run_diagnostics

print:
	$(PYTHON) -m scripts.print_results

test:
	$(RUFF) check src scripts tests
	$(RUFF) format --check src scripts tests
	$(PYTEST)

test-fast:
	$(RUFF) check src scripts tests
	$(RUFF) format --check src scripts tests
	$(PYTEST) -m "not chronos"

report:
	$(PYTHON) -m scripts.generate_report
