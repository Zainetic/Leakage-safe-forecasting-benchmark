PYTHON ?= .venv/Scripts/python.exe
RUFF ?= .venv/Scripts/ruff.exe
PYTEST ?= .venv/Scripts/pytest.exe

.PHONY: data bench leakage-demo probabilistic test report

data:
	$(PYTHON) -m scripts.download_data

bench:
	$(PYTHON) -m scripts.run_benchmark

leakage-demo:
	$(PYTHON) -m scripts.run_leakage_demo

probabilistic:
	$(PYTHON) -m scripts.run_probabilistic

test:
	$(RUFF) check src scripts tests
	$(PYTEST)

report:
	$(PYTHON) -m scripts.generate_report
