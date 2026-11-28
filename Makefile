PYTHON ?= .venv/Scripts/python.exe
RUFF ?= .venv/Scripts/ruff.exe
PYTEST ?= .venv/Scripts/pytest.exe

.PHONY: data bench leakage-demo test report

data:
	$(PYTHON) -m scripts.download_data

bench:
	$(PYTHON) -m scripts.run_benchmark

leakage-demo:
	$(PYTHON) -m scripts.run_leakage_demo

test:
	$(RUFF) check src scripts tests
	$(PYTEST)

report:
	$(PYTHON) -m scripts.generate_report
