set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

python := ".venv\\Scripts\\python.exe"
ruff := ".venv\\Scripts\\ruff.exe"
pytest := ".venv\\Scripts\\pytest.exe"

default:
    just --list

data:
    {{python}} -m scripts.download_data

bench:
    {{python}} -m scripts.run_benchmark

leakage-demo:
    {{python}} -m scripts.run_leakage_demo

probabilistic:
    {{python}} -m scripts.run_probabilistic

test:
    {{ruff}} check src scripts tests
    {{pytest}}

report:
    {{python}} -m scripts.generate_report
