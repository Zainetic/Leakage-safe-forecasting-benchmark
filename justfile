set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

venv_bin := if os_family() == "windows" { ".venv/Scripts" } else { ".venv/bin" }
exe := if os_family() == "windows" { ".exe" } else { "" }
python := venv_bin + "/python" + exe
ruff := venv_bin + "/ruff" + exe
pytest := venv_bin + "/pytest" + exe

default:
    just --list

data:
    {{python}} -m scripts.download_data

verify-data:
    {{python}} -m scripts.download_data --verify-manifest

bench:
    {{python}} -m scripts.run_benchmark

leakage-demo:
    {{python}} -m scripts.run_leakage_demo

probabilistic:
    {{python}} -m scripts.run_probabilistic

diagnostics:
    {{python}} -m scripts.run_diagnostics

print:
    {{python}} -m scripts.print_results

test:
    {{ruff}} check src scripts tests
    {{ruff}} format --check src scripts tests
    {{pytest}}

test-fast:
    {{ruff}} check src scripts tests
    {{ruff}} format --check src scripts tests
    {{pytest}} -m "not chronos"

report:
    {{python}} -m scripts.generate_report
