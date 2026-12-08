#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-python3}"
[[ -f model/config.json ]] || { echo 'Run scripts/download_model.py first' >&2; exit 1; }
rm -rf dist deps
mkdir dist
pip_args=()
if [[ "$(uname -s)" == "Linux" ]]; then
    pip_args=(--extra-index-url https://download.pytorch.org/whl/cpu)
fi
"$python_bin" -m pip install --target deps -r requirements.txt ${pip_args[@]+"${pip_args[@]}"}
"$python_bin" scripts/build_package.py
"$python_bin" scripts/verify_package.py dist/cohere-transcribe-stt.zip
