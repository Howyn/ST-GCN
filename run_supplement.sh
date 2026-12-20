#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=work_dir/supplement_2026
mkdir -p "$out"
export PYTHONPATH="$PWD/$out/deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -f "$out/deps/thop/__init__.py" ]]; then
    python -m pip install --disable-pip-version-check --no-deps --target "$out/deps" thop==0.1.1.post2209072238
fi
python -u supplement.py --workers 4 --through "${1:-13}" 2>&1 | tee -a "$out/run.log"
