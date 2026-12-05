#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
if [[ -x ".venv/bin/python" ]]; then PYTHON=".venv/bin/python"; fi

"$PYTHON" scripts/make_synthetic_data.py --config configs/smoke.yaml --overwrite
"$PYTHON" scripts/prepare_data.py --config configs/smoke.yaml
"$PYTHON" scripts/train_autoencoder.py --config configs/smoke.yaml
"$PYTHON" scripts/train_diffusion.py --config configs/smoke.yaml
"$PYTHON" scripts/finetune_physics.py --config configs/smoke.yaml
"$PYTHON" scripts/sample.py --config configs/smoke.yaml --checkpoint outputs/smoke/qrem.pt
"$PYTHON" scripts/evaluate.py --config configs/smoke.yaml --checkpoint outputs/smoke/qrem.pt
"$PYTHON" -m unittest discover -s tests -v
