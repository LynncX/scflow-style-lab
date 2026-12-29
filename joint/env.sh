#!/usr/bin/env bash
# Sourced by the three launchers after changing to their own directory.
# Only use a trusted server-local .env. SSH does not forward local UI settings.
if [[ -f .env ]]; then
    source ./.env
fi
export SCFLOW_DATA="${SCFLOW_DATA:-$HOME}"
export SCFLOW_LAB="${SCFLOW_LAB:-$HOME/scflow-style-lab}"
export SCFLOW_SRC="${SCFLOW_SRC:-$SCFLOW_DATA/Experiments/scflow-member2-8fd7494}"
export SCFLOW_EVALUATOR="${SCFLOW_EVALUATOR:-$SCFLOW_LAB/runs/setup/fixed4_benchmark}"
export SCFLOW_PYTHON="${SCFLOW_PYTHON:-$SCFLOW_LAB/.venv/bin/python}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCFLOW_LAB/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export PYTHONPATH="$SCFLOW_SRC/src"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
