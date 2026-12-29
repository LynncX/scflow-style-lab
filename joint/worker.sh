#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
source ./env.sh
export PYTHONIOENCODING=utf-8
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0 >= 13000 && $2+0 > best {best=$2+0; gpu=$1} END {if(best) print gpu}')
if [ -z "$GPU" ]; then
    echo '{"error":"课程 GPU 显存不足，请稍后重试。"}'
    exit 1
fi
export CUDA_VISIBLE_DEVICES=$GPU
exec "$SCFLOW_PYTHON" -B -u live_worker.py
