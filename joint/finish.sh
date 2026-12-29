#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ./env.sh
for pid in "$1" "$2"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 5; done
done
"$SCFLOW_PYTHON" -u pack107.py "${@:3}"
if [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9000 ]; then
    echo "Insufficient free memory for evaluation"; exit 1
fi
export CUDA_VISIBLE_DEVICES=0
exec "$SCFLOW_PYTHON" -u metrics107.py
