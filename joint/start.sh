#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ./env.sh
for i in "$@"; do
    [[ "$i" = 0 || "$i" = 1 ]] || exit 1
    if [ "$(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 12000 ]; then
        echo "Insufficient memory $i"; continue
    fi
    CUDA_VISIBLE_DEVICES=$i nohup "$SCFLOW_PYTHON" -u run107.py "$i" >>"worker$i.log" 2>&1 </dev/null &
    echo "worker $i $!"
done
