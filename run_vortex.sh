#!/usr/bin/env bash

set -e

if [ "$#" -ne 11 ]; then
    echo "usage: $0 cores warps threads clusters l1_kib l2_mib l3_mib driver vortex_dir spla_dir mtx_path" >&2
    exit 1
fi

cores="$1";   warps="$2";    threads="$3";   clusters="$4"
l1_kib="$5";  l2_mib="$6";   l3_mib="$7"
driver="$8";  vortex_dir="$9"; spla_dir="${10}"; mtx_path="${11}"

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SCRIPT="$(dirname "$(realpath "$vortex_dir")")/vortex3_env.sh"

if [ -f "$ENV_SCRIPT" ]; then
    source "$ENV_SCRIPT" "$driver" >/dev/null
else
    echo "[run_vortex.sh] env script not found: $ENV_SCRIPT" >&2
    exit 1
fi

export_block="$(python3 "$WORK_DIR/configure_vortex.py" \
    --vortex-dir="$vortex_dir" \
    --cores="$cores" --warps="$warps" --threads="$threads" --clusters="$clusters" \
    --l1-kib="$l1_kib" --l2-mib="$l2_mib" --l3-mib="$l3_mib" \
    --driver="$driver")"
eval "$export_block"

export VORTEX_PROFILING=1
cd "$spla_dir"
"$spla_dir/build/bfs" \
    --mtxpath="$mtx_path" \
    --niters=1 \
    --run-ref=true \
    --run-cpu=false \
    --run-gpu=true \
    --push-pull 3 \
    --platform=0 --device=0
