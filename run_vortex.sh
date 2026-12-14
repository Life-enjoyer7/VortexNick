#!/usr/bin/env bash

set -e

if [ "$#" -lt 11 ] || [ "$#" -gt 15 ]; then
    echo "usage: $0 cores warps threads clusters l1_kib l2_mib l3_mib driver vortex_dir spla_dir mtx_path [wave_override] [rebuild=yes|no] [algo=pr|tc|bfs|sssp] [source=0]" >&2
    exit 1
fi

cores="$1";   warps="$2";    threads="$3";   clusters="$4"
l1_kib="$5";  l2_mib="$6";   l3_mib="$7"
driver="$8";  vortex_dir="$9"; spla_dir="${10}"; mtx_path="${11}"
wave_override="${12:-}"
rebuild="${13:-yes}"
algo="${14:-pr}"
source_v="${15:-0}"

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SCRIPT="$(dirname "$(realpath "$vortex_dir")")/vortex3_env.sh"

if [ -f "$ENV_SCRIPT" ]; then
    source "$ENV_SCRIPT" "$driver" >/dev/null
else
    echo "[run_vortex.sh] env script not found: $ENV_SCRIPT" >&2
    exit 1
fi

if [ "$rebuild" = "yes" ]; then
    export_block="$(python3 "$WORK_DIR/configure_vortex.py" \
        --vortex-dir="$vortex_dir" \
        --cores="$cores" --warps="$warps" --threads="$threads" --clusters="$clusters" \
        --l1-kib="$l1_kib" --l2-mib="$l2_mib" --l3-mib="$l3_mib" \
        --driver="$driver")"
    eval "$export_block"
else
    cfg_h="$vortex_dir/build/sw/VX_config.h"
    mismatch=0
    if [ ! -f "$cfg_h" ]; then
        echo "[run_vortex.sh] rebuild=no: не найден $cfg_h" >&2
        mismatch=1
    else
        check_cfg() {
            local got
            got="$(grep -m1 "#define $1 " "$cfg_h" | awk '{print $3}')"
            if [ "$got" != "$2" ]; then
                echo "[run_vortex.sh] rebuild=no: $1=$got, ожидалось $2" >&2
                mismatch=1
            fi
        }
        check_cfg VX_CFG_NUM_CORES    "$cores"
        check_cfg VX_CFG_NUM_CLUSTERS "$clusters"
        check_cfg VX_CFG_NUM_WARPS    "$warps"
        check_cfg VX_CFG_NUM_THREADS  "$threads"
    fi
    if [ "$mismatch" != 0 ]; then
        echo "[run_vortex.sh] rebuild=no невозможен: сборка не совпадает с конфигурацией cores=$cores clusters=$clusters warps=$warps threads=$threads. Повторите с rebuild=yes." >&2
        exit 2
    fi
    export VORTEX_DRIVER="$driver"
fi

if [ -n "$wave_override" ]; then
    export VORTEX_NUM_THREADS="$wave_override"
fi

export VORTEX_PROFILING=1
cd "$spla_dir"
case "$algo" in
    pr)
        "$spla_dir/build/pr" \
            --mtxpath="$mtx_path" \
            --niters=1 \
            --run-ref=true \
            --run-cpu=false \
            --run-gpu=true \
            --push-pull 3 \
            --platform=0 --device=0
        ;;
    tc)
        "$spla_dir/build/tc" \
            --mtxpath="$mtx_path" \
            --niters=1 \
            --run-ref=true \
            --run-cpu=false \
            --run-gpu=true \
            --platform=0 --device=0
        ;;
    bfs)
        "$spla_dir/build/bfs" \
            --mtxpath="$mtx_path" \
            --niters=1 \
            --run-ref=true \
            --run-cpu=false \
            --run-gpu=true \
            --push-pull 3 \
            --source="$source_v" \
            --platform=0 --device=0
        ;;
    sssp)
        "$spla_dir/build/sssp" \
            --mtxpath="$mtx_path" \
            --niters=1 \
            --run-ref=true \
            --run-cpu=false \
            --run-gpu=true \
            --push-pull 3 \
            --source="$source_v" \
            --platform=0 --device=0
        ;;
    *)
        echo "[run_vortex.sh] неизвестный algo='$algo' (ожидается pr|tc|bfs|sssp)" >&2
        exit 1
        ;;
esac
