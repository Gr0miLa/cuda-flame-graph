#!/usr/bin/env bash

set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${project_dir}/build"
cuprof="${build_dir}/cuprof"
output="${project_dir}/benchmarks/results/kernel_overhead.tsv"
runs=5

benchmarks=(matrixMul softmax vectorAdd)

median() {
    sort -n | awk '
        { values[NR] = $1 }
        END {
            if (NR % 2 == 1) {
                print values[(NR + 1) / 2]
            } else {
                print (values[NR / 2] + values[NR / 2 + 1]) / 2
            }
        }
    '
}

measure() {
    local name="$1"
    local mode="$2"
    local binary="${build_dir}/benchmarks/kernelOverhead/${name}Overhead"
    local values=()
    local log
    local value

    for ((run = 1; run <= runs; ++run)); do
        printf '%s: %s %d/%d\n' "$name" "$mode" "$run" "$runs" >&2

        if [[ "$mode" == "baseline" ]]; then
            log="$("$binary" 2>&1 >/dev/null)"
        else
            log="$("$cuprof" \
                --stall-mode \
                --sampling-period-exp 10 \
                --activity-buffer-kb 1024 \
                "$binary" 2>&1 >/dev/null)"
        fi

        value="$(sed -n 's/.*average_ms=//p' <<< "$log")"
        if [[ -z "$value" ]]; then
            printf 'Не удалось прочитать average_ms для %s\n' "$name" >&2
            exit 1
        fi

        values+=("$value")
    done

    printf '%s\n' "${values[@]}" | median
}

[[ -x "$cuprof" ]] || {
    printf 'Не найден %s. Сначала соберите проект.\n' "$cuprof" >&2
    exit 1
}

mkdir -p "$(dirname "$output")"
printf 'kernel\tbaseline_ms\tprofiled_ms\toverhead_percent\n' > "$output"

for name in "${benchmarks[@]}"; do
    binary="${build_dir}/benchmarks/kernelOverhead/${name}Overhead"
    [[ -x "$binary" ]] || {
        printf 'Не найден %s. Сначала соберите бенчмарки.\n' "$binary" >&2
        exit 1
    }

    baseline="$(measure "$name" baseline)"
    profiled="$(measure "$name" profiled)"
    overhead="$(awk -v base="$baseline" -v prof="$profiled" \
        'BEGIN { printf "%.2f", (prof / base - 1) * 100 }')"

    printf '%s\t%s\t%s\t%s\n' \
        "$name" "$baseline" "$profiled" "$overhead" >> "$output"
done

cat "$output"
