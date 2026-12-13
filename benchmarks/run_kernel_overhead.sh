#!/usr/bin/env bash

set -euo pipefail
export LC_ALL=C

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${project_dir}/build"
cuprof="${build_dir}/cuprof"
wall_timer="${project_dir}/scripts/measure_wall_time.py"
analysis_script="${project_dir}/scripts/analyze_kernel_overhead.py"
analysis_python="${project_dir}/.venv/bin/python"
runs=1
kernel_mode="steady"
periods=(12)
buffers=(4 8 16 32 64 128 256 512 1024)
matrix_sizes=(2048 4096)
softmax_rows=(16384 65536)
softmax_columns=4096
vector_sizes=(
    $((64 * 1024 * 1024))
    $((128 * 1024 * 1024))
)
gelu_sizes=(
    $((64 * 1024 * 1024))
    $((128 * 1024 * 1024))
)
conv2d_sizes=(2048 4096)
reference_period=12
reference_buffer=1024
timestamp="$(date +%Y%m%d_%H%M%S)"
output_dir="${project_dir}/benchmarks/results/kernel_overhead_${timestamp}"

usage() {
    printf '%s\n' \
        "Запуск:" \
        "  benchmarks/run_kernel_overhead.sh [опции]" \
        "" \
        "Опции:" \
        "  --runs N             Независимых запусков каждой конфигурации (по умолчанию 1)" \
        "  --mode РЕЖИМ         cold или steady (по умолчанию steady)" \
        "  --output ПАПКА       Папка для результатов" \
        "  -h, --help           Показать справку"
}

fail() {
    printf 'Ошибка: %s\n' "$1" >&2
    exit 1
}

median() {
    sort -n | awk '
        { values[NR] = $1 }
        END {
            if (NR == 0) exit 1
            if (NR % 2 == 1) {
                print values[(NR + 1) / 2]
            } else {
                printf "%.6f\n", \
                    (values[NR / 2] + values[NR / 2 + 1]) / 2
            }
        }
    '
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --runs)
            [[ $# -ge 2 ]] || fail "после --runs нужно указать число"
            runs="$2"
            shift 2
            ;;
        --mode)
            [[ $# -ge 2 ]] || fail "после --mode нужно указать cold или steady"
            kernel_mode="$2"
            shift 2
            ;;
        --output)
            [[ $# -ge 2 ]] || fail "после --output нужно указать папку"
            output_dir="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail "неизвестная опция $1"
            ;;
    esac
done

[[ "$runs" =~ ^[1-9][0-9]*$ ]] || fail "--runs должен быть положительным числом"
[[ "$kernel_mode" == "cold" || "$kernel_mode" == "steady" ]] || \
    fail "--mode должен быть cold или steady"
[[ -x "$cuprof" ]] || fail "не найден $cuprof; сначала соберите проект"
command -v python3 >/dev/null 2>&1 || fail "не найден python3"
[[ -f "$wall_timer" ]] || fail "не найден $wall_timer"
[[ -f "$analysis_script" ]] || fail "не найден $analysis_script"
if [[ ! -x "$analysis_python" ]]; then
    analysis_python="$(command -v python3)"
fi
"$analysis_python" -c 'import pandas, matplotlib' >/dev/null 2>&1 || \
    fail "не установлены зависимости анализа; см. benchmarks/README.md"
command -v shuf >/dev/null 2>&1 || fail "не найден shuf"

benchmarks=(matrixMul softmax vectorAdd gelu conv2d)
for name in "${benchmarks[@]}"; do
    binary="${build_dir}/benchmarks/kernelOverhead/${name}Overhead"
    [[ -x "$binary" ]] || fail "не найден $binary; сначала соберите бенчмарки"
done

mkdir -p "$output_dir"
runs_file="${output_dir}/runs.tsv"
summary_file="${output_dir}/summary.tsv"
metadata_file="${output_dir}/metadata.tsv"
profiles_dir="${output_dir}/profiles"
mkdir -p "$profiles_dir"

experiment_started_at="$(date --iso-8601=seconds)"
experiment_started_epoch="$(date +%s)"
experiment_status="failed"
job_count=0
completed_jobs=0
temp_dir=""

finish_experiment() {
    exit_code=$?
    experiment_finished_at="$(date --iso-8601=seconds)"
    experiment_finished_epoch="$(date +%s)"
    elapsed_seconds=$((experiment_finished_epoch - experiment_started_epoch))
    elapsed_minutes="$(awk -v seconds="$elapsed_seconds" \
        'BEGIN { printf "%.2f", seconds / 60 }')"

    if [[ "$exit_code" -eq 0 ]]; then
        experiment_status="completed"
    elif [[ "$experiment_status" != "interrupted" ]]; then
        experiment_status="failed"
    fi

    analysis_status="not_run"
    analysis_log="${output_dir}/analysis.log"

    {
        printf 'key\tvalue\n'
        printf 'status\t%s\n' "$experiment_status"
        printf 'started_at\t%s\n' "$experiment_started_at"
        printf 'finished_at\t%s\n' "$experiment_finished_at"
        printf 'elapsed_seconds\t%s\n' "$elapsed_seconds"
        printf 'elapsed_minutes\t%s\n' "$elapsed_minutes"
        printf 'external_runs\t%s\n' "$runs"
        printf 'kernel_mode\t%s\n' "$kernel_mode"
        printf 'wall_clock\t%s\n' 'python time.monotonic_ns'
        printf 'period_exponents\t%s\n' "${periods[*]}"
        printf 'activity_buffers_kb\t%s\n' "${buffers[*]}"
        printf 'matrix_sizes\t%s\n' "${matrix_sizes[*]}"
        printf 'softmax_rows\t%s\n' "${softmax_rows[*]}"
        printf 'softmax_columns\t%s\n' "$softmax_columns"
        printf 'vector_sizes\t%s\n' "${vector_sizes[*]}"
        printf 'gelu_sizes\t%s\n' "${gelu_sizes[*]}"
        printf 'conv2d_sizes\t%s\n' "${conv2d_sizes[*]}"
        printf 'reference_period_exp\t%s\n' "$reference_period"
        printf 'reference_buffer_kb\t%s\n' "$reference_buffer"
        printf 'jobs\t%s\n' "$job_count"
        printf 'completed_jobs\t%s\n' "$completed_jobs"
    } > "$metadata_file"

    if [[ -n "$temp_dir" && -d "$temp_dir" ]]; then
        rm -rf -- "$temp_dir"
    fi

    if [[ "$exit_code" -eq 0 ]]; then
        if "$analysis_python" "$analysis_script" --input "$output_dir" \
            > "$analysis_log" 2>&1; then
            analysis_status="completed"
        else
            analysis_status="failed"
        fi
    fi
    printf 'analysis_status\t%s\n' "$analysis_status" >> "$metadata_file"

    printf '\nЭксперимент: %s\n' "$experiment_status" >&2
    printf 'Время: %s секунд (%s минут)\n' \
        "$elapsed_seconds" "$elapsed_minutes" >&2
    printf 'Конфигураций выполнено: %s/%s\n' \
        "$completed_jobs" "$job_count" >&2
    printf 'Результаты: %s\n' "$output_dir" >&2
    if [[ "$analysis_status" == "completed" ]]; then
        printf 'Графики: %s/analysis\n' "$output_dir" >&2
    elif [[ "$analysis_status" == "failed" ]]; then
        printf 'Анализ завершился с ошибкой: %s\n' "$analysis_log" >&2
    fi
}

trap finish_experiment EXIT
trap 'experiment_status="interrupted"; exit 130' INT TERM

temp_dir="$(mktemp -d)"
jobs_file="${temp_dir}/jobs.tsv"

add_jobs() {
    local name="$1"
    local input="$2"
    local size="$3"
    local rows="$4"
    local columns="$5"

    for ((run = 1; run <= runs; ++run)); do
        printf '%s\t%s\t%s\t%s\t%s\tbaseline\t-\t-\t%d\n' \
            "$name" "$input" "$size" "$rows" "$columns" "$run" \
            >> "$jobs_file"
    done

    for period in "${periods[@]}"; do
        for buffer in "${buffers[@]}"; do
            for ((run = 1; run <= runs; ++run)); do
                printf '%s\t%s\t%s\t%s\t%s\tprofiled\t%d\t%d\t%d\n' \
                    "$name" "$input" "$size" "$rows" "$columns" \
                    "$period" "$buffer" "$run" >> "$jobs_file"
            done
        done
    done
}

for size in "${matrix_sizes[@]}"; do
    add_jobs matrixMul "size${size}" "$size" - -
done

for rows in "${softmax_rows[@]}"; do
    add_jobs softmax "rows${rows}_cols${softmax_columns}" \
        - "$rows" "$softmax_columns"
done

for size in "${vector_sizes[@]}"; do
    add_jobs vectorAdd "size${size}" "$size" - -
done

for size in "${gelu_sizes[@]}"; do
    add_jobs gelu "size${size}" "$size" - -
done

for size in "${conv2d_sizes[@]}"; do
    add_jobs conv2d "size${size}x${size}" "$size" - -
done

shuf "$jobs_file" > "${temp_dir}/jobs_shuffled.tsv"
job_count="$(wc -l < "${temp_dir}/jobs_shuffled.tsv")"

printf '%s\n' \
    $'kernel\tinput\tsize\trows\tcolumns\tmode\tperiod_exp\tperiod_cycles\tbuffer_kb\trun\tkernel_ms\twall_seconds\tpc_records\ttotal_samples\tdropped_samples\tdropped_percent\tunmatched_records\tfolded_rows\tactivity_buffers_completed\tactivity_buffer_utilization_percent\tactivity_records_dropped' \
    > "$runs_file"

job=0
while IFS=$'\t' read -r name input size rows columns mode period buffer run; do
    job=$((job + 1))
    binary="${build_dir}/benchmarks/kernelOverhead/${name}Overhead"
    stderr_file="${temp_dir}/run.stderr"
    stdout_file="${temp_dir}/run.stdout"
    folded_file="${temp_dir}/${job}.folded"
    time_file="${temp_dir}/run.time"
    benchmark_args=(--mode "$kernel_mode")

    case "$name" in
        matrixMul|vectorAdd|gelu)
            benchmark_args+=(--size "$size")
            ;;
        softmax)
            benchmark_args+=(--rows "$rows" --columns "$columns")
            ;;
        conv2d)
            benchmark_args+=(--width "$size" --height "$size")
            ;;
    esac

    printf '[%d/%d] %s %s %s' "$job" "$job_count" \
        "$name" "$input" "$mode" >&2
    if [[ "$mode" == "profiled" ]]; then
        printf ' exp%s buffer=%sKB' "$period" "$buffer" >&2
    fi
    printf ' run=%s\n' "$run" >&2

    if [[ "$mode" == "baseline" ]]; then
        python3 "$wall_timer" "$time_file" \
            "$binary" "${benchmark_args[@]}" \
            > "$stdout_file" 2> "$stderr_file" || \
            fail "$name $input baseline run $run завершился с ошибкой"
        period_cycles="-"
        pc_records="-"
        total_samples="-"
        dropped_samples="-"
        dropped_percent="-"
        unmatched_records="-"
        folded_rows="-"
        activity_buffers_completed="-"
        activity_buffer_utilization="-"
        activity_records_dropped="-"
    else
        python3 "$wall_timer" "$time_file" \
            "$cuprof" \
                --stall-mode \
                --folded-output "$folded_file" \
                --sampling-period-exp "$period" \
                --activity-buffer-kb "$buffer" \
                "$binary" "${benchmark_args[@]}" \
            > "$stdout_file" 2> "$stderr_file" || \
            fail "$name $input exp$period buffer=$buffer run $run завершился с ошибкой"

        period_cycles="$(sed -n 's/^PC Sampling period cycles: //p' "$stderr_file")"
        pc_records="$(sed -n 's/^PC Sampling records: //p' "$stderr_file")"
        total_samples="$(sed -n 's/^PC Sampling total samples: //p' "$stderr_file")"
        dropped_samples="$(sed -n 's/^PC Sampling dropped samples: \([0-9]*\).*/\1/p' "$stderr_file")"
        dropped_percent="$(sed -n 's/^PC Sampling dropped samples: .* (\([0-9.]*\)%).*/\1/p' "$stderr_file")"
        unmatched_records="$(sed -n 's/^PC Sampling unmatched records: //p' "$stderr_file")"
        [[ -s "$folded_file" ]] || fail "$name $input: отсутствует или пуст folded-профиль"
        folded_rows="$(wc -l < "$folded_file")"
        activity_buffers_completed="$(sed -n 's/^CUPTI activity buffers completed: //p' "$stderr_file")"
        activity_buffer_utilization="$(sed -n 's/^CUPTI activity buffer utilization: \([0-9.]*\)%.*/\1/p' "$stderr_file")"
        activity_records_dropped="$(sed -n 's/^CUPTI activity records dropped: //p' "$stderr_file")"

        if [[ "$run" -eq 1 ]]; then
            profile_dir="${profiles_dir}/${name}/${input}/exp${period}_buffer${buffer}"
            mkdir -p "$profile_dir"
            cp "$folded_file" "${profile_dir}/profile.folded"
            cp "$stderr_file" "${profile_dir}/profile.stderr"
        fi
    fi

    kernel_ms="$(sed -n 's/.*kernel_ms=\([^ ]*\).*/\1/p' "$stderr_file")"
    wall_seconds="$(< "$time_file")"

    [[ -n "$kernel_ms" ]] || \
        fail "не удалось прочитать время kernel для $name $input"

    if [[ "$mode" == "profiled" ]]; then
        [[ -n "$period_cycles" && -n "$pc_records" && \
           -n "$total_samples" && -n "$dropped_samples" && \
           -n "$dropped_percent" && -n "$unmatched_records" && \
           -n "$activity_buffers_completed" && \
           -n "$activity_buffer_utilization" && \
           -n "$activity_records_dropped" ]] || \
            fail "не удалось прочитать статистику profiler для $name $input"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$name" "$input" "$size" "$rows" "$columns" \
        "$mode" "$period" "$period_cycles" "$buffer" "$run" \
        "$kernel_ms" "$wall_seconds" "$pc_records" \
        "$total_samples" "$dropped_samples" "$dropped_percent" \
        "$unmatched_records" "$folded_rows" \
        "$activity_buffers_completed" "$activity_buffer_utilization" \
        "$activity_records_dropped" >> "$runs_file"
    completed_jobs=$((completed_jobs + 1))
done < "${temp_dir}/jobs_shuffled.tsv"

printf '%s\n' \
    $'kernel\tinput\tsize\trows\tcolumns\tperiod_exp\tperiod_cycles\tbuffer_kb\tbaseline_kernel_ms\tprofiled_kernel_ms\tkernel_overhead_percent\tbaseline_wall_seconds\tprofiled_wall_seconds\tapplication_overhead_percent\tpc_records\tdropped_percent\tunmatched_records' \
    > "$summary_file"

while IFS=$'\t' read -r name input size rows columns; do
    baseline_kernel="$(awk -F '\t' -v name="$name" -v input="$input" \
        '$1 == name && $2 == input && $6 == "baseline" { print $11 }' \
        "$runs_file" | median)"
    baseline_wall="$(awk -F '\t' -v name="$name" -v input="$input" \
        '$1 == name && $2 == input && $6 == "baseline" { print $12 }' \
        "$runs_file" | median)"

    for period in "${periods[@]}"; do
        for buffer in "${buffers[@]}"; do
            filter='$1 == name && $2 == input && $6 == "profiled" && $7 == period && $9 == buffer'
            profiled_kernel="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$11 }" \
                "$runs_file" | median)"
            profiled_wall="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$12 }" \
                "$runs_file" | median)"
            cycles="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$8 }" \
                "$runs_file" | median)"
            pc_records="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$13 }" \
                "$runs_file" | median)"
            dropped="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$16 }" \
                "$runs_file" | median)"
            unmatched="$(awk -F '\t' -v name="$name" -v input="$input" \
                -v period="$period" -v buffer="$buffer" "$filter { print \$17 }" \
                "$runs_file" | median)"

            kernel_overhead="$(awk -v base="$baseline_kernel" -v prof="$profiled_kernel" \
                'BEGIN { printf "%.2f", (prof / base - 1) * 100 }')"
            application_overhead="$(awk -v base="$baseline_wall" -v prof="$profiled_wall" \
                'BEGIN { printf "%.2f", (prof / base - 1) * 100 }')"

            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$name" "$input" "$size" "$rows" "$columns" \
                "$period" "$cycles" "$buffer" "$baseline_kernel" \
                "$profiled_kernel" "$kernel_overhead" "$baseline_wall" \
                "$profiled_wall" "$application_overhead" "$pc_records" \
                "$dropped" "$unmatched" >> "$summary_file"
        done
    done
done < <(
    awk -F '\t' '
        NR > 1 {
            key = $1 FS $2
            if (!seen[key]++) print $1, $2, $3, $4, $5
        }
    ' OFS='\t' "$runs_file"
)
