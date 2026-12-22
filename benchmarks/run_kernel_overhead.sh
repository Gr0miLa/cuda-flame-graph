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
        "Новые серии (без --run только расчёт):" \
        "  --series night|grid,presets,repeated,empty,modes,validation [--run]" \
        "  --resume ПАПКА       Продолжить сохранённую серию" \
        "  --quick              Сокращённый раунд для проверки" \
        "  --kernels СПИСОК     Нагрузки grid, presets, validation через запятую" \
        "  --launches СПИСОК    Число запусков Conv2D для repeated" \
        "  --runs N --seed N --seconds N --timeout N --min-mib N" \
        "  --build ПАПКА --inputs ПАПКА --output НОВАЯ_ПАПКА" \
        "" \
        "Прежний режим:" \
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

emit_job() {
    local period=${3:--} buffer=${4:-1024} profile=${7:-standard}
    if [[ $period == - ]]; then buffer=-; profile=-; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$series" "$round" "$1" "$2" "${5:-steady}" "${6:-1}" "$period" "$buffer" "$profile"
}

round_jobs() {
    local name size period kb count mode profile i sizes
    case "$series" in
        01_grid)
            for name in "${kernels[@]}"; do
                read -ra sizes <<< "${dimensions[$name]}"
                for size in "${sizes[@]}"; do
                    for ((i=0; i<controls; i++)); do emit_job "$name" "$size"; done
                    for period in "${periods[@]}"; do
                        for kb in "${buffers[@]}"; do emit_job "$name" "$size" "$period" "$kb"; done
                    done
                    if ((quick)); then break; fi
                done
            done ;;
        02_presets)
            for name in "${kernels[@]}"; do
                read -ra sizes <<< "${dimensions[$name]}"
                for period in min low mid high max; do emit_job "$name" "${sizes[1]}" "$period"; done
            done ;;
        03_repeated)
            for count in "${launches[@]}"; do
                emit_job conv2d 1024 - - steady "$count"
                for period in 8 12 16; do
                    for kb in 4 16 64 256 1024 4096; do
                        emit_job conv2d 1024 "$period" "$kb" steady "$count"
                    done
                done
            done ;;
        04_empty|05_modes)
            name=emptyKernel size=1
            if [[ $series == 05_modes ]]; then name=conv2d size=2048; fi
            for mode in cold steady; do
                emit_job "$name" "$size" - - "$mode"
                emit_job "$name" "$size" 12 1024 "$mode"
            done
            if [[ $series == 05_modes ]]; then
                emit_job imagePipeline 1920x1080
                for profile in minimal standard full debug; do
                    emit_job imagePipeline 1920x1080 12 1024 steady 1 "$profile"
                done
            fi ;;
        07_validation)
            for name in "${kernels[@]}"; do
                read -ra sizes <<< "${dimensions[$name]}"
                for period in "${validation_periods[@]}"; do
                    if ((round % 2)); then emit_job "$name" "${sizes[1]}"; fi
                    emit_job "$name" "${sizes[1]}" "$period"
                    if ((round % 2 == 0)); then emit_job "$name" "${sizes[1]}"; fi
                done
            done ;;
    esac
}

make_plan() {
    local key series round repeats
    for key in "${selected[@]}"; do
        series=${series_names[$key]}
        repeats=${rounds:-${defaults[$key]}}
        for ((round=1; round<=repeats; round++)); do
            round_jobs | awk -F '\t' -v seed="$((seed + round + 1000 * 10#${series:0:2}))" '
                BEGIN { srand(seed) }
                $1=="07_validation" { print; next }
                $1=="01_grid" && $7=="-" { base[++b]=$0; next }
                { jobs[++n]=$0 }
                function shuffle(a,len, i,j,x) {
                    for(i=len;i>1;i--){j=1+int(rand()*i);x=a[j];a[j]=a[i];a[i]=x}
                }
                END {
                    shuffle(jobs,n); shuffle(base,b)
                    for(i=1;i<=n+b;i++) {
                        if(int(i*b/(n+b))>k) print base[++k]
                        else print jobs[++m]
                    }
                }'
        done
    done | awk '{print NR "\t" $0}'
}

read_metrics() {
    awk -v prof="$period" -v kb="$kb" -v expected="$expected" -v count="$count" \
        -v image="$is_image" -v profile="$profile" -v path="$attempt" -v rc="$rc" '
        BEGIN { OFS="\t"; status="ok" }
        FILENAME==ARGV[1] {
            if(match($0,/kernel_ms=[^ ]+/)) ms=substr($0,RSTART+10,RLENGTH-10)
            split($0,a,": "); v[a[1]]=a[2]
            next
        }
        $1=="1" && $2=="baseline" {stage[$3]=$4; sum+=$4}
        function num(key, x) {
            x=v[key]
            if (x !~ /^[0-9]+$/) { invalid=1; return "-" }
            return x
        }
        function value(x) {return length(x) ? x : "-"}
        END {
            if(rc==124 || rc==137) status="timeout"
            else if(rc!=0) status="failed"
            else if(ms !~ /^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/) status="missing_time"
            else if(image && (length(stage)!=4 || (ms-sum)^2>0.000001)) status="invalid_stages"
            if(prof!="-" && status=="ok") {
                pc="PC Sampling "; act="CUPTI activity "
                activities=num("GPU activities recorded"); info=num(pc "record-info entries")
                cycles=num(pc "period cycles"); records=num(pc "records")
                total=num(pc "total samples"); split(v[pc "dropped samples"],parts," ")
                v["drops"]=parts[1]; drops=num("drops")
                if(total>0) pct=sprintf("%.8f",100*drops/total)
                unmatched=num(pc "unmatched records")
                completed=num(act "buffers completed"); cap=num(act "buffer capacity bytes")
                valid=num(act "buffer valid bytes"); errors=num(act "drop query errors")
                lost=v[act "records dropped"]=="unavailable" ? "-" : num(act "records dropped")
                if(cap>0) util=sprintf("%.8f",100*valid/cap)
                file=path "/raw.folded"; rows=bytes=latency=0
                while((ret=getline line < file)>0) {
                    rows++; bytes+=length(line)+1
                    if(!match(line,/ [0-9]+$/)) invalid=1
                    else latency+=substr(line,RSTART+1)
                }
                close(file)
                stacks=num("Unique stacks aggregated")
                if(ret<0) {status="missing_folded"; rows=bytes=latency="-"}
                else if(invalid || activities!=expected || info!=expected || stacks!=rows ||
                        v["Filter profile"]!=profile || cycles<=0 || (prof~/^[0-9]+$/ && cycles!=2^prof) ||
                        drops+0>total+0 || valid<=0 || valid+0>cap+0 || cap!=completed*kb*1024) status="invalid_metrics"
                else if(errors+0 || lost=="-" || lost+0 || unmatched+0) status="incomplete"
                else if(!rows) status="empty"
            }
            print status,value(ms),length(ms)?sprintf("%.9g",ms/count):"-",value(stage["grayscale"]),value(stage["gaussian"]),
                value(stage["sobel"]),value(stage["threshold"]),value(activities),value(info),value(cycles),
                value(records),value(total),value(drops),value(pct),value(unmatched),value(completed),
                value(cap),value(valid),value(util),value(errors),value(lost),value(bytes),value(rows),value(latency)
        }' "$attempt/stderr.log" "$attempt/stdout.log"
}

run_job() {
    local id series round name size mode count period kb profile
    IFS=$'\t' read -r id series round name size mode count period kb profile <<< "$1"
    local folder="$output_dir/$series/$name/$size/$id" expected=$count is_image=0
    mkdir -p "$folder"
    attempt=$(mktemp -d "$folder/attempt_XXXXXX")
    local -a cmd=() params=(--mode "$mode")
    case "$name" in
        imagePipeline) params=("$meta/inputs/$size.ppm" baseline "$mode"); expected=4; is_image=1 ;;
        conv2d) params+=(--width "$size" --height "$size" --launches "$count") ;;
        softmax) params+=(--rows "$size" --columns 4096) ;;
        emptyKernel) ;;
        *) params+=(--size "$size") ;;
    esac
    if [[ $mode == steady ]]; then expected=$((expected+1)); fi
    if [[ $period != - ]]; then
        cmd=("$build_dir/cuprof" --stall-mode -s "$period" --activity-buffer-kb "$kb"
             --profile "$profile" -o "$attempt/raw.folded" --)
    fi
    cmd+=("$build_dir/benchmarks/kernelOverhead/${name}Overhead" "${params[@]}")
    printf '%q ' "${cmd[@]}" > "$attempt/command.sh"
    printf 'running\n' > "$attempt/status"
    local rc=0 wall=- start=$EPOCHSECONDS limit=$job_timeout
    if ((deadline-start < limit)); then limit=$((deadline-start)); fi
    if ((limit<=0)); then printf "interrupted\n" > "$attempt/status"; stopped=1; return; fi
    timeout -k 3 "$limit" python3 "$wall_timer" "$attempt/time" "${cmd[@]}" \
        > "$attempt/stdout.log" 2> "$attempt/stderr.log" || rc=$?
    if [[ -s $attempt/time ]]; then wall=$(<"$attempt/time"); fi
    if ((rc==130 || rc==143 || (rc==124 && limit<job_timeout))); then
        printf 'interrupted\n' > "$attempt/status"
        stopped=1; return
    fi
    local metrics status
    metrics=$(read_metrics)
    status=${metrics%%$'\t'*}
    printf '%s\n' "$status" > "$attempt/status"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$start" "$rc" "$wall" "$metrics" \
        "${attempt#"$output_dir"/}" > "$attempt/row.tsv"
    mv "$attempt/row.tsv" "$folder/result.tsv"
    cat "$folder/result.tsv" >> "$output_dir/$series/runs.tsv"
    if [[ $status != ok && $status != empty ]]; then
        printf '%s\t%s\t%s\n' "$id" "$status" "$attempt" >> "$meta/errors.tsv"
    fi
    printf '%s %s %s period=%s buffer=%s %s (%ss)\n' "$series" "$name" "$size" "$period" "$kb" "$status" "$wall"
}

prepare_series() {
    local name size file
    mkdir -p "$meta/inputs"
    cp "$plan" "$meta/jobs.tsv"
    printf '%s\n' "$build_dir" > "$meta/build_dir"
    printf 'seed\t%s\ncommand\t%s\n' "$seed" "$invocation" > "$meta/settings.tsv"
    uname -a > "$meta/system.txt"
    nvidia-smi > "$meta/gpu.txt" 2>&1 || true
    if [[ -f $build_dir/CMakeCache.txt ]]; then
        grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|PROFILER_SAMPLE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER):' \
            "$build_dir/CMakeCache.txt" >> "$meta/system.txt" || true
    fi
    local -a files=("$build_dir/cuprof" "$build_dir/libcupti_prof.so" "$meta/jobs.tsv" "$wall_timer")
    while read -r name; do
        files+=("$build_dir/benchmarks/kernelOverhead/${name}Overhead")
    done < <(cut -f4 "$plan" | sort -u)
    while read -r size; do
        [[ $(head -n 2 "$inputs/$size.ppm" | tail -1) == "${size/x/ }" ]] || fail "неверный размер $size.ppm"
        cp "$inputs/$size.ppm" "$meta/inputs/"
        files+=("$meta/inputs/$size.ppm")
    done < <(awk '$4=="imagePipeline"{print $5}' "$plan" | sort -u)
    for file in "${files[@]}"; do
        [[ $file != *Overhead && $file != */cuprof || -x $file ]] || fail "не найден исполняемый файл $file"
    done
    sha256sum "${files[@]}" > "$meta/sha256.txt"
}

refresh_tables() {
    local line id series round name size rest file
    declare -A seen=()
    : > "$meta/pending.tmp"
    while IFS= read -r line; do
        read -r id series round name size rest <<< "$line"
        if [[ ! ${seen[$series]+yes} ]]; then
            mkdir -p "$output_dir/$series"
            printf '%s\n' "$header" > "$output_dir/$series/runs.tmp"
            seen[$series]=1
        fi
        file="$output_dir/$series/$name/$size/$id/result.tsv"
        if [[ -s $file ]]; then
            printf '%s\n' "$(<"$file")" >> "$output_dir/$series/runs.tmp"
        else
            printf '%s\n' "$line" >> "$meta/pending.tmp"
        fi
    done < "$meta/jobs.tsv"
    for series in "${!seen[@]}"; do
        mv "$output_dir/$series/runs.tmp" "$output_dir/$series/runs.tsv"
    done
    mv "$meta/pending.tmp" "$meta/pending.tsv"
}

run_series() {
    local seed=42 rounds="" quick=0 controls=10 execute=0 resume="" max_seconds=21600 job_timeout=120 min_mib=1024
    local inputs="$project_dir/results/experiments/20261221_validation_E1/inputs"
    local -A series_names=([grid]=01_grid [presets]=02_presets [repeated]=03_repeated
        [empty]=04_empty [modes]=05_modes [validation]=07_validation)
    local -A defaults=([grid]=3 [presets]=3 [repeated]=5 [empty]=5 [modes]=5 [validation]=30)
    local -A dimensions=([vectorAdd]="1048576 16777216 134217728" [gelu]="1048576 16777216 134217728"
        [matrixMul]="512 2048 4096" [softmax]="1024 16384 65536" [conv2d]="1024 2048 4096"
        [imagePipeline]="640x360 1920x1080 3840x2160")
    local -a selected=() kernels=(vectorAdd gelu matrixMul softmax conv2d imagePipeline)
    local -a periods=(5 6 8 10 12 14 16 18 20 24 31) buffers=(4 8 16 32 64 128 256 512 1024 2048 4096 8192 16384)
    local -a launches=(1 10 50 100) validation_periods=(10 12 16)
    local invocation value key kind=night
    local resume_mode=$1
    printf -v invocation '%q ' "$0" "$@"
    build_dir="$project_dir/build/experiments-release"
    output_dir=""
    while (($#)); do
        if [[ $resume_mode == --resume ]]; then
            case "$1" in
                --resume|--seconds|--timeout|--min-mib) ;;
                *) fail "при продолжении параметры плана менять нельзя" ;;
            esac
        fi
        case "$1" in
            --run) execute=1; shift; continue ;;
            --quick) quick=1; shift; continue ;;
        esac
        (($#>=2)) || fail "нужно значение для $1"
        value=$2
        case "$1" in
            --series) IFS=, read -ra selected <<< "$value" ;;
            --resume)
                [[ $resume_mode == --resume && -z $resume ]] || fail "нельзя совмещать --resume и --series"
                resume=$(realpath "$value"); execute=1 ;;
            --inputs) inputs=$(realpath "$value") ;;
            --build) build_dir=$(realpath "$value") ;;
            --output) output_dir=$(realpath -m "$value") ;;
            --kernels) IFS=, read -ra kernels <<< "$value" ;;
            --runs|--seed|--seconds|--timeout|--min-mib)
                [[ $value =~ ^[1-9][0-9]{0,8}$ ]] || fail "неверное значение $1"
                case "$1" in
                    --runs) rounds=$value ;;
                    --seed) seed=$value ;;
                    --seconds) max_seconds=$value ;;
                    --timeout) job_timeout=$value ;;
                    --min-mib) min_mib=$value ;;
                esac ;;
            --launches)
                [[ $value =~ ^[1-9][0-9]{0,5}(,[1-9][0-9]{0,5})*$ ]] || fail "неверное число запусков"
                IFS=, read -ra launches <<< "$value" ;;
            *) fail "неизвестная опция $1" ;;
        esac
        shift 2
    done
    local base="$project_dir/results/experiments"
    if [[ -n $resume ]]; then
        output_dir=$resume
        [[ -s $resume/metadata/jobs.tsv ]] || fail "нет сохранённого плана"
        build_dir=$(<"$resume/metadata/build_dir")
    else
        if [[ ${selected[*]} == night ]]; then selected=(grid presets repeated empty modes); fi
        ((${#selected[@]} && ${#kernels[@]})) || fail "пустой список серий или нагрузок"
        local -A used=()
        for key in "${selected[@]}"; do
            [[ -n $key && ${series_names[$key]+yes} ]] || fail "неизвестная серия $key"
            [[ ! ${used[$key]+yes} ]] || fail "повтор серии $key"
            used[$key]=1
        done
        for key in "${kernels[@]}"; do
            [[ -n $key && ${dimensions[$key]+yes} ]] || fail "неизвестная нагрузка $key"
            [[ ! ${used[$key]+yes} ]] || fail "повтор нагрузки $key"
            used[$key]=1
        done
        if [[ ${selected[*]} == validation ]]; then kind=validation; fi
        if [[ -n $rounds && $quick == 1 ]]; then fail "--quick уже задаёт один раунд"; fi
        if ((quick)); then
            periods=(12 31); buffers=(4); controls=1; launches=(10); rounds=1; kind=pilot
        fi
        plan=$(mktemp)
        trap 'rm -f -- "$plan"' EXIT
        make_plan > "$plan"
        awk '{n[$2]++} END{for(k in n) print k,n[k]; printf "Total %d, estimate %.1f min at 2 s/job\n",NR,NR/30}' "$plan"
        ((execute)) || return 0
        if [[ -z $output_dir ]]; then
            mkdir -p "$base"
            output_dir=$(mktemp -d "$base/$(date +%Y%m%d)_${kind}_XXXXXX")
        else
            mkdir "$output_dir" || fail "нужна новая папка"
        fi
    fi
    printf 'Results: %s\n' "$output_dir"
    exec 9>"$output_dir/.lock"
    flock -n 9 || fail "серия уже запущена"
    meta="$output_dir/metadata"
    header=$'id\tseries\tround\tkernel\tsize\tmode\tlaunches\tperiod\tbuffer_kb\tprofile\tstarted_epoch\texit_code\twall_seconds\tstatus\tkernel_ms\tmean_ms\tgrayscale_ms\tgaussian_ms\tsobel_ms\tthreshold_ms\tactivities\tinfo_entries\tperiod_cycles\tpc_records\ttotal_samples\tdropped_samples\tdropped_percent\tunmatched_records\tactivity_buffers_completed\tcapacity_bytes\tvalid_bytes\tactivity_buffer_utilization_percent\tquery_errors\tactivity_records_dropped\tfolded_bytes\tfolded_rows\tlatency_samples\tdirectory'
    if [[ -z $resume ]]; then
        prepare_series
        printf '%s\n' "${header%%$'\t'started_epoch*}" > "$meta/columns.tsv"
        cp "${BASH_SOURCE[0]}" "$meta/runner.sh"
    fi
    for utility in timeout python3; do
        command -v "$utility" >/dev/null || fail "не найден $utility"
    done
    sha256sum --check --quiet "$meta/sha256.txt" || fail "изменился план, сборка или входы"
    printf '%s\t%s\n' "$EPOCHSECONDS" "$invocation" >> "$meta/sessions.tsv"
    refresh_tables
    local total pending done_count=0 elapsed eta line last_gpu=0 start_time=$SECONDS
    total=$(wc -l < "$meta/jobs.tsv")
    pending=$(wc -l < "$meta/pending.tsv")
    local attempt="" stopped=0 deadline=$((EPOCHSECONDS+max_seconds))
    trap 'if [[ -f $attempt/status && $(<"$attempt/status") == running ]]; then echo interrupted > "$attempt/status"; fi; refresh_tables; exit 130' INT TERM
    while IFS= read -r line; do
        if ((EPOCHSECONDS>=deadline)); then break; fi
        if (($(df -Pm "$output_dir" | awk 'END{print $4}') < min_mib)); then
            printf 'Disk reserve reached\n' >&2
            break
        fi
        if ((EPOCHSECONDS-last_gpu>=60)); then
            last_gpu=$EPOCHSECONDS
            nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits \
                >> "$meta/gpu.csv" 2>/dev/null || true
        fi
        elapsed=$((SECONDS-start_time))
        eta=$((done_count ? elapsed*(pending-done_count)/done_count : pending*2))
        printf '[%d/%d ETA %ds] ' "$((total-pending+done_count+1))" "$total" "$eta"
        run_job "$line"
        if ((stopped)); then break; fi
        done_count=$((done_count+1))
    done < "$meta/pending.tsv"
    refresh_tables
    printf 'Pending: %s\n' "$(wc -l < "$meta/pending.tsv")"
    if [[ -s $meta/errors.tsv ]]; then
        printf 'Errors: %s\n' "$meta/errors.tsv" >&2
        return 1
    fi
}

if [[ ${1:-} == --series || ${1:-} == --resume ]]; then
    run_series "$@"
    exit 0
fi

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
                --output "$folded_file" \
                --sampling-period "$period" \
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
