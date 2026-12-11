# Benchmarks

## Сборка

```bash
cmake --build build \
  --target cuprof matrixMulOverhead softmaxOverhead vectorAddOverhead \
  geluOverhead conv2dOverhead -j11
```

## Общий эксперимент

Быстрая проверка с одним внешним запуском:

```bash
./benchmarks/run_kernel_overhead.sh
```

Итоговый эксперимент:

```bash
./benchmarks/run_kernel_overhead.sh --runs 10
```

В benchmark есть два режима:

```bash
./benchmarks/run_kernel_overhead.sh --mode cold --runs 5
./benchmarks/run_kernel_overhead.sh --mode steady --runs 5
```

- `cold` — ровно один целевой kernel launch; измерение включает задержку первого
  включения PC Sampling;
- `steady` — перед единственным измеряемым целевым кернелом запускается отдельный
  пустой `ProfilerWarmupKernel`, чтобы настройка PC Sampling не попала в
  `kernel_ms`.

`cold` нужен для оценки полной цены первого профилируемого запуска, а `steady`
— для сравнения overhead уже настроенного профилировщика. Смешивать результаты
этих режимов в одном выводе нельзя.

Внутренних циклов нет. `--runs` задаёт число независимых запусков всего процесса
benchmark вместе с профилировщиком. По умолчанию общий скрипт использует
`steady`.

Периоды, размеры activity-буфера и входные данные задаются в начале
`run_kernel_overhead.sh`. Порядок запусков автоматически перемешивается.
Скрипт запускает MatrixMul, Conv2D, Softmax, VectorAdd и GELU. Для Conv2D
используются квадратные изображения, а их стороны задаются в `conv2d_sizes`.

Результат сохраняется в:

```text
benchmarks/results/kernel_overhead_YYYYMMDD_HHMMSS/
```

Основные файлы:

- `runs.tsv` — каждый отдельный запуск;
- `summary.tsv` — краткая сводка;
- `metadata.tsv` — параметры и длительность;
- `profiles/` — representative folded и stderr.

После успешного эксперимента графики и `REPORT.md` создаются автоматически в
`analysis/`. В консоль выводится только статус, общее время, количество
выполненных конфигураций и пути к результатам. Вывод анализатора сохраняется в
`analysis.log`.

## Проверка одной конфигурации

Baseline для MatrixMul размера 2048:

```bash
python3 scripts/measure_wall_time.py /tmp/baseline.time \
  ./build/benchmarks/kernelOverhead/matrixMulOverhead \
  --size 2048 --mode steady \
  >/tmp/baseline.stdout 2>/tmp/baseline.stderr
```

Та же нагрузка с профилировщиком:

```bash
python3 scripts/measure_wall_time.py /tmp/profile.time \
  ./build/cuprof \
  --stall-mode \
  --sampling-period-exp 10 \
  --activity-buffer-kb 1024 \
  ./build/benchmarks/kernelOverhead/matrixMulOverhead \
  --size 2048 --mode steady \
  >/tmp/profile.folded 2>/tmp/profile.stderr
```

Проверка результата:

```bash
cat /tmp/baseline.time /tmp/profile.time
cat /tmp/baseline.stderr
cat /tmp/profile.stderr
wc -l /tmp/profile.folded
```

Для надёжного сравнения оба запуска нужно повторить 5–10 раз.

## Анализ и повторное построение графиков

Один раз создать окружение и установить зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Обычно анализ запускается автоматически. Чтобы перестроить графики вручную:

```bash
source .venv/bin/activate
python3 scripts/analyze_kernel_overhead.py \
  --input benchmarks/results/kernel_overhead_YYYYMMDD_HHMMSS
```

Графики, `extended_summary.tsv` и `REPORT.md` создаются в поддиректории
`analysis/` выбранного эксперимента.

В `timing_distribution.svg` и `timing_distributions/` время показано
столбцами baseline/profiled для каждого размера входа. Высота — медиана, линии
ошибок при нескольких запусках — квартили Q1–Q3.

## Интерпретация результатов

- `kernel_overhead_percent` сравнивает время CUDA workload, измеренное через
  CUDA Events.
- `application_overhead_percent` сравнивает полное время процесса, измеренное
  монотонными часами.
- Один внешний запуск подходит только для проверки. Для выводов нужны 5–10
  запусков, медиана и доверительный интервал.
- Отрицательный overhead при единичных запусках следует считать шумом, а не
  ускорением.
- `PC records` показывает подробность профиля, но не время выполнения.
- На `overhead_vs_pc_records.svg` каждая точка соответствует одной комбинации
  периода и буфера; значения являются медианами по входным размерам. Цвет
  обозначает период, форма точки — размер буфера.
- `dropped samples` показывает потерянные аппаратные наблюдения.
- `unmatched records` показывает записи, для которых не найден CPU-контекст.
- Нулевое число PC records при положительном CUDA Event time означает, что
  кернел выполнился, но редкое семплирование не успело его захватить.
- Выполнение кернела подтверждается кодом возврата `0`, положительным
  `kernel_ms` и встроенной проверкой результата benchmark.
- Размер буфера или период можно считать лучше другого только при повторяемом
  результате и сопоставимом качестве профиля.
- `activity_buffer_comparison.svg` для опорного периода и крупнейшего входа
  показывает число завершённых буферов, их заполнение и максимум потерянных
  Activity records. По оси X указаны реальные размеры буферов.
