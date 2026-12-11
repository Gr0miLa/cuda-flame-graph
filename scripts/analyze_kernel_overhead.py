#!/usr/bin/env python3

import argparse
import json
import math
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd
except ImportError as error:
    print(
        "Missing analysis dependencies. Install them with:\n"
        "  python3 -m pip install -r requirements.txt",
        file=sys.stderr,
    )
    print(f"Import error: {error}", file=sys.stderr)
    raise SystemExit(1)


REQUIRED_COLUMNS = {
    "kernel", "input", "size", "rows", "columns",
    "mode", "period_exp", "period_cycles", "buffer_kb", "run",
    "kernel_ms", "wall_seconds", "pc_records",
    "total_samples", "dropped_samples", "dropped_percent",
    "unmatched_records", "folded_rows",
}

NUMERIC_COLUMNS = [
    "size", "rows", "columns", "period_exp",
    "period_cycles", "buffer_kb", "run", "kernel_ms",
    "wall_seconds", "pc_records", "total_samples", "dropped_samples",
    "dropped_percent", "unmatched_records", "folded_rows",
]

ACTIVITY_BUFFER_COLUMNS = [
    "activity_buffers_completed",
    "activity_buffer_utilization_percent",
    "activity_records_dropped",
]

GROUP_COLUMNS = [
    "kernel", "input", "size", "rows", "columns",
    "period_exp", "period_cycles", "buffer_kb",
]

KERNEL_ORDER = ["matrixMul", "conv2d", "softmax", "vectorAdd", "gelu"]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Analyze kernel overhead benchmark TSV files"
    )
    parser.add_argument(
        "--input", required=True, type=Path,
        help="Directory containing runs.tsv and metadata.tsv",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Output directory (default: INPUT/analysis)",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=2000,
        help="Bootstrap samples for 95%% intervals (default: 2000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for bootstrap (default: 42)",
    )
    return parser.parse_args()


def read_metadata(path):
    if not path.exists():
        return {}
    frame = pd.read_csv(path, sep="\t", dtype=str)
    if not {"key", "value"}.issubset(frame.columns):
        raise ValueError(f"invalid metadata format: {path}")
    return dict(zip(frame["key"], frame["value"]))


def read_runs(path):
    if not path.exists():
        raise FileNotFoundError(f"runs.tsv not found: {path}")
    frame = pd.read_csv(path, sep="\t", na_values=["-"])
    if "kernel_ms" not in frame.columns and "average_ms" in frame.columns:
        frame["kernel_ms"] = frame["average_ms"]
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"runs.tsv is missing columns: {', '.join(sorted(missing))}")
    for column in ACTIVITY_BUFFER_COLUMNS:
        if column not in frame.columns:
            frame[column] = math.nan
    for column in NUMERIC_COLUMNS + ACTIVITY_BUFFER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.empty:
        raise ValueError("runs.tsv contains no measurements")
    invalid_wall = frame["wall_seconds"].notna() & (frame["wall_seconds"] <= 0)
    frame.attrs["invalid_wall_times"] = int(invalid_wall.sum())
    if invalid_wall.any():
        print(
            f"Warning: {int(invalid_wall.sum())} non-positive wall-clock values "
            "were excluded from application overhead",
            file=sys.stderr,
        )
        frame.loc[invalid_wall, "wall_seconds"] = math.nan
    return frame


def quartiles(values):
    values = pd.Series(values).dropna()
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "q1": float(values.quantile(0.25)),
        "median": float(values.median()),
        "q3": float(values.quantile(0.75)),
        "max": float(values.max()),
    }


def optional_stat(values, operation):
    values = pd.Series(values).dropna()
    if values.empty:
        return math.nan
    return float(getattr(values, operation)())


def bootstrap_overhead(baseline, profiled, samples, rng):
    baseline = np.asarray(pd.Series(baseline).dropna(), dtype=float)
    profiled = np.asarray(pd.Series(profiled).dropna(), dtype=float)
    if len(baseline) < 2 or len(profiled) < 2 or samples <= 0:
        return math.nan, math.nan

    results = np.empty(samples)
    for index in range(samples):
        baseline_sample = rng.choice(baseline, len(baseline), replace=True)
        profiled_sample = rng.choice(profiled, len(profiled), replace=True)
        baseline_median = np.median(baseline_sample)
        profiled_median = np.median(profiled_sample)
        results[index] = (profiled_median / baseline_median - 1.0) * 100.0
    return tuple(np.percentile(results, [2.5, 97.5]))


def build_extended_summary(runs, bootstrap_samples, seed):
    baseline = runs[runs["mode"] == "baseline"]
    profiled = runs[runs["mode"] == "profiled"]
    rng = np.random.default_rng(seed)
    rows = []

    for keys, group in profiled.groupby(GROUP_COLUMNS, dropna=False, sort=False):
        values = dict(zip(GROUP_COLUMNS, keys))
        baseline_group = baseline[
            (baseline["kernel"] == values["kernel"])
            & (baseline["input"] == values["input"])
        ]
        if baseline_group.empty:
            raise ValueError(
                f"baseline is absent for {values['kernel']} / {values['input']}"
            )

        baseline_kernel = quartiles(baseline_group["kernel_ms"])
        profiled_kernel = quartiles(group["kernel_ms"])
        baseline_wall = quartiles(baseline_group["wall_seconds"])
        profiled_wall = quartiles(group["wall_seconds"])

        kernel_overhead = (
            profiled_kernel["median"] / baseline_kernel["median"] - 1.0
        ) * 100.0
        application_overhead = (
            profiled_wall["median"] / baseline_wall["median"] - 1.0
        ) * 100.0
        kernel_ci = bootstrap_overhead(
            baseline_group["kernel_ms"], group["kernel_ms"],
            bootstrap_samples, rng,
        )
        application_ci = bootstrap_overhead(
            baseline_group["wall_seconds"], group["wall_seconds"],
            bootstrap_samples, rng,
        )

        row = dict(values)
        row.update({
            "baseline_runs": baseline_kernel["count"],
            "profiled_runs": profiled_kernel["count"],
            "baseline_kernel_min_ms": baseline_kernel["min"],
            "baseline_kernel_q1_ms": baseline_kernel["q1"],
            "baseline_kernel_median_ms": baseline_kernel["median"],
            "baseline_kernel_q3_ms": baseline_kernel["q3"],
            "baseline_kernel_max_ms": baseline_kernel["max"],
            "profiled_kernel_min_ms": profiled_kernel["min"],
            "profiled_kernel_q1_ms": profiled_kernel["q1"],
            "profiled_kernel_median_ms": profiled_kernel["median"],
            "profiled_kernel_q3_ms": profiled_kernel["q3"],
            "profiled_kernel_max_ms": profiled_kernel["max"],
            "kernel_overhead_percent": kernel_overhead,
            "kernel_overhead_ci_low": kernel_ci[0],
            "kernel_overhead_ci_high": kernel_ci[1],
            "baseline_wall_median_seconds": baseline_wall["median"],
            "profiled_wall_median_seconds": profiled_wall["median"],
            "application_overhead_percent": application_overhead,
            "application_overhead_ci_low": application_ci[0],
            "application_overhead_ci_high": application_ci[1],
            "pc_records_median": float(group["pc_records"].median()),
            "pc_records_q1": float(group["pc_records"].quantile(0.25)),
            "pc_records_q3": float(group["pc_records"].quantile(0.75)),
            "dropped_percent_median": float(group["dropped_percent"].median()),
            "dropped_percent_max": float(group["dropped_percent"].max()),
            "unmatched_records_max": float(group["unmatched_records"].max()),
            "folded_rows_median": float(group["folded_rows"].median()),
            "activity_buffers_completed_median": optional_stat(
                group["activity_buffers_completed"], "median"
            ),
            "activity_buffer_utilization_percent_median": optional_stat(
                group["activity_buffer_utilization_percent"], "median"
            ),
            "activity_records_dropped_max": optional_stat(
                group["activity_records_dropped"], "max"
            ),
        })
        rows.append(row)

    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["kernel", "input", "period_exp", "buffer_kb"]
    ).reset_index(drop=True)


def input_axis(frame, kernel):
    sizes = frame["size"].dropna()
    if not sizes.empty:
        values = sorted(int(value) for value in sizes.unique())
        labels = [f"{value:,}" for value in values]
        return frame["size"], "Number of elements", values, labels

    rows = frame["rows"].dropna()
    if not rows.empty:
        columns = sorted(int(value) for value in frame["columns"].dropna().unique())
        suffix = f" (columns = {columns[0]})" if len(columns) == 1 else ""
        values = sorted(int(value) for value in rows.unique())
        labels = [f"{value:,}" for value in values]
        return frame["rows"], f"Rows{suffix}", values, labels

    labels = list(frame["input"])
    values = list(range(len(labels)))
    return (
        pd.Series(values, index=frame.index), "Input configuration",
        values, labels,
    )


def ordered_kernels(frame):
    existing = list(frame["kernel"].dropna().unique())
    return [name for name in KERNEL_ORDER if name in existing] + [
        name for name in existing if name not in KERNEL_ORDER
    ]


def ordered_inputs(frame, kernel):
    numeric_column = "rows" if kernel == "softmax" else "size"
    values = frame[["input", numeric_column]].drop_duplicates()
    if values[numeric_column].notna().any():
        values = values.sort_values(numeric_column, na_position="last")
    else:
        values = values.sort_values("input")
    return list(values["input"])


def visual_styles(summary):
    periods = sorted(int(value) for value in summary["period_exp"].unique())
    buffers = sorted(int(value) for value in summary["buffer_kb"].unique())
    color_map = plt.get_cmap("tab10")
    colors = {
        period: color_map(index % 10) for index, period in enumerate(periods)
    }
    marker_values = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    markers = {
        buffer: marker_values[index % len(marker_values)]
        for index, buffer in enumerate(buffers)
    }
    return colors, markers


def reference_configuration(summary, metadata):
    periods = sorted(int(value) for value in summary["period_exp"].unique())
    buffers = sorted(int(value) for value in summary["buffer_kb"].unique())

    try:
        period = int(metadata.get("reference_period_exp", ""))
    except ValueError:
        period = periods[len(periods) // 2]
    try:
        buffer_kb = int(metadata.get("reference_buffer_kb", ""))
    except ValueError:
        buffer_kb = buffers[len(buffers) // 2]

    if period not in periods:
        period = periods[len(periods) // 2]
    if buffer_kb not in buffers:
        buffer_kb = buffers[len(buffers) // 2]
    return period, buffer_kb


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_overhead_grid(summary, output, column, filename, ylabel, colors):
    kernels = ordered_kernels(summary)
    buffers = sorted(int(value) for value in summary["buffer_kb"].unique())
    fig, axes = plt.subplots(
        len(kernels), len(buffers), figsize=(5 * len(buffers), 4 * len(kernels)),
        squeeze=False,
    )
    for row, kernel in enumerate(kernels):
        for col, buffer_kb in enumerate(buffers):
            axis = axes[row][col]
            selected = summary[
                (summary["kernel"] == kernel)
                & (summary["buffer_kb"] == buffer_kb)
            ]
            tick_values = []
            tick_labels = []
            for period, group in selected.groupby("period_exp"):
                group = group.sort_values("size" if kernel != "softmax" else "rows")
                x, xlabel, tick_values, tick_labels = input_axis(group, kernel)
                axis.plot(
                    x, group[column], marker="o", linewidth=2,
                    color=colors[int(period)], label=f"exp{int(period)}",
                )
            axis.axhline(0, color="#555555", linewidth=0.8)
            axis.set_title(f"{kernel}, buffer {buffer_kb} KB")
            axis.set_xlabel(xlabel)
            axis.set_xticks(tick_values, tick_labels, rotation=15, ha="right")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
            axis.legend()
    save_figure(fig, output / filename)


def plot_timing_distribution(
    runs, output, reference_period, reference_buffer,
    filename="timing_distribution.svg",
):
    kernels = ordered_kernels(runs)
    fig, axes = plt.subplots(1, len(kernels), figsize=(6 * len(kernels), 5), squeeze=False)
    for col, kernel in enumerate(kernels):
        axis = axes[0][col]
        selected = runs[
            (runs["kernel"] == kernel)
            & (
                (runs["mode"] == "baseline")
                | (
                    (runs["period_exp"] == reference_period)
                    & (runs["buffer_kb"] == reference_buffer)
                )
            )
        ].copy()
        inputs = ordered_inputs(selected, kernel)
        positions = np.arange(len(inputs), dtype=float)
        width = 0.38

        mode_statistics = {}
        for mode in ["baseline", "profiled"]:
            medians = []
            lower_errors = []
            upper_errors = []
            for input_name in inputs:
                values = selected[
                    (selected["input"] == input_name)
                    & (selected["mode"] == mode)
                ]["kernel_ms"].dropna()
                if values.empty:
                    medians.append(math.nan)
                    lower_errors.append(0.0)
                    upper_errors.append(0.0)
                    continue

                median = float(values.median())
                q1 = float(values.quantile(0.25))
                q3 = float(values.quantile(0.75))
                medians.append(median)
                lower_errors.append(median - q1)
                upper_errors.append(q3 - median)
            mode_statistics[mode] = (
                medians, np.array([lower_errors, upper_errors])
            )

        baseline_medians, baseline_errors = mode_statistics["baseline"]
        profiled_medians, profiled_errors = mode_statistics["profiled"]
        axis.bar(
            positions - width / 2, baseline_medians, width,
            yerr=baseline_errors, capsize=3, label="baseline",
            color="#9e9e9e",
        )
        axis.bar(
            positions + width / 2, profiled_medians, width,
            yerr=profiled_errors, capsize=3, label="profiled",
            color="#3478b8",
        )
        axis.set_xticks(positions, inputs, rotation=30, ha="right")
        axis.set_title(
            f"{kernel}: baseline vs exp{reference_period} / {reference_buffer} KB"
        )
        axis.set_ylabel("Median kernel time, ms")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    save_figure(fig, output / filename)


def plot_all_timing_distributions(runs, output):
    directory = output / "timing_distributions"
    directory.mkdir(exist_ok=True)
    for old_file in directory.glob("*.svg"):
        old_file.unlink()

    configurations = (
        runs[runs["mode"] == "profiled"][["period_exp", "buffer_kb"]]
        .dropna().drop_duplicates().sort_values(["period_exp", "buffer_kb"])
    )
    for row in configurations.itertuples(index=False):
        period = int(row.period_exp)
        buffer_kb = int(row.buffer_kb)
        plot_timing_distribution(
            runs, directory, period, buffer_kb,
            f"exp{period}_buffer{buffer_kb}.svg",
        )


def plot_tradeoff(summary, output, colors, markers):
    kernels = ordered_kernels(summary)
    fig, axes = plt.subplots(1, len(kernels), figsize=(6 * len(kernels), 5), squeeze=False)
    for col, kernel in enumerate(kernels):
        axis = axes[0][col]
        selected = summary[summary["kernel"] == kernel]
        grouped = selected.groupby(
            ["period_exp", "buffer_kb"], as_index=False
        ).agg(
            kernel_overhead_percent=("kernel_overhead_percent", "median"),
            pc_records_median=("pc_records_median", "median"),
        )
        for row in grouped.itertuples(index=False):
            period = int(row.period_exp)
            buffer_kb = int(row.buffer_kb)
            axis.scatter(
                row.kernel_overhead_percent, row.pc_records_median,
                color=colors[period], marker=markers[buffer_kb], s=65,
            )
        axis.set_title(kernel)
        axis.set_xlabel("Kernel overhead, %")
        axis.set_ylabel("Median PC records")
        axis.grid(alpha=0.25)

    period_handles = [
        Line2D([0], [0], color=colors[period], linewidth=4,
               label=f"exp{period}")
        for period in sorted(colors)
    ]
    buffer_handles = [
        Line2D([0], [0], color="#555555", marker=markers[buffer_kb],
               linestyle="None", markersize=7, label=f"{buffer_kb} KB")
        for buffer_kb in sorted(markers)
    ]
    legend_axis = axes[0][-1]
    period_legend = legend_axis.legend(
        handles=period_handles, title="Period", fontsize=8,
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
    )
    legend_axis.add_artist(period_legend)
    legend_axis.legend(
        handles=buffer_handles, title="Buffer", fontsize=8,
        loc="lower left", bbox_to_anchor=(1.02, 0.0),
    )
    save_figure(fig, output / "overhead_vs_pc_records.svg")


def plot_dropped_heatmap(
    summary, output, reference_buffer, filename="dropped_heatmap.svg"
):
    kernels = ordered_kernels(summary)
    fig, axes = plt.subplots(1, len(kernels), figsize=(6 * len(kernels), 4.5), squeeze=False)
    for col, kernel in enumerate(kernels):
        axis = axes[0][col]
        selected = summary[
            (summary["kernel"] == kernel)
            & (summary["buffer_kb"] == reference_buffer)
        ]
        pivot = selected.pivot(
            index="period_exp", columns="input", values="dropped_percent_median"
        ).sort_index()
        image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0)
        axis.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
        axis.set_yticks(range(len(pivot.index)), [f"exp{int(x)}" for x in pivot.index])
        axis.set_title(f"{kernel}, buffer {reference_buffer} KB")
        axis.set_xlabel("Input")
        axis.set_ylabel("Period")
        for row in range(pivot.shape[0]):
            for column in range(pivot.shape[1]):
                axis.text(
                    column, row, f"{pivot.iloc[row, column]:.3f}%",
                    ha="center", va="center", fontsize=8,
                )
        fig.colorbar(image, ax=axis, label="Dropped samples, %")
    save_figure(fig, output / filename)


def plot_all_dropped_heatmaps(summary, output):
    directory = output / "dropped_heatmaps"
    directory.mkdir(exist_ok=True)
    for old_file in directory.glob("*.svg"):
        old_file.unlink()

    buffers = sorted(int(value) for value in summary["buffer_kb"].unique())
    for buffer_kb in buffers:
        plot_dropped_heatmap(
            summary, directory, buffer_kb, f"buffer{buffer_kb}.svg"
        )


def plot_buffer_comparison(summary, output, colors):
    kernels = ordered_kernels(summary)
    fig, axes = plt.subplots(1, len(kernels), figsize=(6 * len(kernels), 5), squeeze=False)
    for col, kernel in enumerate(kernels):
        axis = axes[0][col]
        selected = summary[summary["kernel"] == kernel]
        grouped = selected.groupby(["period_exp", "buffer_kb"])[
            "kernel_overhead_percent"
        ].median().reset_index()
        for period, group in grouped.groupby("period_exp"):
            group = group.sort_values("buffer_kb")
            axis.plot(
                group["buffer_kb"], group["kernel_overhead_percent"],
                marker="o", linewidth=2, color=colors[int(period)],
                label=f"exp{int(period)}",
            )
        axis.axhline(0, color="#555555", linewidth=0.8)
        axis.set_xscale("log", base=2)
        buffers = sorted(int(value) for value in grouped["buffer_kb"].unique())
        axis.set_xticks(buffers, [f"{value} KB" for value in buffers])
        axis.set_title(kernel)
        axis.set_xlabel("Activity buffer")
        axis.set_ylabel("Median kernel overhead across inputs, %")
        axis.grid(alpha=0.25)
        axis.legend()
    save_figure(fig, output / "buffer_comparison.svg")


def plot_activity_buffer_comparison(summary, output, period):
    if summary["activity_buffers_completed_median"].isna().all():
        return False

    kernels = ordered_kernels(summary)
    metrics = [
        ("activity_buffers_completed_median", "Завершённые буферы"),
        ("activity_buffer_utilization_percent_median", "Заполнение, %"),
        ("activity_records_dropped_max", "Потерянные Activity records"),
    ]
    fig, axes = plt.subplots(
        len(metrics), len(kernels),
        figsize=(5 * len(kernels), 4 * len(metrics)), squeeze=False,
    )

    for column, kernel in enumerate(kernels):
        kernel_rows = summary[
            (summary["kernel"] == kernel)
            & (summary["period_exp"] == period)
        ]
        size_column = "rows" if kernel == "softmax" else "size"
        largest_size = kernel_rows[size_column].max()
        selected = kernel_rows[kernel_rows[size_column] == largest_size]
        selected = selected.sort_values("buffer_kb")
        buffers = [int(value) for value in selected["buffer_kb"]]
        input_name = selected["input"].iloc[0] if not selected.empty else "нет данных"

        for row, (metric, ylabel) in enumerate(metrics):
            axis = axes[row][column]
            if not selected.empty:
                axis.plot(
                    selected["buffer_kb"], selected[metric],
                    marker="o", linewidth=2,
                )
                axis.set_xscale("log", base=2)
                axis.set_xticks(buffers, [f"{value} KB" for value in buffers])
            axis.set_title(f"{kernel}: {input_name}, exp{period}")
            axis.set_xlabel("Размер Activity-буфера")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)

    save_figure(fig, output / "activity_buffer_comparison.svg")
    return True


def build_report(
    summary, metadata, output, reference_period, reference_buffer,
    invalid_wall_times,
):
    runs = int(summary["profiled_runs"].min())
    preliminary = runs < 5
    negative_kernel = int((summary["kernel_overhead_percent"] < 0).sum())
    negative_application = int(
        (summary["application_overhead_percent"] < 0).sum()
    )
    empty_profiles = int((summary["pc_records_median"] <= 0).sum())
    has_activity_buffer_data = not summary[
        "activity_buffers_completed_median"
    ].isna().all()
    period_table = summary.groupby("period_exp").agg(
        kernel_overhead_median=("kernel_overhead_percent", "median"),
        application_overhead_median=("application_overhead_percent", "median"),
        pc_records_median=("pc_records_median", "median"),
        dropped_percent_max=("dropped_percent_max", "max"),
        unmatched_records_max=("unmatched_records_max", "max"),
    ).reset_index()
    status = {
        "completed": "завершён",
        "failed": "завершён с ошибкой",
        "interrupted": "прерван",
    }.get(metadata.get("status"), metadata.get("status", "неизвестен"))

    lines = [
        "# Анализ накладных расходов профилирования",
        "",
        "## Эксперимент",
        "",
        f"- Статус: `{status}`",
        f"- Время начала: `{metadata.get('started_at', 'неизвестно')}`",
        f"- Продолжительность: `{metadata.get('elapsed_minutes', 'неизвестно')}` мин",
        f"- Внешних запусков каждой конфигурации: `{runs}`",
        f"- Режим измерения кернела: "
        f"`{metadata.get('kernel_mode', 'не указан')}`",
        "",
    ]
    if preliminary:
        lines += [
            "> **Предварительные данные.** Выполнено менее пяти внешних запусков. "
            "Отрицательный overhead и небольшие различия между буферами следует "
            "считать шумом измерений.",
            "",
        ]
    if invalid_wall_times:
        lines += [
            f"> **Ошибка wall-clock.** Обнаружено и исключено неположительных "
            f"значений времени: `{invalid_wall_times}`. Остальные wall-clock "
            "значения этого же эксперимента также могут быть искажены скачками "
            "системных часов. Application overhead этого запуска нельзя считать "
            "надёжным.",
            "",
        ]

    lines += [
        "## Сводка по периоду семплирования",
        "",
        "| Период | Медианный overhead кернела | Медианный overhead приложения | "
        "Медиана PC records | Максимум потерь | Максимум без CPU-контекста |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in period_table.iterrows():
        lines.append(
            f"| exp{int(row.period_exp)} | {row.kernel_overhead_median:.2f}% | "
            f"{row.application_overhead_median:.2f}% | {row.pc_records_median:.0f} | "
            f"{row.dropped_percent_max:.3f}% | {row.unmatched_records_max:.0f} |"
        )


    lines += [
        "",
        "## Правила интерпретации",
        "",
        "- Время кернела и полное время приложения — разные метрики.",
        "- Нужно указывать потерянные записи и записи без CPU-контекста. "
        "Предпочтительны конфигурации, где оба значения равны нулю.",
        "- Количество PC records показывает подробность профиля, а не время выполнения.",
        "- Отрицательный измеренный overhead нельзя считать ускорением, пока серия "
        "повторных экспериментов не даст доверительный интервал целиком ниже нуля.",
        f"- Отрицательных оценок overhead кернела: `{negative_kernel}`.",
        f"- Отрицательных оценок overhead приложения: "
        f"`{negative_application}`.",
        f"- Конфигураций без единой PC Sampling записи: `{empty_profiles}`.",
        "- О различиях между размерами буфера можно говорить только тогда, когда "
        "доверительные интервалы повторных запусков не перекрываются значительно.",
        "",
        "## Созданные файлы",
        "",
        "- `extended_summary.tsv` — медианы, квартили и bootstrap-интервалы.",
        "- `kernel_overhead_vs_size.svg` — overhead кернела для разных входов.",
        "- `application_overhead_vs_size.svg` — overhead всего процесса.",
        f"- `timing_distribution.svg` — сравнение baseline и exp{reference_period}/"
        f"{reference_buffer} КБ.",
        "- `timing_distributions/` — сравнение времени для каждой измеренной "
        "пары периода и буфера.",
        "- `overhead_vs_pc_records.svg` — соотношение overhead и подробности профиля.",
        f"- `dropped_heatmap.svg` — потерянные семплы при буфере "
        f"{reference_buffer} КБ.",
        "- `dropped_heatmaps/` — карты потерь для всех измеренных буферов.",
        "- `buffer_comparison.svg` — сравнение размеров activity-буфера.",
    ]
    if has_activity_buffer_data:
        lines += [
            "- `activity_buffer_comparison.svg` — число завершённых буферов, "
            "их заполнение и потери Activity records на крупнейшем входе.",
        ]
    lines += [
        "- `ai_context.json` — структурированные данные для последующего анализа с ИИ.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return (
        period_table, preliminary, negative_kernel,
        negative_application, empty_profiles,
    )


def write_ai_context(
    summary, metadata, period_table, preliminary,
    negative_kernel, negative_application, empty_profiles,
    reference_period, reference_buffer, invalid_wall_times, output,
):
    candidates = summary[
        (summary["dropped_percent_max"] == 0)
        & (summary["unmatched_records_max"] == 0)
    ].sort_values(["kernel", "input", "kernel_overhead_percent"])
    best = candidates.groupby(["kernel", "input"], as_index=False).first()

    context = {
        "metadata": metadata,
        "reference_configuration": {
            "period_exp": reference_period,
            "buffer_kb": reference_buffer,
        },
        "preliminary": preliminary,
        "invalid_wall_times_excluded": invalid_wall_times,
        "warnings": [
            "Do not interpret negative overhead as speedup without a confidence interval.",
            "Do not interpret PC record count as execution time.",
            "Do not claim a buffer effect from a single external run.",
        ],
        "negative_point_estimates": {
            "kernel_overhead": negative_kernel,
            "application_overhead": negative_application,
        },
        "profiles_without_pc_records": empty_profiles,
        "period_aggregates": period_table.to_dict(orient="records"),
        "lowest_overhead_zero_loss_candidates": best[
            [
                "kernel", "input", "period_exp", "buffer_kb",
                "kernel_overhead_percent", "application_overhead_percent",
                "pc_records_median", "dropped_percent_max",
            ]
        ].to_dict(orient="records"),
    }
    (output / "ai_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def main():
    arguments = parse_arguments()
    input_directory = arguments.input.resolve()
    output_directory = (
        arguments.output.resolve() if arguments.output else input_directory / "analysis"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    metadata = read_metadata(input_directory / "metadata.tsv")
    runs = read_runs(input_directory / "runs.tsv")
    invalid_wall_times = runs.attrs.get("invalid_wall_times", 0)
    summary = build_extended_summary(runs, arguments.bootstrap, arguments.seed)
    summary.to_csv(
        output_directory / "extended_summary.tsv", sep="\t", index=False,
        float_format="%.6f",
    )

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "figure.titlesize": 14,
    })
    colors, markers = visual_styles(summary)
    reference_period, reference_buffer = reference_configuration(
        summary, metadata
    )
    plot_overhead_grid(
        summary, output_directory, "kernel_overhead_percent",
        "kernel_overhead_vs_size.svg", "Kernel overhead, %",
        colors,
    )
    plot_overhead_grid(
        summary, output_directory, "application_overhead_percent",
        "application_overhead_vs_size.svg", "Application overhead, %",
        colors,
    )
    plot_timing_distribution(
        runs, output_directory, reference_period, reference_buffer
    )
    plot_all_timing_distributions(runs, output_directory)
    plot_tradeoff(summary, output_directory, colors, markers)
    plot_dropped_heatmap(summary, output_directory, reference_buffer)
    plot_all_dropped_heatmaps(summary, output_directory)
    plot_buffer_comparison(summary, output_directory, colors)
    plot_activity_buffer_comparison(
        summary, output_directory, reference_period
    )
    (
        period_table, preliminary, negative_kernel,
        negative_application, empty_profiles,
    ) = build_report(
        summary, metadata, output_directory, reference_period, reference_buffer,
        invalid_wall_times,
    )
    write_ai_context(
        summary, metadata, period_table, preliminary,
        negative_kernel, negative_application, empty_profiles,
        reference_period, reference_buffer, invalid_wall_times,
        output_directory,
    )

    print(f"Analysis created: {output_directory}")
    print(f"Report: {output_directory / 'REPORT.md'}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
