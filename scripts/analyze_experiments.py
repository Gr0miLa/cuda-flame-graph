#!/usr/bin/env python3
import argparse
import base64
import html
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_kernel_overhead import quartiles
from enrich_sass import FoldedParseError, parse_folded_line

PLAN = "id series round kernel size mode launches period buffer_kb profile".split()
GROUP = "series kernel size mode launches period buffer_kb profile".split()
TIMES = ["kernel_ms", "wall_seconds"]
METRICS = TIMES + """mean_ms gpu_pct process_pct gpu_delta_us process_delta_ms total_samples
dropped_samples dropped_percent pc_records unmatched_records activity_buffers_completed
activity_buffer_utilization_percent capacity_bytes valid_bytes activity_records_dropped query_errors
folded_bytes folded_rows latency_samples empty_pct period_cycles grayscale_ms gaussian_ms sobel_ms threshold_ms""".split()
BLUE, TEAL, ORANGE = "#22559c", "#068476", "#c65f1a"


def read_series(root):
    plan = pd.read_csv(root/"metadata/jobs.tsv", sep="\t", header=None, names=PLAN, dtype=str)
    if plan.id.duplicated().any() or plan.isna().any().any():
        raise ValueError("Invalid planned jobs")
    tables = [pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
              for p in sorted(root.glob("0[1-57]_*/runs.tsv"))]
    if not tables:
        raise ValueError("No runs.tsv files")
    runs = pd.concat(tables, ignore_index=True)
    if runs.id.duplicated().any() or not runs.id.isin(plan.id).all():
        raise ValueError("Duplicate or unknown job ID")
    data = plan.merge(runs, on=PLAN, how="left", validate="one_to_one")
    if data.status.notna().sum() != len(runs):
        raise ValueError("Job parameters differ from metadata/jobs.tsv")
    data["status"] = data.status.fillna("missing")
    for col in data.columns.difference(PLAN + ["status", "directory"]):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["id"] = data.id.astype(int)
    data["launches"] = data.launches.astype(int)
    good = data.status.isin(["ok", "empty"])
    data.loc[good & (~np.isfinite(data.wall_seconds) | (data.wall_seconds <= 0) |
                    ~np.isfinite(data.kernel_ms) | (data.kernel_ms < 0)), "status"] = "invalid_time"
    return data


def inspect_profiles(root, data):
    rankings = []
    for row in data[data.status.isin(["ok", "empty"]) & data.period.ne("-")].itertuples():
        path = root/row.directory/"raw.folded"
        if not path.is_file():
            data.at[row.Index, "status"] = "missing_folded"
            continue
        if (path.stat().st_size != row.folded_bytes or (row.status == "empty") != (row.folded_bytes == 0)
                or (row.status == "empty" and (row.folded_rows != 0 or row.latency_samples != 0))):
            data.at[row.Index, "status"] = "invalid_folded"
            continue
        if row.status == "empty":
            continue
        kernels, reasons, pcs = Counter(), Counter(), Counter()
        try:
            with path.open() as stream:
                for i, line in enumerate(stream, 1):
                    item = parse_folded_line(line, i)
                    kernel, reason, pc = item.frames[-3:]
                    kernels[kernel] += item.weight
                    if kernel == "gaussianBlur":
                        reasons[reason] += item.weight
                        pcs[pc] += item.weight
            if i != row.folded_rows or sum(kernels.values()) != row.latency_samples:
                raise ValueError("Invalid folded weight")
        except (ValueError, FoldedParseError):
            data.at[row.Index, "status"] = "invalid_folded"
            continue
        if row.kernel != "imagePipeline":
            continue
        kernels.pop("ProfilerWarmupKernel", None)
        for level, counts, limit in [("kernel", kernels, 1), ("gaussian_stall", reasons, 3), ("gaussian_pc", pcs, 5)]:
            for rank, (name, weight) in enumerate(sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:limit], 1):
                rankings.append((row.id, level, rank, name, weight, 100*weight/sum(counts.values())))
    return pd.DataFrame(rankings, columns=["id", "level", "rank", "name", "weight", "share_pct"])


def compare(data):
    valid = data[data.status.isin(["ok", "empty"])].copy()
    baseline = valid.period.eq("-")
    keys = ["series", "round", "kernel", "size", "mode", "launches"]
    control = valid[baseline].groupby(keys)[TIMES].median().add_prefix("base_")
    result = valid[~baseline].join(control, on=keys)
    pairs = result.series.eq("07_validation")
    controls = valid[baseline].set_index("id")
    for idx, row in result[pairs].iterrows():
        adjacent = row.id + (1 if int(row["round"]) % 2 == 0 else -1)
        if adjacent in controls.index and (controls.loc[adjacent, keys] == row[keys]).all():
            result.loc[idx, ["base_kernel_ms", "base_wall_seconds"]] = controls.loc[adjacent, TIMES].values
        else:
            result.loc[idx, ["base_kernel_ms", "base_wall_seconds"]] = np.nan
    for target, metric in zip(["gpu", "process"], TIMES):
        base = result["base_"+metric]
        result[target+"_pct"] = 100*(result[metric]/base.where(base > 0)-1)
    result["gpu_delta_us"] = (result.kernel_ms-result.base_kernel_ms)*1000
    result["process_delta_ms"] = (result.wall_seconds-result.base_wall_seconds)*1000
    result["empty_pct"] = result.status.eq("empty").astype(float)*100
    return result


def summarize(frame, keys, metrics):
    grouped = frame.groupby(keys, sort=False, dropna=False)
    values = grouped[metrics]
    return pd.concat([grouped.size().rename("runs"), values.count().add_suffix("_n"),
                      values.median(), values.quantile(.25).add_suffix("_q1"),
                      values.quantile(.75).add_suffix("_q3")], axis=1).reset_index()


def write_table(frame, dest):
    frame.to_csv(dest, index=False, sep="\t", na_rep="-", float_format="%.15g")


def make_tables(root, folder):
    data = read_series(root)
    ranks = inspect_profiles(root, data)
    runs = compare(data)
    valid = data.status.isin(["ok", "empty"])
    base = data[valid & data.period.eq("-")]
    summary = summarize(runs, GROUP, [m for m in METRICS if m != "empty_pct"])
    summary = summary.merge(runs.groupby(GROUP)["empty_pct"].mean().reset_index(), on=GROUP)
    summary["baseline_missing"] = summary.runs - summary.gpu_pct_n
    summary.loc[summary.series == "02_presets", "baseline_missing"] = np.nan
    summary = summary.merge(data[data.period.ne("-")].groupby(GROUP).size().rename("planned").reset_index(),
                            on=GROUP, how="outer")
    summary["runs"] = summary.runs.fillna(0).astype(int)
    write_table(summary, folder/"summary.tsv")
    write_table(data.groupby(["series", "status"]).size().reset_index(name="jobs"), folder/"coverage.tsv")
    write_table(data[~valid], folder/"issues.tsv")
    write_table(runs, folder/"measurements.tsv")
    write_table(summarize(base, ["series", "round", "kernel", "size", "mode", "launches"], TIMES),
                folder/"baseline.tsv")
    write_table(ranks, folder/"image_rankings.tsv")
    if not ranks.empty:
        ranked = ranks.merge(runs[["id", *GROUP]], on="id")
        hits = ranked.groupby(GROUP+["level", "name"]).agg(hits=("id", "size"), median_share_pct=("share_pct", "median"))
        hits = hits.join(runs.groupby(GROUP).size().rename("profiles"))
        hits["presence_pct"] = 100*hits.hits/hits.profiles
        write_table(hits.reset_index(), folder/"image_stability.tsv")
    else:
        write_table(pd.DataFrame(columns=GROUP+["level","name","hits","median_share_pct","profiles","presence_pct"]),
                    folder/"image_stability.tsv")
    post = root/"06_postprocessing/runs.tsv"
    processed = pd.DataFrame()
    if post.exists():
        processed = pd.read_csv(post, sep="\t")
        for kind in ["cpu", "sass"]:
            a, b = ("cpu_resolved", "cpu_offsets") if kind == "cpu" else ("sass_resolved_weight", "sass_weight")
            processed[kind+"_pct"] = 100*processed[a]/processed[b].where(processed[b]>0)
        write_table(processed, folder/"postprocessing.tsv")
        measures = "cpu_ms sass_ms svg_ms pipeline_ms process_ms raw_bytes cpu_bytes sass_bytes svg_bytes cpu_pct sass_pct python_peak_kib child_peak_kib".split()
        write_table(summarize(processed, ["batch", "id", "kernel", "arch", "status"], measures),
                    folder/"post_summary.tsv")
    return data, runs, summary, processed, ranks


def numeric(label):
    return int(str(label).split("x")[0])


def draw_grid(grid, save):
    metrics = dict(gpu_pct="Изменение времени GPU, %", process_pct="Изменение времени процесса, %",
                   dropped_percent="Аппаратные потери, %", activity_buffers_completed="Завершённые буферы",
                   activity_buffer_utilization_percent="Заполнение буферов, %", empty_pct="Пустые профили, %",
                   folded_rows="Строки folded", total_samples="Семплы CUPTI")
    for kernel, frame in grid.groupby("kernel"):
        sizes = sorted(frame["size"].unique(), key=numeric)
        for metric, title in metrics.items():
            if not frame[metric].notna().any():
                continue
            fig, axes = plt.subplots(1, len(sizes), figsize=(max(8, 5*len(sizes)), 5.2),
                                     layout="constrained", squeeze=False)
            low, high = min(0, frame[metric].min()), max(0, frame[metric].max())
            if low == high:
                high = 1
            for ax, size in zip(axes.flat, sizes):
                mat = frame[frame["size"] == size].pivot(index="buffer_kb", columns="period", values=metric)
                mat = mat.loc[sorted(mat.index, key=int), sorted(mat.columns, key=int)]
                im = ax.imshow(mat, aspect="auto", cmap=plt.get_cmap("viridis").with_extremes(bad="#d4dae3"),
                               vmin=low, vmax=high, interpolation="nearest")
                ax.set_xticks(range(len(mat.columns)), mat.columns)
                ax.set_yticks(range(len(mat)), mat.index)
                ax.set(xlabel="N периода 2ᴺ", ylabel="Буфер, КиБ", title=str(size))
                if mat.size <= 24:
                    for (i, j), val in np.ndenumerate(mat.values):
                        if np.isfinite(val):
                            ax.text(j, i, f"{val:.3g}", ha="center", va="center",
                                    color="white" if im.norm(val)<.55 else "#152036")
            fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.82)
            save(fig, "full", kernel+"_"+metric, kernel+" · "+title, "Серый цвет обозначает отсутствие данных. Одна шкала для всех размеров задачи.")


def points(ax, frame, x, metric, title, hue=None, order=None):
    labels = order or sorted(frame[x].unique(), key=lambda s: int(s) if str(s).isdigit() else str(s))
    groups = list(frame.groupby(hue)) if hue else [("", frame)]
    for i, (name, group) in enumerate(groups):
        color = plt.get_cmap("tab10")(i % 10)
        offset = (i-(len(groups)-1)/2)*.65/len(groups)
        xs, ys = [], []
        for j, label in enumerate(labels):
            vals = group.loc[group[x] == label, metric].dropna()
            if vals.empty:
                continue
            stats = quartiles(vals)
            center = j+offset
            jitter = np.linspace(-.11, .11, len(vals))/len(groups) if len(vals)>1 else [0]
            ax.scatter(center+np.asarray(jitter), vals, color=color, alpha=.34, s=12)
            ax.vlines(center, stats["q1"], stats["q3"], lw=3, color=color)
            xs.append(center)
            ys.append(stats["median"])
        ax.plot(xs, ys, "o", label=str(name), color=color, ms=5)
    ax.set_xticks(range(len(labels)), labels, rotation=30 if len(labels)>7 else 0)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=.22)
    if hue:
        ax.legend(title={"size":"Размер", "launches":"Запусков", "kernel":"Программа",
                         "period":"Период N"}.get(hue, hue), fontsize=8, ncol=2)


def pair(save, frame, slug, title, x, left, right, hue=None, order=None, note=""):
    if frame.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for ax, (metric, label) in zip(axes, [left, right]):
        points(ax, frame, x, metric, label, hue, order)
    save(fig, "selected", slug, title, note+" Точки — измерения, крупные точки — медианы, отрезки — Q1–Q3.")


def selected(runs, save, args):
    gpu = ("gpu_pct", "Изменение времени GPU, %")
    wall = ("process_pct", "Изменение времени процесса, %")
    for kernel, frame in runs[runs.series == "01_grid"].groupby("kernel"):
        kb = args.buffer if args.buffer in frame.buffer_kb.values else min(frame.buffer_kb, key=lambda x: abs(int(x)-int(args.buffer)))
        sample = frame[frame.buffer_kb == kb]
        subset = sample[sample.period.isin(args.periods)]
        if subset.empty:
            subset = sample
        pair(save, subset, kernel+"_period", f"{kernel} · период N при {kb} КиБ", "period", gpu, wall, "size")
        pair(save, sample, kernel+"_quality", f"{kernel} · детализация при {kb} КиБ", "period",
             ("dropped_percent", "Аппаратные потери, %"), ("folded_rows", "Строки folded"), "size")
        period = "12" if "12" in frame.period.values else subset.period.iloc[0]
        pair(save, frame[frame.period == period], kernel+"_buffer", f"{kernel} · буфер в КиБ при N = {period}",
             "buffer_kb", ("activity_buffers_completed", "Завершённые буферы"), gpu, "size")
    presets = runs[runs.series == "02_presets"].copy()
    presets["exponent"] = np.log2(presets.period_cycles)
    pair(save, presets, "presets", "Пресеты CUPTI", "period", ("exponent", "Фактический N = log₂(циклы)"),
         ("dropped_percent", "Аппаратные потери, %"), "kernel", ["min", "low", "mid", "high", "max"])
    repeated = runs[runs.series == "03_repeated"]
    for period, frame in repeated.groupby("period"):
        pair(save, frame, "repeated_"+period, f"Conv2D · буфер в КиБ при N = {period}", "buffer_kb",
             ("activity_buffers_completed", "Завершённые буферы"), gpu, "launches")
    if not repeated.empty:
        kb = args.buffer if args.buffer in repeated.buffer_kb.values else repeated.buffer_kb.iloc[0]
        pair(save, repeated[repeated.buffer_kb == kb], "launches", f"Conv2D · число запусков при {kb} КиБ",
             "launches", ("kernel_ms", "Вся цепочка, мс"), ("mean_ms", "На запуск, мс"), "period")
    modes = runs[runs.series.isin(["04_empty", "05_modes"])]
    for kernel, frame in modes.groupby("kernel"):
        if kernel == "imagePipeline":
            pair(save, frame, "filters", "imagePipeline · фильтры CPU", "profile",
                 ("folded_bytes", "Размер folded, байт"), wall, order=["minimal", "standard", "full", "debug"])
        else:
            pair(save, frame, kernel+"_warm", kernel+" · влияние прогрева", "mode",
                 ("gpu_delta_us", "Разница времени GPU, мкс"), ("process_delta_ms", "Разница времени процесса, мс"))
    pair(save, runs[runs.series == "07_validation"], "validation", "Контрольные пары · период N",
         "period", gpu, wall, "kernel", note="У каждой точки свой baseline.")


def stability(runs, ranks, save, buffer):
    grid = runs[(runs.series == "01_grid") & (runs.kernel == "imagePipeline")]
    if grid.empty or ranks.empty:
        return
    kb = buffer if buffer in grid.buffer_kb.values else grid.buffer_kb.iloc[0]
    grid = grid[grid.buffer_kb == kb]
    records = []
    for (size, period), part in grid.groupby(["size", "period"]):
        if len(part) < 2:
            continue
        row = dict(size=size, period=period)
        for level in ["kernel", "gaussian_stall", "gaussian_pc"]:
            leaders = ranks[(ranks.level == level) & ranks.id.isin(part.id) & (ranks["rank"] == 1)]
            row[level+"_pct"] = 100*max(Counter(leaders.name).values(), default=0)/len(part)
        records.append(row)
    if records:
        pair(save, pd.DataFrame(records), "stability", f"GaussianBlur · повторяемость лидера при {kb} КиБ",
             "period", ("gaussian_stall_pct", "Причина задержки, %"), ("gaussian_pc_pct", "Смещение PC, %"),
             "size", note="Доля всех повторов, где лидирует наиболее частая причина или PC. Пустые профили входят в знаменатель.")


def drift(data, save):
    base = data[(data.series == "01_grid") & (data.status == "ok") & data.period.eq("-")].copy()
    if base.empty or base["round"].nunique() < 2:
        return
    for name, part in base.groupby("kernel"):
        frame = part.copy()
        for metric in TIMES:
            med = frame.groupby("size")[metric].transform("median")
            frame[metric] = 100*(frame[metric]/med.where(med>0)-1)
        pair(save, frame, name+"_baseline", name+" · стабильность baseline по раундам",
             "round", ("kernel_ms", "GPU, %"), ("wall_seconds", "Процесс, %"), "size",
             note="Отклонение от общей медианы для того же размера.")


def post_plots(post, save):
    if post.empty:
        return
    for batch, frame in post[post.status == "ok"].groupby("batch"):
        frame = frame.sort_values("raw_bytes")
        fig, axes = plt.subplots(1, 2, figsize=(12, max(4.8, 1.05 * frame.id.nunique() + 1.5)), layout="constrained")
        labels = []
        for i, (job, part) in enumerate(frame.groupby("id", sort=False)):
            labels.append(f"#{job}   {part.kernel.iloc[0]}\n{part.raw_bytes.iloc[0]} байт")
            axes[0].text(.02, i+.29, "  /  ".join(f"{part[key].median():.2f}" for key in
                         ["cpu_ms", "sass_ms", "svg_ms"]), transform=axes[0].get_yaxis_transform(),
                         color="#19304e", fontsize=9, va="center",
                         bbox=dict(boxstyle="round", facecolor="white", alpha=.92, edgecolor="none"))
            offset = 0
            for key, label, color in zip(["cpu_ms", "sass_ms", "svg_ms"], ["CPU", "SASS", "SVG"], [BLUE, TEAL, ORANGE]):
                value = part[key].median()
                axes[0].barh(i, value, left=offset, color=color, label=label if not i else None)
                offset += value
            for key, label, color in [("pipeline_ms", "Обработка", TEAL), ("process_ms", "Весь процесс", BLUE)]:
                axes[1].scatter(part[key], [i]*len(part), label=label if not i else None, color=color)
        for ax, title in zip(axes, ["Медианы этапов, мс", "Отдельные повторы, мс"]):
            ax.set_yticks(range(len(labels)), labels)
            ax.set_title(title, loc="left")
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
        save(fig, "selected", batch, "Постобработка · CPU / SASS / SVG", "Весь процесс включает запуск Python и проверку SVG. Серия "+batch+".")


def gallery(root, data, runs, summary, post, ranks, args):
    folder = root/"analysis"
    charts = []

    def save(fig, section, filename, title, note):
        path = folder/"plots"/section/filename
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.suptitle(title, fontsize=15, fontweight="bold", color="#163052")
        for fmt in ["png", "pdf"]:
            fig.savefig(path.with_suffix("."+fmt), dpi=145, bbox_inches="tight")
        plt.close(fig)
        charts.append((section, path, title, note.strip()))

    selected(runs, save, args)
    stability(runs, ranks, save, args.buffer)
    drift(data, save)
    post_plots(post, save)
    grid = runs[runs.series == "01_grid"]
    if not grid.empty:
        draw_grid(summary[summary.series == "01_grid"], save)
    if not charts:
        fig, ax = plt.subplots(figsize=(8, 4))
        data.status.value_counts().plot.barh(ax=ax, color=BLUE)
        save(fig, "selected", "coverage", "Статус заданий", "Нет пригодных профилей для сравнения.")
    good = data.status.isin(["ok", "empty"]).sum()
    options = []
    for section, path, title, note in charts:
        image = base64.b64encode(path.with_suffix(".png").read_bytes()).decode()
        group = "Сетка" if section == "full" else "Срез"
        options.append(f'<option data-image="{image}" data-note="{html.escape(note)}" '
                       f'data-path="{path.relative_to(root)}">{group} · {html.escape(title)}</option>')
    notice = f"Пригодны {good} из {len(data)} заданий · пустых профилей {sum(data.status=='empty')} · пропущено {sum(data.status=='missing')}"
    missing = int(summary.baseline_missing.sum())
    if missing:
        notice += f" · без подходящего baseline {missing}"
    if not post.empty:
        notice += f" · постобработка {sum(post.status=='ok')} из {len(post)}"
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CUDA · результаты</title>
<style>
body{{margin:0;background:#f1f5f9;color:#162f50;font:16px/1.5 system-ui}}
main{{max-width:1220px;margin:auto;padding:3vw}}small{{color:#046959;font-weight:650;overflow-wrap:anywhere}}
h1{{font-size:clamp(23px,3vw,34px);margin:.3em 0}}select{{width:100%;padding:14px;border:1px solid #90abbe;
border-radius:8px;font:inherit;color:inherit;background:white}}img{{display:block;width:100%;margin-top:1em;border-radius:8px}}
a{{color:#145589;margin-right:1em}}footer{{color:#53677c;font-size:14px}}p{{margin:.75em 0}}
</style><main><small>CUDA PROFILER · {html.escape(root.name)}</small><h1>Результаты измерений</h1>
<p>{notice}</p><select aria-label="График" id="chart">{''.join(options)}</select>
<img id="plot" alt=""><p id="note"></p>
<a id="png" download>Скачать PNG</a><a id="pdf">PDF</a><a href="analysis/tables/summary.tsv">Сводка TSV</a>
<a href="analysis/tables/issues.tsv">Проблемы TSV</a>
<footer><p>Графики встроены в HTML. Для PDF и таблиц нужна соседняя папка analysis.</p>
<p>Изменения времени рассчитаны относительно запуска без профилировщика. N задаёт период 2<sup>N</sup> циклов.
Отсутствующее измерение не учитывается как ноль. Одиночные замеры требуют повторной проверки.</p></footer></main>
<script>
const choice=document.getElementById('chart');
function show(){{
 const opt=choice.selectedOptions[0], d=opt.dataset, plot=document.getElementById('plot');
 plot.src='data:image/png;base64,'+d.image;
 plot.alt=opt.textContent;
 document.getElementById('note').textContent=d.note;
 document.getElementById('pdf').href=d.path+'.pdf';
 const link=document.getElementById('png');link.href=plot.src;link.download=d.path.split('/').pop()+'.png';
}}
choice.onchange=show;show();
</script></html>"""
    (root/"index.html").write_text(page, encoding="utf-8")
    print(notice, f"· графиков {len(charts)}")
    print(root/"index.html")


def main():
    parser = argparse.ArgumentParser(description="Analyze saved run_kernel_overhead.sh series.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--periods", nargs="+", default=["10", "12", "16"])
    parser.add_argument("--buffer", default="1024")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    root = args.input.resolve()
    if not (root/"metadata/jobs.tsv").is_file() or not args.buffer.isdecimal():
        parser.error("Expected an experiment directory and numeric buffer size")
    folder = root/"analysis/tables"
    folder.mkdir(parents=True, exist_ok=True)
    data, runs, summary, post, ranks = make_tables(root, folder)
    if not args.tables_only:
        gallery(root, data, runs, summary, post, ranks, args)
    errors = (~data.status.isin(["ok", "empty"])).sum()
    if errors:
        print(f"Check {errors} jobs in {folder/'issues.tsv'}", file=sys.stderr)
    return int(bool(errors or summary.baseline_missing.sum() or (not post.empty and post.status.ne("ok").any())))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Analysis failed: {error}")
