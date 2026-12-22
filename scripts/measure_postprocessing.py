#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr
from pathlib import Path

from enrich_cpu import enrich_cpu
from enrich_sass import enrich_folded_file, print_enrichment_stats
from flamegraph import generate_svg

FIELDS = """batch id kernel size period buffer_kb profile repeat arch status raw_bytes cpu_bytes
sass_bytes svg_bytes cpu_ms sass_ms svg_ms pipeline_ms process_ms cpu_resolved cpu_offsets
sass_resolved_rows sass_rows sass_resolved_weight sass_weight python_peak_kib child_peak_kib directory""".split()


def worker(raw, binary, arch, flamegraph):
    cpu, sass, svg = map(Path, ["cpu.folded", "sass.folded", "graph.svg"])
    start = time.perf_counter_ns()
    with Path("cpu.log").open("w") as log, redirect_stderr(log):
        enrich_cpu(raw, binary, cpu)
    t1 = time.perf_counter_ns()
    with Path("sass.log").open("w") as log, redirect_stderr(log):
        stats = enrich_folded_file(cpu, sass, binary, arch)
        print_enrichment_stats(stats)
        if stats.skip_warning:
            print(stats.skip_warning, file=log)
            sass.unlink()
    t2 = time.perf_counter_ns()
    generate_svg(flamegraph, cpu, svg, None if stats.skip_warning else sass)
    end = time.perf_counter_ns()
    ET.parse(svg)
    resolved, offsets = re.search(r"CPU offsets resolved: (\d+)/(\d+)", Path("cpu.log").read_text()).groups()
    return dict(status="skipped_sass" if stats.skip_warning else "ok",
                cpu_ms=(t1-start)/1e6, sass_ms=(t2-t1)/1e6, svg_ms=(end-t2)/1e6,
                pipeline_ms=(end-start)/1e6, cpu_resolved=resolved, cpu_offsets=offsets,
                sass_resolved_rows=stats.resolved_rows, sass_rows=stats.rows_read,
                sass_resolved_weight=stats.resolved_weight, sass_weight=stats.total_weight,
                cpu_bytes=cpu.stat().st_size, sass_bytes=sass.stat().st_size if sass.exists() else None,
                svg_bytes=svg.stat().st_size, python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description="Measure postprocessing on saved non-empty stall profiles.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--arch", required=True, help="For example sm_75")
    parser.add_argument("--flamegraph", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", type=int, help="Default: smallest, median and largest by folded bytes")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    root = args.input.resolve()
    meta = root/"metadata"
    build = (args.build or Path((meta/"build_dir").read_text().strip())).resolve()
    flame = args.flamegraph.resolve()
    if args.runs < 1 or args.timeout < 1 or not flame.is_file():
        parser.error("Check runs, timeout and flamegraph path")
    profiles = {}
    for file in sorted(root.glob("0[1-57]_*/runs.tsv")):
        with file.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["status"] == "ok" and row["period"] != "-" and int(row["folded_bytes"]) > 0:
                    profiles[int(row["id"])] = row
    if not profiles:
        parser.error("No usable profiles")
    order = sorted(profiles, key=lambda i: (int(profiles[i]["folded_bytes"]), i))
    ids = list(dict.fromkeys(args.ids or [order[0], order[len(order)//2], order[-1]]))
    hashes = {}
    for line in (meta/"sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[Path(name).name] = digest
    jobs = []
    for i in ids:
        if i not in profiles:
            parser.error(f"Missing, failed or empty profile: {i}")
        row = profiles[i]
        binary = build/"benchmarks/kernelOverhead"/(row["kernel"]+"Overhead")
        raw = root/row["directory"]/"raw.folded"
        if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest() != hashes.get(binary.name):
            parser.error(f"Missing or changed binary: {binary}")
        if not raw.is_file() or raw.stat().st_size != int(row["folded_bytes"]):
            parser.error(f"Missing or changed profile: {raw}")
        jobs.append((i, raw, binary))
    folder = root/"06_postprocessing"
    folder.mkdir(exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch_", dir=folder))
    file = folder/"runs.tsv"
    rng = random.Random(42)
    failures = 0
    with file.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        if not stream.tell():
            writer.writeheader()
        for repeat in range(1, args.runs+1):
            rng.shuffle(jobs)
            for i, raw, binary in jobs:
                path = batch/str(i)/str(repeat)
                path.mkdir(parents=True)
                row = {k: profiles[i][k] for k in ("id", "kernel", "size", "period", "buffer_kb", "profile")}
                row.update(batch=batch.name, repeat=repeat, arch=args.arch, raw_bytes=raw.stat().st_size,
                           directory=str(path.relative_to(root)))
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(raw), str(binary),
                       args.arch, str(flame)]
                with (path/"stderr.log").open("w") as log:
                    start = time.monotonic_ns()
                    try:
                        result = subprocess.run(cmd, cwd=path, text=True, stdout=subprocess.PIPE,
                                                stderr=log, timeout=args.timeout, check=True)
                        row["process_ms"] = (time.monotonic_ns()-start)/1e6
                        row.update(json.loads(result.stdout))
                    except (subprocess.SubprocessError, ValueError) as error:
                        print(error, file=log)
                        row["status"] = "failed"
                writer.writerow(row)
                stream.flush()
                failures += row["status"] != "ok"
                print(i, repeat, row["status"], path, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, source, executable, architecture, tool = sys.argv
        print(json.dumps(worker(Path(source), Path(executable), architecture, Path(tool))))
    else:
        sys.exit(main())
