import argparse
import subprocess
import sys
from contextlib import contextmanager, redirect_stderr
from pathlib import Path

from enrich_cpu import enrich_cpu
from flamegraph import generate_svg
from enrich_sass import enrich_folded_file, print_enrichment_stats


@contextmanager
def stage(name, source, output, log):
    with log.open("w", encoding="utf-8") as stream, redirect_stderr(stream):
        try:
            yield
            if not output.stat().st_size:
                raise ValueError(f"Empty profile at {output}")
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            print(f"Error: {error}", file=stream)
            output.unlink(missing_ok=True)
            raise RuntimeError(f"{name} failed. Profile saved to {source}. See {log}") from error


def postprocess(source, binary, prefix, arch=None, flamegraph=None):
    if not prefix or arch == "":
        raise ValueError("Output prefix and architecture cannot be empty")
    cpu = Path(f"{prefix}_cpu.folded")
    cpu_log = Path(f"{prefix}_cpu.stderr")
    sass = Path(f"{prefix}_sass.folded")
    sass_log = Path(f"{prefix}_sass.stderr")
    svg = Path(f"{prefix}.svg")

    inputs = [source, binary]
    if flamegraph:
        inputs.append(flamegraph)
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"File not found: {path}")
    outputs = [cpu, cpu_log, sass, sass_log, svg]
    for path in outputs:
        if path.exists() and any(path.samefile(item) for item in inputs):
            raise ValueError(f"Output would overwrite an input: {path}")
    cpu.parent.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        path.unlink(missing_ok=True)

    with stage("CPU symbol resolution", source, cpu, cpu_log):
        enrich_cpu(source, binary.absolute(), cpu)
    print(f"  CPU:    {cpu}")

    graph_sass = None
    if arch:
        with stage("SASS enrichment", cpu, sass, sass_log):
            stats = enrich_folded_file(cpu, sass, binary, arch)
            print_enrichment_stats(stats)
        if stats.skip_warning:
            print(stats.skip_warning, file=sys.stderr)
            sass.unlink()
        else:
            graph_sass = sass
            print(f"  SASS:   {sass}")

    if flamegraph:
        generate_svg(flamegraph, cpu, svg, graph_sass)
        print(f"  SVG:    {svg}")


def main():
    parser = argparse.ArgumentParser(description="Postprocess a raw stall profile.")
    parser.add_argument("--input", type=Path, required=True, help="Raw folded profile")
    parser.add_argument("--binary", type=Path, required=True, help="Profiled executable")
    parser.add_argument("-o", "--output", required=True, help="Output path prefix")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-a", "--arch", help="GPU architecture for SASS, e.g. sm_75")
    mode.add_argument("--no-sass", action="store_true", help="Keep PC offsets without SASS")
    parser.add_argument("--flamegraph", type=Path, help="Path to flamegraph.pl for SVG output")
    args = parser.parse_args()
    try:
        postprocess(args.input, args.binary, args.output, args.arch, args.flamegraph)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
