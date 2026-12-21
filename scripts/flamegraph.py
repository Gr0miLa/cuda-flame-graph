import re
import subprocess
import tempfile
from pathlib import Path

from enrich_sass import parse_folded_line


CUDA_FRAME = re.compile(
    r"^(?:__device_stub__|cuda[A-Z]|cu[A-Z]|cublas|cupti|lib(?:cuda|cudart|cublas(?:Lt)?|cupti)\.so)"
)


def annotate(cpu_line, sass_line, number):
    row = parse_folded_line(cpu_line, number)
    *cpu, kernel, reason, pc = row.frames
    frames = [name + "_[k]" if CUDA_FRAME.match(name) else name for name in cpu]
    frames.extend(["-", kernel + "_[i]"])

    if sass_line != cpu_line:
        enriched = parse_folded_line(sass_line, number)
        original = enriched.frames[:-3] + enriched.frames[-2:]
        if original != row.frames or enriched.weight != row.weight:
            raise ValueError(f"CPU and SASS profiles differ at line {number}")
        frames.append(enriched.frames[-3] + "_[j]")

    frames.extend([reason + "_[j]", pc + "_[j]"])
    return f"{';'.join(frames)} {row.weight}\n"


def generate_svg(flamegraph, cpu, output, sass=None):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        annotated = Path(directory) / "graph.folded"
        temp = Path(directory) / "graph.svg"
        with cpu.open() as source, annotated.open("w") as target:
            if sass is None:
                for number, line in enumerate(source, 1):
                    target.write(annotate(line, line, number))
            else:
                with sass.open() as enriched:
                    for number, (a, b) in enumerate(zip(source, enriched, strict=True), 1):
                        target.write(annotate(a, b, number))

        command = [flamegraph.absolute(), "--colors", "java", "--countname", "latencySamples", annotated]
        with temp.open("wb") as stream:
            result = subprocess.run(command, stdout=stream)
        if result.returncode:
            raise RuntimeError("SVG generation failed. Folded profiles are still available.")
        if not temp.stat().st_size:
            raise ValueError(f"FlameGraph produced an empty SVG for {cpu}")
        temp.replace(output)
