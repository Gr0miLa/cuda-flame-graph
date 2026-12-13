import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from enrich_sass import FoldedParseError, parse_folded_line


def resolve_symbols(binary, offsets):
    if not offsets:
        return {}

    headers = subprocess.check_output(
        ["readelf", "-Wl", binary], text=True, env={**os.environ, "LC_ALL": "C"}
    )
    loads = [line.split() for line in headers.splitlines() if line.lstrip().startswith("LOAD ")]
    if not loads:
        raise ValueError("binary has no ELF load segments")
    page = os.sysconf("SC_PAGE_SIZE")
    base = min(int(segment[2], 16) for segment in loads) // page * page
    executable = [
        range(int(segment[2], 16), int(segment[2], 16) + int(segment[5], 16))
        for segment in loads if "E" in segment[6:-1]
    ]
    frames = [frame for frame, offset in offsets.items()
              if any(base + offset in segment for segment in executable)]
    if not frames:
        return {}

    addresses = "".join(f"{base + offsets[frame]:x}\n" for frame in frames)
    lines = subprocess.check_output(
        ["addr2line", "-C", "-f", "-e", binary], input=addresses, text=True
    ).splitlines()
    if len(lines) != 2 * len(frames):
        raise ValueError("unexpected addr2line output")
    return {frame: name for frame, name in zip(frames, lines[::2])
            if name and name != "??" and ";" not in name}


def enrich_cpu(source, binary, output):
    if not binary.is_file():
        raise ValueError(f"binary does not exist: {binary}")
    if output.exists() and (output.samefile(source) or output.samefile(binary)):
        raise ValueError("output must differ from input and binary")

    pattern = re.compile(re.escape(binary.name) + r"\[\+0x([0-9a-f]+)\]")
    rows = []
    offsets = {}
    with source.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = parse_folded_line(line, number)
            rows.append(row)
            for frame in row.frames[:-3]:
                if frame not in offsets and (match := pattern.fullmatch(frame)):
                    offsets[frame] = int(match[1], 16)
    if not rows:
        raise ValueError("empty folded input")

    symbols = resolve_symbols(binary, offsets)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = covered = 0
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            cpu = row.frames[:-3]
            total += row.weight
            if any(frame in symbols for frame in cpu):
                covered += row.weight
            frames = [symbols.get(frame, frame) for frame in cpu]
            frames.extend(row.frames[-3:])
            print(";".join(frames), row.weight, file=stream)
    print(f"CPU offsets resolved: {len(symbols)}/{len(offsets)}", file=sys.stderr)
    print(f"Weight with resolved CPU frames: {covered}/{total}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Resolve main executable frames in raw stall folded stacks")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        enrich_cpu(args.input, args.binary.absolute(), args.output)
    except (OSError, ValueError, FoldedParseError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
