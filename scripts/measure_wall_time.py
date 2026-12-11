#!/usr/bin/env python3

import subprocess
import sys
import time
from pathlib import Path


def main():
    if len(sys.argv) < 3:
        print(
            "Usage: measure_wall_time.py OUTPUT COMMAND [ARG ...]",
            file=sys.stderr,
        )
        return 2

    output = Path(sys.argv[1])
    command = sys.argv[2:]

    start = time.monotonic_ns()
    result = subprocess.run(command)
    elapsed_seconds = (time.monotonic_ns() - start) / 1_000_000_000
    output.write_text(f"{elapsed_seconds:.9f}\n", encoding="utf-8")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
