"""Whole-system FPS on the DeepStream pipeline of the edge service (ds_bench.py), inside the DeepStream image.

    python3 scripts/6_deploy/deepstream/bench_pipeline.py ENGINE [--out runs/deploy/pipeline.jsonl]

Needs the edge code at /srv/edge/src and the videos /data/sample.mp4 (native rate) and /data/sample15.mp4 (15 fps copy).
  1. 4 cameras at 15 fps, 60 s, 3 repeats
  2. 8 and 16 cameras at 15 fps, 45 s (how many cameras fit)
  3. 4 cameras saturated (the file as fast as it goes), 30 s
One JSON line per run: fps per camera and total, gap p50/p95/p99 between frames of a camera, GPU use and memory.

Output format: one JSON line per run (the RESULT of ds_bench.py plus the run settings), printed and appended to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(engine: Path, video: str, cams: int, secs: int, fps: int, mode: str, out: Path) -> None:
    env = dict(os.environ, VIDEO=video, WARM="8")
    r = subprocess.run([sys.executable, str(HERE / "ds_bench.py"), str(engine), str(cams), str(secs), str(fps)],
                       env=env, capture_output=True, text=True)
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("RESULT "):
            rec = {"model": engine.stem, "mode": mode, **json.loads(line[len("RESULT "):])}
            print(json.dumps(rec))
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", type=Path)
    p.add_argument("--out", type=Path, default=Path("/work/runs/deploy/pipeline.jsonl"))
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for rep in (1, 2, 3):
        run(a.engine, "/data/sample15.mp4", 4, 60, 15, f"paced4_r{rep}", a.out)
    for n in (8, 16):
        run(a.engine, "/data/sample15.mp4", n, 45, 15, f"paced{n}", a.out)
    run(a.engine, "/data/sample.mp4", 4, 30, 0, "saturated", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
