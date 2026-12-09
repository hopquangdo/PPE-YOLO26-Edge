"""Latency of TensorRT engines with trtexec: GPU compute time (median, p95, p99) and throughput per batch size.

    python scripts/6_deploy/bench_engine.py runs/deploy/engines/A_int8.engine runs/deploy/engines/base_fp16.engine \\
        --batches 1 2 4 8 16 --out runs/deploy/bench_r1.jsonl

Same protocol as the report: no host<->device copies, spin wait, CUDA graph, 500 ms warm-up, at least 8 s and 100 runs
per point. Prints and appends one JSON line per (engine, batch); FPS = batch * 1000 / median.
To measure as on a Jetson Orin Nano from a desktop GPU, run it under edge_emu.py.

Output format (one JSON line per engine and batch, printed and appended to --out):
    {"model": <engine name>, "batch": <b>, "gpu_median_ms": ..., "gpu_p95_ms": ..., "gpu_p99_ms": ..., "qps": ...,
     "fps": <batch * 1000 / median>, "engine_mb": ...}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

NUM = r"([0-9.]+)"


def bench(trtexec: str, engine: Path, batch: int, imgsz: int, duration: int, graph: bool) -> dict:
    cmd = [trtexec, f"--loadEngine={engine}", f"--shapes=images:{batch}x3x{imgsz}x{imgsz}", "--noDataTransfers",
           "--useSpinWait", "--warmUp=500", f"--duration={duration}", "--iterations=100"]
    if graph:
        cmd.append("--useCudaGraph")
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    line = next((l for l in out.splitlines() if "GPU Compute Time" in l), "")
    get = lambda key: float(m.group(1)) if (m := re.search(rf"{key} = {NUM} ms", line)) else None
    qps = re.search(rf"Throughput: {NUM} qps", out)
    med = get("median")
    return {
        "model": engine.stem, "batch": batch, "gpu_median_ms": med, "gpu_p95_ms": get(r"percentile\(95%\)"),
        "gpu_p99_ms": get(r"percentile\(99%\)"), "qps": float(qps.group(1)) if qps else None,
        "fps": round(batch * 1000 / med, 1) if med else None, "engine_mb": round(engine.stat().st_size / 2**20, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("engines", nargs="+", type=Path)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--duration", type=int, default=8)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--trtexec", default=os.environ.get("TRTEXEC", "/usr/src/tensorrt/bin/trtexec"))
    p.add_argument("--out", type=Path, default=Path("runs/deploy/bench.jsonl"))
    o = p.parse_args()

    o.out.parent.mkdir(parents=True, exist_ok=True)
    with o.out.open("a") as f:
        for eng in o.engines:
            for b in o.batches:
                r = bench(o.trtexec, eng, b, o.imgsz, o.duration, not o.no_cuda_graph)
                print(json.dumps(r))
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
