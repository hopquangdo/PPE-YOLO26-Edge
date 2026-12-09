"""Latency of ONNX models on CPU with ONNX Runtime: median per repeat, then mean and std over repeats.

    python scripts/6_deploy/bench_onnx_cpu.py runs/deploy/onnx/base_fp32.onnx runs/deploy/onnx/prune_fp32.onnx \\
        --repeats 3 --out runs/deploy/bench_onnx_cpu.jsonl

Same input as bench_engine.py (batch 1, 960x960 by default). Only FP32 graphs are benchmarked: ONNX Runtime can run a
Q/DQ graph on CPU, but with its own int8 kernels, so the number says nothing about the TensorRT INT8 engine. Run it
with no training job on the machine and a fixed --threads, otherwise the dataloader workers compete for the cores. One JSON line per model: `median_ms` is the list of
per-repeat medians, `mean_ms` and `std_ms` summarise them.

Example output (runs/ppe9/_server563/ds/final/v6/fm/cpu.jsonl, one line per model):
    {"model": "f21_n_kd_fp", "batch": 1, "imgsz": 960, "threads": 8, "median_ms": [44.508, 44.997, 44.804],
     "mean_ms": 44.77, "std_ms": 0.246, "ort": "1.32.0", "cpu": "x86_64"}
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def bench(path: Path, imgsz: int, batch: int, warmup: int, iters: int, repeats: int, threads: int) -> dict:
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).random((batch, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    meds = []
    for _ in range(repeats):
        t = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run(None, {name: x})
            t.append((time.perf_counter() - t0) * 1000)
        meds.append(round(statistics.median(t), 3))
    return {
        "model": path.stem, "batch": batch, "imgsz": imgsz, "threads": threads or "default",
        "median_ms": meds, "mean_ms": round(statistics.mean(meds), 3),
        "std_ms": round(statistics.stdev(meds), 3) if len(meds) > 1 else 0.0,
        "ort": ort.__version__, "cpu": platform.processor() or platform.machine(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=8, help="intra-op threads; 0 = ONNX Runtime default")
    p.add_argument("--out", type=Path, default=Path("runs/deploy/bench_onnx_cpu.jsonl"))
    o = p.parse_args()

    o.out.parent.mkdir(parents=True, exist_ok=True)
    with o.out.open("a") as f:
        for m in o.models:
            r = bench(m, o.imgsz, o.batch, o.warmup, o.iters, o.repeats, o.threads)
            print(json.dumps(r))
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
