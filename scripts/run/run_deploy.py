"""Deploy chain of the report: QAT/FP32 checkpoints -> ONNX -> engines -> latency (edge limits, 3 repeats)
-> engine mAP -> DeepStream pipeline.

    python scripts/run/run_deploy.py --a-ckpt A_qat.pt --b-ckpt B_qat.pt --dense-ckpt dense_qat.pt --base-pt yolo26n_sho.pt

Every step skips what already exists, so a rerun continues where it stopped. Needs root for the edge limits.
Outputs in runs/deploy/: onnx/, engines/, bench_r{1,2,3}.jsonl, eval/*.json, pipeline.jsonl, progress.txt.

Output format: one progress line per finished step, also appended to runs/deploy/progress.txt:
    <YYYY-MM-DD HH:MM> export start | export done | build done | bench done | eval done | DEPLOY_DONE
"""

from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/6_deploy"))
from edge_emu import edge_emu  # noqa: E402

R = Path("runs/deploy")


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%F %H:%M} {msg}"
    print(line)
    with open(R / "progress.txt", "a") as f:
        f.write(line + "\n")


def sh(cmd: list[str], logfile: Path | None = None) -> int:
    if logfile:
        with open(logfile, "w") as f:
            return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-ckpt"), p.add_argument("--b-ckpt"), p.add_argument("--dense-ckpt"), p.add_argument("--base-pt")
    p.add_argument("--pipeline-engine", default="B_qat", help="engine measured on the DeepStream pipeline")
    p.add_argument("--image", default=os.environ.get("IMAGE", "edge-ds:dev"))
    a = p.parse_args()
    os.environ.setdefault("QAT_DETECT_INT8", "1")  # the Detect head is INT8 in every engine of the report
    py = sys.executable
    (R / "onnx").mkdir(parents=True, exist_ok=True)
    (R / "eval").mkdir(parents=True, exist_ok=True)

    log("export start")
    for ck, name in ((a.a_ckpt, "A_qat"), (a.b_ckpt, "B_qat"), (a.dense_ckpt, "dense_qat")):
        if ck and not (R / "onnx" / f"{name}.onnx").exists():
            sh([py, "scripts/3_quantize/tie_qat_scales.py", "--checkpoint", ck, "--out-onnx", str(R / "onnx" / f"{name}.onnx"),
                "--imgsz", "960"], R / "onnx" / f"{name}.log")
    if a.base_pt and not (R / "onnx" / "base.onnx").exists():
        sh([py, "scripts/6_deploy/export_onnx.py", "--weights", a.base_pt, "--out", str(R / "onnx/base.onnx")], R / "onnx/base.log")
    log("export done")

    sh([py, "scripts/6_deploy/build_engine.py", "--all", "--docker", "--image", a.image,
        "--onnx-dir", f"/work/{R}/onnx", "--out", f"/work/{R}/engines"])
    log("build done")

    engines = sorted(f"/work/{e}" for e in (R / "engines").glob("*.engine"))
    with edge_emu(a.image) as run:
        for r in (1, 2, 3):
            run(["python3", "scripts/6_deploy/bench_engine.py", *engines, "--batches", "1", "2", "4", "8", "16",
                 "--out", f"/work/{R}/bench_r{r}.jsonl"])
    log("bench done")

    for e in sorted((R / "engines").glob("*.engine")):
        sh([py, "scripts/6_deploy/eval_engine.py", str(e), "--out", str(R / "eval" / f"{e.stem}.json")])
    log("eval done")

    sh(["docker", "run", "--rm", "--gpus", "all", "--ipc=host", "-v", f"{ROOT}:/work", "-w", "/work",
        "-v", "/home/ubuntu/dqh/data:/data:ro", a.image, "python3", "scripts/6_deploy/deepstream/bench_pipeline.py",
        f"/work/{R}/engines/{a.pipeline_engine}.engine", "--out", f"/work/{R}/pipeline.jsonl"])
    log("DEPLOY_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
