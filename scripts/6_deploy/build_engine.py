"""ONNX -> TensorRT engine with trtexec, with the same flags as the engines in the report.

    python scripts/6_deploy/build_engine.py --onnx runs/deploy/onnx/B_qat.onnx --name B_qat --prec int8
    python scripts/6_deploy/build_engine.py --all                       # every ONNX of the report found in --onnx-dir
    python scripts/6_deploy/build_engine.py --all --docker              # same, inside the DeepStream image (edge-ds:dev)

int8: a Q/DQ ONNX (PTQ or QAT, from 3_quantize/tie_qat_scales.py) -> "--int8 --fp16": TensorRT follows the Q/DQ nodes and
      keeps what is not quantized (the two attention blocks) in FP16.
fp16 / fp32: a plain ONNX (export_onnx.py).
Input 960x960, dynamic batch 1..16 (opt 8), so one engine serves every camera count of a node and the batch sweep.
Build where the engine will run (inside the DeepStream image, or on the Jetson): an engine is tied to the GPU and the
TensorRT version that built it. Writes OUT/NAME.engine, NAME_build.log and NAME_layer.json (layer precisions, read by
5_report/engine_layers.py to count INT8 / FP16 / Reformat layers).

Output format: the trtexec command, then "built <name> exit=<return code> size=<engine bytes>" per engine
("skip <name> ..." when it already exists, "missing <onnx>, skip <name>" with --all).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREC_FLAGS = {"int8": ["--int8", "--fp16"], "fp16": ["--fp16"], "fp32": []}
# ONNX file stem -> (engine name, precision) for --all
REPORT_SET = [("base", "G_fp32", "fp32"), ("base", "G_fp16", "fp16"), ("dense_qat", "G_int8", "int8")] + [
    (f"{b}_{k}", f"{b}_{k}", "int8" if k in ("qat", "ptq") else k) for b in ("A", "B") for k in ("fp32", "fp16", "ptq", "qat")
] + [("B_notie", "B_notie", "int8"), ("B_attn8", "B_attn8", "int8")]


def trtexec_cmd(trtexec: str, onnx: Path, out: Path, name: str, prec: str, imgsz: int, opt: int, maxb: int) -> list[str]:
    s = f"x3x{imgsz}x{imgsz}"
    return [trtexec, f"--onnx={onnx}", f"--saveEngine={out / (name + '.engine')}",
            f"--minShapes=images:1{s}", f"--optShapes=images:{opt}{s}", f"--maxShapes=images:{maxb}{s}",
            *PREC_FLAGS[prec], "--memPoolSize=workspace:2048", f"--timingCacheFile={out / 'timing.cache'}",
            f"--exportLayerInfo={out / (name + '_layer.json')}", "--profilingVerbosity=detailed"]


def build(args, onnx: Path, name: str, prec: str) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.engine").exists() and not args.force:
        print(f"skip {name} (exists, --force to rebuild)")
        return 0
    cmd = trtexec_cmd(args.trtexec, onnx, out, name, prec, args.imgsz, args.opt, args.max)
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    with open(out / f"{name}_build.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    size = (out / f"{name}.engine").stat().st_size if (out / f"{name}.engine").exists() else "-"
    print(f"built {name} exit={rc} size={size}")
    return rc


def in_docker(args) -> int:
    """Re-run this script inside the DeepStream image with the repo mounted at /work."""
    inner = [a for a in sys.argv[1:] if a != "--docker"]
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", f"{ROOT}:/work", "-w", "/work", args.image,
           "python3", "scripts/6_deploy/build_engine.py", *inner]
    return subprocess.run(cmd).returncode


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=Path, help="one ONNX to build")
    p.add_argument("--name", help="engine name (default: ONNX stem)")
    p.add_argument("--prec", choices=sorted(PREC_FLAGS), default="int8")
    p.add_argument("--all", action="store_true", help="build the report set from --onnx-dir")
    p.add_argument("--onnx-dir", default="runs/deploy/onnx")
    p.add_argument("--out", default="runs/deploy/engines")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--opt", type=int, default=8, help="optimisation batch")
    p.add_argument("--max", type=int, default=16, help="largest batch")
    p.add_argument("--trtexec", default=os.environ.get("TRTEXEC", "/usr/src/tensorrt/bin/trtexec"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the trtexec commands only")
    p.add_argument("--docker", action="store_true", help="run inside the DeepStream image")
    p.add_argument("--image", default=os.environ.get("IMAGE", "edge-ds:dev"))
    args = p.parse_args()
    if args.docker:
        return in_docker(args)
    if args.all:
        rc = 0
        for stem, name, prec in REPORT_SET:
            onnx = Path(args.onnx_dir) / f"{stem}.onnx"
            if not onnx.exists():
                print(f"missing {onnx}, skip {name}")
                continue
            rc |= build(args, onnx, name, prec)
        return rc
    if not args.onnx:
        p.error("--onnx or --all is required")
    return build(args, args.onnx, args.name or args.onnx.stem, args.prec)


if __name__ == "__main__":
    sys.exit(main())
