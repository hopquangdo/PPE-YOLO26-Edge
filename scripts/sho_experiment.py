"""SHO hyperparameter search + baseline comparison for one YOLO model, with full experiment logging.

Stages (each skipped if its output already exists, so a crashed run can be resumed):
  1. env/config/dataset snapshot         -> env.json, config.json, dataset.json
  2. SHO search on short proxy trainings -> sho_candidates.csv, sho_history.jsonl, best_hyperparameters.yaml
  3. full training with SHO hyperparams  -> train/sho/
  4. full training with default hparams  -> train/baseline/
  5. evaluation of both on val and test  -> summary.csv, summary.json, per_class.csv
GPU utilization is sampled every 10 s into gpu_usage.csv for the whole run.

Example:
    python scripts/sho_experiment.py --model weights/yolo26n.pt --data dataset/ppe-custom.yaml \
        --pop 10 --gmax 5 --out runs/report-sho-baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization.sho import sho
from scripts.sho_search import SEARCH_SPACE
from ultralytics import YOLO

GPU_FIELDS = "timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"


def parse_opt():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--pop", type=int, default=10)
    p.add_argument("--gmax", type=int, default=5)
    p.add_argument("--proxy-epochs", type=int, default=3)
    p.add_argument("--proxy-imgsz", type=int, default=320)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--out", required=True)
    return p.parse_args()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:  # informational only
        return f"unavailable: {exc}"


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def snapshot(opt, out: Path) -> None:
    import torch

    import ultralytics

    write_json(
        out / "env.json",
        {
            "time": now(),
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
            "cpu_count": sh("nproc"),
            "memory": sh("free -g | sed -n 2p"),
            "git_commit": sh(f"git -C {ROOT} rev-parse HEAD"),
            "git_dirty": sh(f"git -C {ROOT} status --short"),
        },
    )
    write_json(out / "config.json", {**vars(opt), "search_space": SEARCH_SPACE, "fitness": "1 - mAP50-95 (val split)"})
    from ultralytics.data.utils import check_det_dataset

    cfg = check_det_dataset(opt.data)  # resolves split paths the same way training does
    stats = {"names": cfg["names"]}
    for split in ("train", "val", "test"):
        if cfg.get(split):
            img_dir = Path(cfg[split])
            lbl_dir = Path(str(img_dir).replace("images", "labels"))
            counts = np.zeros(len(cfg["names"]), dtype=int)
            for f in lbl_dir.glob("*.txt"):
                for line in f.read_text().splitlines():
                    if line.strip():
                        counts[int(line.split()[0])] += 1
            stats[split] = {
                "images": sum(1 for _ in img_dir.glob("*")),
                "label_files": sum(1 for _ in lbl_dir.glob("*.txt")),
                "instances_per_class": counts.tolist(),
            }
    write_json(out / "dataset.json", stats)


def run_sho(opt, out: Path) -> dict:
    result_path = out / "best_hyperparameters.yaml"
    if result_path.exists():
        return yaml.safe_load(result_path.read_text(encoding="utf-8"))

    names = list(SEARCH_SPACE)
    cand_csv = out / "sho_candidates.csv"
    hist_path = out / "sho_history.jsonl"
    for p in (cand_csv, hist_path):
        p.unlink(missing_ok=True)
    with cand_csv.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(
            ["eval_id", "started", "seconds", "fitness", "mAP50-95", "mAP50", "precision", "recall", *names]
        )
    counter = {"n": 0}

    def objective(position: np.ndarray) -> float:
        eval_id = counter["n"]
        counter["n"] += 1
        params = dict(zip(names, map(float, position)))
        t0, started = time.time(), now()
        model = YOLO(opt.model)
        model.train(
            data=opt.data,
            epochs=opt.proxy_epochs,
            imgsz=opt.proxy_imgsz,
            batch=opt.batch,
            workers=opt.workers,
            device=opt.device,
            seed=opt.seed,
            deterministic=True,
            cache="ram",
            project=str(out / "sho_candidates"),
            name=f"candidate-{eval_id:04d}",
            exist_ok=True,
            plots=False,
            verbose=False,
            **params,
        )
        box = model.trainer.metrics if hasattr(model, "trainer") else {}
        m = float(box.get("metrics/mAP50-95(B)", np.nan))
        fitness = 1.0 - m if np.isfinite(m) else 1.0  # a diverged candidate gets the worst fitness
        with cand_csv.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(
                [
                    eval_id,
                    started,
                    round(time.time() - t0, 1),
                    fitness,
                    m,
                    box.get("metrics/mAP50(B)"),
                    box.get("metrics/precision(B)"),
                    box.get("metrics/recall(B)"),
                    *params.values(),
                ]
            )
        print(f"[SHO] eval {eval_id}: mAP50-95={m:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return fitness

    def on_iteration(t, population, fitness):
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "iteration": t,
                        "evals_so_far": counter["n"],
                        "fitness": fitness.tolist(),
                        "population": population.tolist(),
                    }
                )
                + "\n"
            )

    t0 = time.time()
    best_fitness, best_position, convergence = sho(
        opt.pop,
        opt.gmax,
        [b[0] for b in SEARCH_SPACE.values()],
        [b[1] for b in SEARCH_SPACE.values()],
        len(names),
        objective,
        seed=opt.seed,
        on_iteration=on_iteration,
    )
    result = {
        "fitness": float(best_fitness),
        "proxy_mAP50-95": 1 - float(best_fitness),
        "evaluations": counter["n"],
        "seconds": round(time.time() - t0, 1),
        "convergence": [float(v) for v in convergence],
        "hyperparameters": dict(zip(names, map(float, best_position))),
    }
    result_path.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    return result


def train_full(opt, out: Path, name: str, hyp: dict) -> dict:
    run_dir = out / "train" / name
    best = run_dir / "weights" / "best.pt"
    timing_path = run_dir / "timing.json"
    if best.exists() and timing_path.exists():
        return json.loads(timing_path.read_text(encoding="utf-8"))
    t0, started = time.time(), now()
    YOLO(opt.model).train(
        data=opt.data,
        epochs=opt.epochs,
        imgsz=opt.imgsz,
        batch=opt.batch,
        workers=opt.workers,
        device=opt.device,
        seed=opt.seed,
        deterministic=True,
        cache="ram",
        project=str(out / "train"),
        name=name,
        exist_ok=True,
        **hyp,
    )
    timing = {"started": started, "seconds": round(time.time() - t0, 1), "hyperparameters": hyp}
    write_json(timing_path, timing)
    return timing


def evaluate(opt, out: Path, runs: dict[str, dict]) -> None:
    from ultralytics.utils.torch_utils import get_flops

    rows, per_class = [], []
    for name, timing in runs.items():
        weights = out / "train" / name / "weights" / "best.pt"
        for split in ("val", "test"):
            model = YOLO(str(weights))
            r = model.val(
                data=opt.data,
                split=split,
                imgsz=opt.imgsz,
                batch=opt.batch,
                device=opt.device,
                project=str(out / "eval"),
                name=f"{name}-{split}",
                exist_ok=True,
                plots=True,
            )
            p, rc = float(r.box.mp), float(r.box.mr)
            rows.append(
                {
                    "model": name,
                    "split": split,
                    "mAP50": float(r.box.map50),
                    "mAP50-95": float(r.box.map),
                    "precision": p,
                    "recall": rc,
                    "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
                    "params_M": sum(x.numel() for x in model.model.parameters()) / 1e6,
                    "GFLOPs": get_flops(model.model, opt.imgsz),
                    "size_MB": weights.stat().st_size / 2**20,
                    "preprocess_ms": r.speed["preprocess"],
                    "inference_ms": r.speed["inference"],
                    "postprocess_ms": r.speed["postprocess"],
                    "train_hours": timing["seconds"] / 3600,
                }
            )
            for i, c in enumerate(r.box.ap_class_index):
                per_class.append(
                    {
                        "model": name,
                        "split": split,
                        "class": r.names[int(c)],
                        "AP50": float(r.box.ap50[i]),
                        "AP50-95": float(r.box.ap[i]),
                    }
                )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(per_class)
    write_json(out / "summary.json", rows)


def main(opt):
    out = Path(opt.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    gpu_log = subprocess.Popen(
        [
            "nvidia-smi",
            f"--query-gpu={GPU_FIELDS}",
            "--format=csv",
            "-l",
            "10",
            "-f",
            str(out / f"gpu_usage_{int(time.time())}.csv"),
        ]
    )
    stages = {}
    try:
        if not (out / "env.json").exists():
            snapshot(opt, out)
        t = time.time()
        sho_result = run_sho(opt, out)
        stages["sho"] = sho_result.get("seconds", round(time.time() - t, 1))
        runs = {
            "sho": train_full(opt, out, "sho", sho_result["hyperparameters"]),
            "baseline": train_full(opt, out, "baseline", {}),
        }
        stages.update({k: v["seconds"] for k, v in runs.items()})
        evaluate(opt, out, runs)
        write_json(out / "timings.json", {"seconds": stages, "finished": now()})
        print(f"DONE -> {out}", flush=True)
    finally:
        gpu_log.terminate()


if __name__ == "__main__":
    main(parse_opt())
