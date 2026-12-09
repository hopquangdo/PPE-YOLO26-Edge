"""SHO hyperparameter search + baseline comparison for one YOLO model, with full experiment logging.

Stages (each skipped if its output already exists, so a crashed run can be resumed):
  1. env/config/dataset snapshot          -> env.json, config.json, dataset.json
  2. SHO search on short proxy trainings  -> sho_candidates.csv, sho_history.jsonl, best_hyperparameters.yaml
  3. full training, SHO vs default hparams -> train/{sho,baseline}/   (the two runs train concurrently)
  4. evaluation of both on val and test   -> summary.csv, summary.json, per_class.csv
GPU utilization is sampled every 10 s into gpu_usage.csv; every training run logs to logs/<run>.log.

To keep the GPU busy, the candidates of each SHO phase (independent of each other) train in parallel as separate
processes (``--parallel``); the optimizer's random stream and results are identical to sequential evaluation.

Example:
    python scripts/1_sho/experiment.py --model weights/yolo26n.pt --data dataset/ppe-custom.yaml \
        --pop 10 --gmax 5 --parallel 5 --out runs/exp01

References:
    [1] G. Dhiman, V. Kumar, "Spotted Hyena Optimizer: A Novel Bio-inspired Based Metaheuristic Technique for
        Engineering Applications", Advances in Engineering Software 114, 2017.

Example output (runs/ppe9/sho/n_local and runs/ppe9/0_base/n-sho, YOLO26n on PPE 9 classes):
    best_hyperparameters.yaml   fitness: 0.6900290834670015, proxy_mAP50-95: 0.30997091653299846, evaluations: 85
    summary.csv                 model,dataset,split,mAP50,mAP50-95,precision,recall,params_M,GFLOPs,size_MB
                                n-sho,all,val,0.6792,0.3953,0.7161,0.6513,2.50731,13.0197,5.1644
                                n-sho,all,test,0.6389,0.3754,0.7026,0.5983,2.50731,13.0197,5.1644
    (metrics rounded to 4 decimals here)
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.engine.sho.sho import sho
sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import SEARCH_SPACE as FULL_SPACE  # sibling scripts/1_sho/search.py
from ultralytics import YOLO

GPU_FIELDS = "timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"
# Optimization-only space (augmentation stays at Ultralytics defaults); bounds suited to AdamW.
OPTIM_SPACE = {
    "lr0": (1e-4, 3e-3),
    "lrf": (0.01, 0.5),
    "momentum": (0.8, 0.98),  # AdamW beta1
    "weight_decay": (0.0, 0.001),
    "warmup_epochs": (0.0, 5.0),
    "warmup_momentum": (0.5, 0.95),
}
SPACES = {"full": FULL_SPACE, "optim": OPTIM_SPACE}
SEARCH_SPACE = FULL_SPACE  # set from --space in main()
METRIC_KEYS = {
    "mAP50-95": "metrics/mAP50-95(B)",
    "mAP50": "metrics/mAP50(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
}


def parse_opt():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--pop", type=int, default=10)
    p.add_argument("--gmax", type=int, default=5)
    p.add_argument("--proxy-epochs", type=int, default=3)
    p.add_argument("--proxy-imgsz", type=int, default=320)
    p.add_argument("--proxy-batch", type=int, default=64)
    p.add_argument("--parallel", type=int, default=5, help="SHO candidates trained concurrently on the GPU")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--patience", type=int, default=30, help="full training: early stop after N epochs w/o val gain")
    p.add_argument("--workers", type=int, default=16, help="total dataloader workers, split across parallel runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--out", required=True)
    p.add_argument("--space", choices=list(SPACES), default="full", help="full: 18 hparams; optim: 6 optimizer hparams")
    p.add_argument("--optimizer", default="auto", help="fix the optimizer so lr0/momentum are not overridden")
    p.add_argument("--proxy-close-mosaic", type=int, default=None, help="close_mosaic for proxy runs")
    p.add_argument("--skip-baseline", action="store_true", help="train only the SHO configuration")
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


# ---------------------------------------------------------------------------------------------------------------
# Training runs execute in child processes so several can share the GPU.


def worker(job_json: str) -> None:
    """Child-process entry: train one run and write its final metrics to ``job['result']``."""
    job = json.loads(job_json)
    model = YOLO(job["model"])
    model.train(**job["train"])
    metrics = getattr(model.trainer, "metrics", None) or {}
    Path(job["result"]).write_text(json.dumps({k: float(v) for k, v in metrics.items()}), encoding="utf-8")


def launch(name: str, model: str, train_kwargs: dict, out: Path) -> dict:
    """Run one training in a child process (log -> logs/<name>.log) and return its metrics and duration."""
    result = out / "logs" / f"{name}.result.json"
    result.unlink(missing_ok=True)
    job = {"model": model, "train": train_kwargs, "result": str(result)}
    t0, started = time.time(), now()
    with (out / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(
            [sys.executable, __file__, "--worker", json.dumps(job)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    metrics = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    return {
        "name": name,
        "started": started,
        "seconds": round(time.time() - t0, 1),
        "exit_code": code,
        "metrics": metrics,
    }


class GpuMonitor(threading.Thread):
    """Append one nvidia-smi sample every ``interval`` seconds (flushed, so the file is readable during the run)."""

    def __init__(self, path: Path, interval: float = 10.0):
        super().__init__(daemon=True)
        self.path, self.interval, self.stop_event = path, interval, threading.Event()

    def run(self):
        new = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as fh:
            if new:
                fh.write(GPU_FIELDS + "\n")
            while not self.stop_event.is_set():
                fh.write(sh(f"nvidia-smi --query-gpu={GPU_FIELDS} --format=csv,noheader,nounits") + "\n")
                fh.flush()
                self.stop_event.wait(self.interval)


# ---------------------------------------------------------------------------------------------------------------


def snapshot(opt, out: Path) -> None:
    import torch

    import ultralytics
    from ultralytics.data.utils import check_det_dataset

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
            "git_dirty": sh(f"git -C {ROOT} status --short --untracked-files=no"),
        },
    )
    write_json(out / "config.json", {**vars(opt), "search_space": SEARCH_SPACE, "fitness": "1 - mAP50-95 (val split)"})
    cfg = check_det_dataset(opt.data)  # resolves split paths the same way training does
    stats = {"names": cfg["names"]}
    for split in ("train", "val", "test"):
        if cfg.get(split):
            dirs = [Path(d) for d in (cfg[split] if isinstance(cfg[split], list) else [cfg[split]])]  # one dir or several
            counts = np.zeros(len(cfg["names"]), dtype=int)
            n_img = n_lbl = 0
            for img_dir in dirs:
                lbl_dir = Path(str(img_dir).replace("images", "labels"))
                n_img += sum(1 for _ in img_dir.glob("*"))
                for f in lbl_dir.glob("*.txt"):
                    n_lbl += 1
                    for line in f.read_text().splitlines():
                        if line.strip():
                            counts[int(line.split()[0])] += 1
            stats[split] = {"images": n_img, "label_files": n_lbl, "instances_per_class": counts.tolist()}
    write_json(out / "dataset.json", stats)


def run_sho(opt, out: Path) -> dict:
    result_path = out / "best_hyperparameters.yaml"
    if result_path.exists():
        return yaml.safe_load(result_path.read_text(encoding="utf-8"))

    names = list(SEARCH_SPACE)
    cand_csv, hist_path = out / "sho_candidates.csv", out / "sho_history.jsonl"
    for p in (cand_csv, hist_path):
        p.unlink(missing_ok=True)
    with cand_csv.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(
            [
                "eval_id",
                "iteration",
                "phase",
                "reused",
                "started",
                "seconds",
                "exit_code",
                "fitness",
                *METRIC_KEYS,
                *names,
            ]
        )
    state = {"eval": 0, "phase": 0}
    done: dict[tuple, dict] = {}  # position -> run; training is deterministic, so identical positions are reused
    phase_names = ["init"] + [p for _ in range(opt.gmax) for p in ("predation", "offspring")]
    workers_each = max(2, opt.workers // opt.parallel)
    proxy_extra = {} if opt.proxy_close_mosaic is None else {"close_mosaic": opt.proxy_close_mosaic}

    def objective_batch(positions: np.ndarray) -> np.ndarray:
        phase = phase_names[state["phase"]]
        iteration = (state["phase"] + 1) // 2
        state["phase"] += 1
        ids = list(range(state["eval"], state["eval"] + len(positions)))
        state["eval"] += len(positions)
        jobs, keys, resumed = [], [], set()
        for eval_id, position in zip(ids, positions):
            key = tuple(np.round(position, 12))
            keys.append(key)
            if key in done or key in keys[:-1]:
                continue
            params = dict(zip(names, map(float, position)))
            previous = finished_candidate(out, f"candidate-{eval_id:04d}", params)
            if previous is not None:  # resumed run: SHO is seeded, so a rerun proposes the same positions
                done[key] = previous
                resumed.add(key)
                continue
            kwargs = {
                "data": opt.data, "epochs": opt.proxy_epochs, "imgsz": opt.proxy_imgsz, "batch": opt.proxy_batch,
                "workers": workers_each, "device": opt.device, "seed": opt.seed, "deterministic": True,
                "cache": False, "project": str(out / "sho_candidates"), "name": f"candidate-{eval_id:04d}",
                "exist_ok": True, "plots": False, "verbose": False, "optimizer": opt.optimizer, **proxy_extra, **params,
            }  # fmt: skip
            jobs.append((key, f"candidate-{eval_id:04d}", kwargs))
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=opt.parallel) as pool:
            for (key, *_), run in zip(jobs, pool.map(lambda j: launch(j[1], opt.model, j[2], out), jobs)):
                done[key] = run
        new = {j[0] for j in jobs} | resumed  # positions actually trained (now or before a restart)
        fitness = []
        with cand_csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for i, (eval_id, key, position) in enumerate(zip(ids, keys, positions)):
                run = done[key]
                reused = key not in new or key in keys[:i]
                m = run["metrics"].get(METRIC_KEYS["mAP50-95"], np.nan)
                f = 1.0 - m if np.isfinite(m) else 1.0  # a failed/diverged candidate gets the worst fitness
                fitness.append(f)
                w.writerow([eval_id, iteration, phase, int(reused), run["started"], 0 if reused else run["seconds"],
                            run["exit_code"], f, *(run["metrics"].get(k) for k in METRIC_KEYS.values()),
                            *map(float, position)])  # fmt: skip
        best = 1 - min(fitness)
        print(f"[SHO] t={iteration} {phase:9s} evals {ids[0]}-{ids[-1]}: best mAP50-95={best:.4f} "
              f"({time.time() - t0:.0f}s, {len(jobs)} trained, {len(ids) - len(jobs)} reused/resumed, x{opt.parallel} parallel)", flush=True)  # fmt: skip
        return np.asarray(fitness)

    def on_iteration(t, population, fitness):
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"iteration": t, "evals_so_far": state["eval"], "fitness": fitness.tolist(),
                                 "population": population.tolist()}) + "\n")  # fmt: skip

    t0 = time.time()
    best_fitness, best_position, convergence = sho(
        opt.pop, opt.gmax, [b[0] for b in SEARCH_SPACE.values()], [b[1] for b in SEARCH_SPACE.values()],
        len(names), None, seed=opt.seed, on_iteration=on_iteration, fobj_batch=objective_batch,
    )  # fmt: skip
    result = {
        "fitness": float(best_fitness),
        "proxy_mAP50-95": 1 - float(best_fitness),
        "evaluations": state["eval"],
        "parallel": opt.parallel,
        "seconds": round(time.time() - t0, 1),
        "convergence": [float(v) for v in convergence],
        "hyperparameters": dict(zip(names, map(float, best_position))),
    }
    result_path.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    return result


def finished_candidate(out: Path, name: str, params: dict) -> dict | None:
    """Result of a candidate already trained by an earlier (interrupted) run with the same hyperparameters."""
    result, args = out / "logs" / f"{name}.result.json", out / "sho_candidates" / name / "args.yaml"
    if not (result.exists() and args.exists()):
        return None
    trained = yaml.safe_load(args.read_text(encoding="utf-8"))
    if any(not np.isclose(float(trained.get(k, np.nan)), v, rtol=0, atol=1e-9) for k, v in params.items()):
        return None
    started = datetime.fromtimestamp(args.stat().st_mtime, timezone.utc)
    return {
        "name": name,
        "started": started.isoformat(timespec="seconds"),
        "seconds": round(result.stat().st_mtime - args.stat().st_mtime, 1),
        "exit_code": 0,
        "metrics": json.loads(result.read_text(encoding="utf-8")),
    }


def train_full(opt, out: Path, hyps: dict[str, dict]) -> dict[str, dict]:
    """Train each configuration for the full budget; runs not yet finished train concurrently."""
    timings, todo = {}, []
    for name, hyp in hyps.items():
        timing_path = out / "train" / name / "timing.json"
        if (out / "train" / name / "weights" / "best.pt").exists() and timing_path.exists():
            timings[name] = json.loads(timing_path.read_text(encoding="utf-8"))
        else:
            todo.append((name, hyp))
    if todo:
        each = max(2, opt.workers // len(todo))
        jobs = [
            (name, {"data": opt.data, "epochs": opt.epochs, "imgsz": opt.imgsz, "batch": opt.batch, "workers": each,
                    "device": opt.device, "seed": opt.seed, "deterministic": True, "cache": False,
                    "patience": opt.patience, "optimizer": opt.optimizer, "project": str(out / "train"), "name": name, "exist_ok": True, **hyp}, hyp)
            for name, hyp in todo
        ]  # fmt: skip
        print(f"[FULL] training {[j[0] for j in jobs]} concurrently", flush=True)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            runs = list(pool.map(lambda j: launch(j[0], opt.model, j[1], out), jobs))
        for (name, _, hyp), run in zip(jobs, runs):
            if run["exit_code"] != 0:
                raise RuntimeError(f"full training '{name}' failed; see {out / 'logs' / (name + '.log')}")
            timings[name] = {"started": run["started"], "seconds": run["seconds"], "concurrent_with": len(jobs) - 1,
                             "hyperparameters": hyp}  # fmt: skip
            write_json(out / "train" / name / "timing.json", timings[name])
            print(f"[FULL] {name} done in {run['seconds'] / 3600:.2f} h", flush=True)
    return timings


def evaluate(opt, out: Path, runs: dict[str, dict]) -> None:
    from ultralytics.utils.torch_utils import get_flops

    rows, per_class = [], []
    for name, timing in runs.items():
        weights = out / "train" / name / "weights" / "best.pt"
        for split in ("val", "test"):
            model = YOLO(str(weights))
            r = model.val(data=opt.data, split=split, imgsz=opt.imgsz, batch=opt.batch, device=opt.device,
                          project=str(out / "eval"), name=f"{name}-{split}", exist_ok=True, plots=True)  # fmt: skip
            p, rc = float(r.box.mp), float(r.box.mr)
            rows.append({
                "model": name, "split": split, "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
                "params_M": sum(x.numel() for x in model.model.parameters()) / 1e6,
                "GFLOPs": get_flops(model.model, opt.imgsz),
                "size_MB": weights.stat().st_size / 2**20,
                "preprocess_ms": r.speed["preprocess"], "inference_ms": r.speed["inference"],
                "postprocess_ms": r.speed["postprocess"], "train_hours": timing["seconds"] / 3600,
            })  # fmt: skip
            for i, c in enumerate(r.box.ap_class_index):
                per_class.append({"model": name, "split": split, "class": r.names[int(c)],
                                  "AP50": float(r.box.ap50[i]), "AP50-95": float(r.box.ap[i])})  # fmt: skip
    for path, data in ((out / "summary.csv", rows), (out / "per_class.csv", per_class)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_json(out / "summary.json", rows)


def main(opt):
    global SEARCH_SPACE
    SEARCH_SPACE = SPACES[opt.space]
    out = Path(opt.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    monitor = GpuMonitor(out / "gpu_usage.csv")
    monitor.start()
    try:
        if not (out / "env.json").exists():
            snapshot(opt, out)
        sho_result = run_sho(opt, out)
        configs = {"sho": sho_result["hyperparameters"]} | ({} if opt.skip_baseline else {"baseline": {}})
        runs = train_full(opt, out, configs)
        evaluate(opt, out, runs)
        write_json(out / "timings.json", {"seconds": {"sho_search": sho_result["seconds"],
                                                      **{k: v["seconds"] for k, v in runs.items()}},
                                          "finished": now()})  # fmt: skip
        print(f"DONE -> {out}", flush=True)
    finally:
        monitor.stop_event.set()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main(parse_opt())
