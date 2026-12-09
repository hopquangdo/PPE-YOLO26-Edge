"""Shared configuration and helpers for the notebooks (exp16: 9-class PPE, YOLO26 s and n, SHO vs default hyper-parameters).

Notebooks only orchestrate: every training / evaluation step is a script in ``scripts/`` called through :func:`run`, and
every result is read back from ``<run>/summary/*.csv`` and ``<run>/per_class/*.csv`` written by ``scripts/4_eval/eval_sets.py``.
A step is skipped when its output already exists, so a notebook can be re-executed end to end at any time.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
EXP = ROOT / "runs" / "exp16-ppe9-sho"
FIGURES = ROOT / "reports" / "ppe_paper" / "figures"


def tracking_env(out: Path = EXP) -> dict:
    """MLflow credentials from ``<repo>/.env`` (DagsHub, git-ignored), read at every call; one MLflow experiment per run dir."""
    f = ROOT / ".env"
    if not f.exists():
        return {}
    env = dict(l.split("=", 1) for l in f.read_text(encoding="utf-8").splitlines() if l.startswith("MLFLOW_") and "=" in l)
    return {**env, "MLFLOW_EXPERIMENT_NAME": out.name} if "MLFLOW_TRACKING_URI" in env else {}


# ---------------------------------------------------------------- data
DATASET = "dataset/ppe9" if (ROOT / "dataset" / "ppe9").exists() else "dataset"  # server keeps the dataset in dataset/ppe9
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "boots", "no_boots"]
DATA = f"{DATASET}/ppe-all.yaml"  # training + checkpoint selection: all six sources together
SOURCES = {  # name -> folder: how many images each source contributes
    "BASELINE/v1": "Data Hải (view ngang)",
    "BASELINE/v2": "Data bổ sung (view ngang)",
    "CLIENT 1": "Client 1",
    "CLIENT 2": "Client 2 (top-down)",
    "CLIENT 3": "Client 3",
    "CLIENT 4": "Client 4",
}
EVAL_SETS = {  # name -> yaml; val/test of each is scored separately
    "all": f"{DATASET}/ppe-all.yaml",
    "baseline": f"{DATASET}/eval-baseline.yaml",  # v1 + v2
    "client1": f"{DATASET}/eval-client1.yaml",
    "client2": f"{DATASET}/eval-client2.yaml",
    "client3": f"{DATASET}/eval-client3.yaml",
    "client4": f"{DATASET}/eval-client4.yaml",
}
EVAL_LABELS = {"all": "Tổng hợp", "baseline": "View ngang", "client1": "Client 1", "client2": "Client 2",
               "client3": "Client 3", "client4": "Client 4"}

# ---------------------------------------------------------------- shared training settings
IMGSZ, SEED, DEVICE, WORKERS = 960, 0, 0, 16
MODELS = {"s": "weights/yolo26s.pt", "n": "weights/yolo26n.pt"}  # teacher and student
RUNS = {  # model name -> (SHO experiment dir, run folder inside train/)
    "s-default": ("s", "baseline"),
    "s-sho": ("s", "sho"),
    "n-default": ("n", "baseline"),
    "n-sho": ("n", "sho"),
}


def sho_dir(size: str) -> Path:
    return EXP / f"sho-{size}"


def weights_of(name: str) -> Path:
    size, kind = RUNS[name]
    return sho_dir(size) / "train" / kind / "weights" / "best.pt"


def done(name: str, out: Path = EXP) -> bool:
    """A step is finished once its evaluation summary exists (written last)."""
    return (out / "summary" / f"{name}.csv").exists()


def run(cmd: str, log: str | None = None, env: dict | None = None, out: Path = EXP) -> None:
    """Run a shell command from the repo root, stream its output and tee it to ``<out>/logs/<log>.log``."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    full_env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true", **tracking_env(out), **(env or {})}
    with open(out / "logs" / f"{log or 'cmd'}.log", "a", encoding="utf-8") as fh:
        p = subprocess.Popen(shlex.split(cmd), cwd=ROOT, env=full_env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = ""
        for line in p.stdout:
            fh.write(line)
            if "\r" not in line and line.strip() != last:  # skip progress-bar spam in the notebook
                last = line.strip()
                if any(k in line for k in ("all ", "DONE", "Error", "error", "SHO", "best", "epochs completed")):
                    print(line, end="", flush=True)
        if p.wait():
            raise RuntimeError(f"command failed ({p.returncode}): {cmd}\nsee {out / 'logs' / (log or 'cmd')}.log")
    print(f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)


def eval_arg() -> str:
    return " ".join(f"{k}={v}" for k, v in EVAL_SETS.items())


def evaluate(name: str, weights: Path | str, batch: int = 16, env: dict | None = None, out: Path = EXP) -> None:
    """Score a checkpoint on val + test of every evaluation set (skipped if already scored)."""
    if not done(name, out):
        run(f"{PY} scripts/4_eval/eval_sets.py --name {name} --model {weights} --eval {eval_arg()} "
            f"--imgsz {IMGSZ} --batch {batch} --device {DEVICE} --out {out}", log=f"eval-{name}", env=env, out=out)


# ---------------------------------------------------------------- reading results
def summary(names: list[str] | None = None, out: Path = EXP) -> pd.DataFrame:
    files = sorted((out / "summary").glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame()
    if names is not None and len(df):
        df = df[df.model.isin(names)]
        df["model"] = pd.Categorical(df.model, names, ordered=True)
    return df


def per_class(names: list[str] | None = None, out: Path = EXP) -> pd.DataFrame:
    files = sorted((out / "per_class").glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame()
    if len(df):
        df["class"] = df.class_id.map(dict(enumerate(CLASSES)))
        if names is not None:
            df = df[df.model.isin(names)]
    return df


def score_table(df: pd.DataFrame, split: str = "test", metrics=("mAP50", "mAP50-95")) -> pd.DataFrame:
    """Rows = models, columns = (metric, evaluation set)."""
    t = df[df.split == split].pivot_table(index="model", columns="dataset", values=list(metrics), observed=True)
    t = t.reindex(columns=[(m, s) for m in metrics for s in EVAL_SETS if (m, s) in t.columns])
    t = t.rename(columns=EVAL_LABELS, level=1).round(3)
    t.columns = [f"{m} · {s}" for m, s in t.columns]
    return t


def cost(df: pd.DataFrame) -> pd.DataFrame:
    """Params / GFLOPs (at IMGSZ) / size per model, taken from the summary rows."""
    return (df.groupby("model", observed=True)[["params_M", "GFLOPs", "size_MB"]].first()
            .round({"params_M": 3, "GFLOPs": 2, "size_MB": 2}))


def style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
