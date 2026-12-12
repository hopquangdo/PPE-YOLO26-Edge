"""Helpers shared by the notebooks in notebooks/waste."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from ultralytics import YOLO
from ultralytics.utils.prune_utils import build_ignore_bn_set

REPO = str(Path(__file__).resolve().parents[2])  # repo root; scripts are run from here

# ===================== SHARED CONFIG =====================
# --- Paths: Kaggle layout; dataset and earlier notebooks are added as inputs ---
def _find_data_root() -> str:
    """Folder holding waste-3cls.yaml: $WASTE_DATA, else the first match under /kaggle/input."""
    if "WASTE_DATA" in os.environ:
        return os.environ["WASTE_DATA"]
    if os.path.exists("/tmp/waste/.copied"):
        return "/tmp/waste"
    # Packed dataset (dataset waste-edgeai-cib-tar): one big file reads fast from the input mount, unlike 47k small ones
    tars = [p for d in range(1, 6) for p in glob.glob("/kaggle/input" + "/*" * d + "/waste_data.bin")]
    if tars:
        t = time.time()
        subprocess.run(["tar", "-xf", tars[0], "-C", "/tmp"], check=True)  # holds the folder waste/
        open("/tmp/waste/.copied", "w").close()
        print(f"dataset extracted from {tars[0]} to /tmp/waste in {time.time() - t:.0f} s")
        return "/tmp/waste"
    hits = []
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):  # mounts may be symlinks
        if root.count(os.sep) - "/kaggle/input".count(os.sep) >= 5:
            dirs[:] = []  # yaml sits near the top; skip image folders
        if "waste-3cls.yaml" in files:
            hits.append(root)
    if hits:
        return min(hits, key=len)
    try:  # dataset not added as input: download it (the notebook owner can read the private dataset)
        import kagglehub

        root = kagglehub.dataset_download(DATASET)
        print(f"dataset {DATASET} not attached, downloaded to {root}")
        return f"{root}/waste"
    except Exception as e:  # no kagglehub / no access: the check below reports it
        print(f"kagglehub download of {DATASET} failed: {e}")
        return "/kaggle/input/waste-edgeai-cib/waste"


DATASET = "hopquangdo/waste-edgeai-cib"  # Kaggle dataset, used when it is not attached as input


DATA_ROOT = _find_data_root()  # folder with waste-3cls.yaml
INPUT     = os.environ.get("WASTE_INPUT", "/kaggle/input")  # outputs of earlier notebooks
WORK_DIR  = os.environ.get("WASTE_WORK", "/kaggle/working")  # outputs of the running notebook

# --- General ---
IMGSZ       = 640
WORKERS     = 2  # per GPU; Kaggle has 4 CPUs, 4 workers x 2 ranks froze at an epoch end twice (waste-02-base)
N_GPU       = max(torch.cuda.device_count(), 1)
DEVICE      = ",".join(map(str, range(N_GPU)))  # "0,1" on T4 x2: Ultralytics trains with DDP over both GPUs
SEED        = 0
RUNS = f"{WORK_DIR}/waste"

# --- Checkpoints passed between notebooks ---
def _nb_input(slug: str) -> str:
    """Folder of an earlier notebook's output: /kaggle/input/<slug> or the newer /kaggle/input/notebooks/<user>/<slug>."""
    for d in (f"{INPUT}/{slug}", *sorted(glob.glob(f"{INPUT}/notebooks/*/{slug}")), *sorted(glob.glob(f"{INPUT}/*/*/{slug}"))):
        if os.path.isdir(d):
            return d
    return f"{INPUT}/{slug}"  # missing: need() reports it when the notebook asks for it


# Prune ratio: chosen by the 10-80% sweep in 03 and saved to prune/selected.json; later notebooks read it from 03's output.
# 0.30 is only a placeholder used inside 03 before the sweep has run.
def _selected_ratio(default: float = 0.30) -> float:
    for f in (f"{WORK_DIR}/waste/prune/selected.json", f"{_nb_input('waste-03-sparsity-prune')}/waste/prune/selected.json"):
        if os.path.exists(f):
            return float(json.load(open(f))["ratio"])
    return default


PRUNE_RATIO = _selected_ratio()
P = int(round(PRUNE_RATIO * 100))

SHO_YAML    = f"{_nb_input('waste-01-sho')}/waste/sho/best.yaml"
BASE_CKPT   = f"{_nb_input('waste-02-base')}/waste/base/weights/best.pt"
TEACHER_CKPT = f"{_nb_input('waste-02s-teacher')}/waste/teacher_s/weights/best.pt"  # YOLO26s, teacher of 04b
PRUNED_CKPT = f"{_nb_input('waste-03-sparsity-prune')}/waste/prune/p{P}/yolo26_pruned.pt"
FT_CKPT     = f"{_nb_input('waste-04a-finetune')}/waste/finetune_p{P}/weights/best.pt"
KD_CKPT     = f"{_nb_input('waste-04b-distill')}/waste/distill_p{P}/weights/best_clean.pt"
QAT_BASE_CKPT = f"{_nb_input('waste-05-qat-export')}/waste/qat_base/weights/tied.pt"  # unpruned model, QAT only
QAT_FT_CKPT = f"{_nb_input('waste-05-qat-export')}/waste/qat_finetune_p{P}/weights/tied.pt"  # scales tied as in the engine
QAT_KD_CKPT = f"{_nb_input('waste-05-qat-export')}/waste/qat_distill_p{P}/weights/tied.pt"


# ---------------------------------------------------------------- running steps
def sh(cmd: str, env: dict | None = None) -> None:
    """Run a repo script with live output; stop on failure."""
    print("$", cmd)
    p = subprocess.run(cmd, shell=True, cwd=REPO, env={**os.environ, **(env or {})})
    assert p.returncode == 0, f"failed, exit {p.returncode}"


def wait_all(procs, every: int = 60) -> None:
    """Wait for (name, log_path, Popen) jobs started in parallel; print each log's last line every minute."""
    while any(p.poll() is None for *_, p in procs):
        time.sleep(every)
        for name, log, p in procs:
            if p.poll() is None:
                tail = open(log, errors="ignore").read()[-400:].replace("\r", "\n").strip().split("\n")
                print(f"  [{name}] {tail[-1][:150] if tail else ''}", flush=True)
    for name, log, p in procs:
        assert p.wait() == 0, f"{name} failed, exit {p.returncode}; see {log}"


class Watchdog:
    """Stop a frozen DDP run: if run_dir/results.csv has not changed for `minutes`, print every Python stack with py-spy,
    then kill the training processes so train() returns and the output written so far is kept.

    with Watchdog(run_dir):
        YOLO(...).train(...)
    """

    def __init__(self, run_dir: str, minutes: float = 25):
        self.csv, self.limit, self.fired = Path(run_dir) / "results.csv", minutes * 60, False

    def _children(self) -> list[int]:
        out = subprocess.run(f"pgrep -P {os.getpid()} -f . ; pgrep -f 'torch.distributed.run|_temp_|ddp'", shell=True,
                             capture_output=True, text=True).stdout.split()
        return sorted({int(p) for p in out if p.isdigit() and int(p) != os.getpid()})

    def _run(self):
        import threading
        t0 = time.time()
        while not self._stop.wait(60):
            last = self.csv.stat().st_mtime if self.csv.exists() else t0
            if time.time() - max(last, t0) < self.limit:
                continue
            self.fired = True
            print(f"\n[watchdog] no new epoch for {self.limit / 60:.0f} min: stacks of the training processes", flush=True)
            for pid in self._children():
                subprocess.run(f"py-spy dump --pid {pid}", shell=True)
            subprocess.run("nvidia-smi; df -h /dev/shm; free -g", shell=True)
            for pid in self._children():
                subprocess.run(f"kill -9 {pid}", shell=True)
            return

    def __enter__(self):
        import threading
        subprocess.run("pip install -q py-spy", shell=True)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.fired:
            print("[watchdog] training was killed after a freeze; resume from weights/last.pt", flush=True)
            return True  # swallow the error from the killed run so later cells still run
        return False


def finished(run_dir: str) -> bool:
    """An Ultralytics run is done when last.pt has epoch == -1."""
    w = Path(run_dir) / "weights"
    if (w / "last.pt").exists():
        return torch.load(w / "last.pt", map_location="cpu", weights_only=False).get("epoch", -1) == -1
    return (w / "best.pt").exists()


def need(path: str) -> str:
    """Stop early with a clear message if an input checkpoint is missing."""
    if os.path.exists(path):
        return path
    # Kaggle may mount an output one folder deeper or shallower: look for the same waste/... tail anywhere in INPUT
    tail = path[path.index("/waste/") + 1:] if "/waste/" in path else os.path.basename(path)
    # notebook outputs first: a dataset holding the same tail (e.g. a resume checkpoint) is not the final model
    hits = sorted(glob.glob(f"{INPUT}/**/{tail}", recursive=True), key=lambda h: ("/notebooks/" not in h, h))
    if hits:
        print(f"{path} missing, using {hits[0]}")
        return hits[0]
    print("files under input:", *sorted(glob.glob(f"{INPUT}/**/*.pt", recursive=True))[:40], sep="\n  ")
    raise AssertionError(f"{path} not found; add the previous notebook's output as input")


# ---------------------------------------------------------------- data
def prepare_data(data_root: str, work_dir: str) -> tuple[str, dict]:
    """Write data.yaml into work_dir pointing at data_root, since the dataset folder may be read-only.

    A dataset under /kaggle/input is first copied to local disk (/tmp, not saved as output): the input mount is slow to
    read file by file and read-only, so Ultralytics could not write its labels.cache and would rescan every image at
    every training run (each SHO candidate, each DDP rank).
    """
    if data_root.startswith("/kaggle/input"):
        import shutil

        local = "/tmp/waste"
        if not os.path.exists(f"{local}/.copied"):
            t = time.time()
            # The mount is slow per file, not per byte: copy many files at once (serial copytree took ~28 min)
            from concurrent.futures import ThreadPoolExecutor

            pairs = []
            for root, _, files in os.walk(data_root, followlinks=True):
                dst = os.path.join(local, os.path.relpath(root, data_root))
                os.makedirs(dst, exist_ok=True)
                pairs += [(os.path.join(root, f), os.path.join(dst, f)) for f in files]
            with ThreadPoolExecutor(64) as ex:
                list(ex.map(lambda p: shutil.copyfile(*p), pairs))
            open(f"{local}/.copied", "w").close()
            print(f"dataset copied to {local} in {time.time() - t:.0f} s")
        data_root = local
    d = yaml.safe_load(open(f"{data_root}/waste-3cls.yaml", encoding="utf-8"))
    d["path"] = data_root
    os.makedirs(work_dir, exist_ok=True)
    out = f"{work_dir}/data.yaml"
    yaml.safe_dump(d, open(out, "w"), allow_unicode=True, sort_keys=False)
    return out, d


def count_split(data_cfg: dict, split: str) -> tuple[int, int]:
    """Number of images and boxes of one split."""
    n_img = n_box = 0
    for folder in data_cfg[split]:
        root = f"{data_cfg['path']}/{folder}"
        n_img += len(glob.glob(f"{root}/*"))
        n_box += sum(sum(1 for line in open(f) if line.strip())
                     for f in glob.glob(f"{root.replace('/images', '/labels')}/*.txt"))
    return n_img, n_box


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def label_table(data_cfg: dict):
    """One row per image and one per box of every split.

    Returns (images, boxes): images has split, source, image, n_boxes, has_label;
    boxes has split, source, image, cls, x, y, w, h (normalized) and bad (coords outside [0, 1]).
    source is the top folder (internet) or field/<class>.
    """
    import pandas as pd

    imgs, boxes = [], []
    for split in ("train", "val", "test"):
        for folder in data_cfg[split]:
            parts = folder.split("/")
            source = "/".join(parts[:2]) if parts[0] == "field" else parts[0]
            root = f"{data_cfg['path']}/{folder}"
            for f in sorted(glob.glob(f"{root}/*")):
                if not f.lower().endswith(IMG_EXT):
                    continue
                stem = os.path.splitext(os.path.basename(f))[0]
                lbl = f"{root.replace('/images', '/labels')}/{stem}.txt"
                rows = []
                if os.path.exists(lbl):
                    for line in open(lbl):
                        v = line.split()
                        if len(v) >= 5:
                            rows.append([int(v[0])] + [float(t) for t in v[1:5]])
                imgs.append(dict(split=split, source=source, image=f, n_boxes=len(rows), has_label=os.path.exists(lbl)))
                for c, x, y, w, h in rows:
                    bad = not (0 <= x - w / 2 + 1e-6 and x + w / 2 <= 1 + 1e-6 and 0 <= y - h / 2 + 1e-6 and y + h / 2 <= 1 + 1e-6)
                    boxes.append(dict(split=split, source=source, image=f, cls=c, x=x, y=y, w=w, h=h, bad=bad))
    return pd.DataFrame(imgs), pd.DataFrame(boxes)


def draw_boxes(image_path: str, boxes, names, ax) -> None:
    """Show one image with its YOLO boxes on a matplotlib axis."""
    from PIL import Image

    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    ax.imshow(im)
    for b in boxes.itertuples():
        x0, y0 = (b.x - b.w / 2) * W, (b.y - b.h / 2) * H
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (x0, y0), b.w * W, b.h * H, fill=False, lw=2, color=f"C{b.cls}"))
        ax.text(x0, y0, names[b.cls], color="white", fontsize=7, bbox=dict(facecolor=f"C{b.cls}", pad=1, lw=0))
    ax.axis("off")


# ---------------------------------------------------------------- sparsity
def bn_gammas(ckpt: str) -> np.ndarray:
    """|γ| of every prunable BatchNorm channel of a checkpoint."""
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = (c.get("ema") or c["model"]).float()  # epochN.pt with SR_EMA=1 keeps the weights under "ema"
    ign = build_ignore_bn_set(m)
    return torch.cat([b.weight.detach().abs().flatten() for n, b in m.named_modules()
                      if isinstance(b, nn.BatchNorm2d) and n not in ign]).numpy()


def n_params(ckpt: str) -> float:
    """Parameter count of a checkpoint, in millions."""
    return sum(p.numel() for p in torch.load(ckpt, map_location="cpu", weights_only=False)["model"].parameters()) / 1e6


# ---------------------------------------------------------------- evaluation
def sho_hyp(path: str) -> dict:
    """SHO hyperparameters from 01, with the bias warmup off (0.1 with AdamW collapses mAP in epoch 1)."""
    hyp = yaml.safe_load(open(path))["hyperparameters"]
    hyp["warmup_bias_lr"] = 0.0
    return hyp


def load_model(path: str, qat: bool = False) -> YOLO:
    """Load a checkpoint.

    QAT models: the quantized forwards of Split/Concat/Add/Upsample live on the classes, not in the checkpoint, so they
    are restored first (otherwise only the convs are quantized); fusing is disabled, as it drops the fake quantizers.
    """
    if not qat:
        return YOLO(path)
    from pytorch_quantization import quant_modules
    from ultralytics.qat.nvidia_tensorrt.quant_ops_pruned_yolo26 import quant_module_change_pruned_yolo26

    quant_modules.initialize()
    try:
        m = YOLO(path)
    finally:
        quant_modules.deactivate()  # keep later FP32 loads free of quantizers
    quant_module_change_pruned_yolo26(m.model)
    m.model.fuse = lambda *a, **k: m.model
    return m


def curves(r):
    """Confidence grid and per-class P, R, F1 curves of a validation result."""
    b = r.box
    return (np.asarray(b.px), np.asarray(b.p_curve), np.asarray(b.r_curve), np.asarray(b.f1_curve),
            [r.names[int(c)] for c in b.ap_class_index])


def at_conf(px, Pc, Rc, Fc, conf: float) -> tuple[float, float, float]:
    """Mean P, R, F1 over classes at one confidence threshold."""
    i = int(np.abs(px - conf).argmin())
    return float(Pc[:, i].mean()), float(Rc[:, i].mean()), float(Fc[:, i].mean())


def bench(model: YOLO, imgsz: int, warmup: int = 20, runs: int = 200) -> tuple[float, float]:
    """Median and p95 GPU latency in ms, batch 1, PyTorch."""
    net = model.model.cuda().eval()
    x = torch.zeros(1, 3, imgsz, imgsz, device="cuda")
    ts = []
    with torch.no_grad():
        for i in range(warmup + runs):
            torch.cuda.synchronize()
            t = time.perf_counter()
            net(x)
            torch.cuda.synchronize()
            if i >= warmup:
                ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


# ===================== DATA =====================
os.makedirs(f"{RUNS}/eval", exist_ok=True)
if not os.path.exists(f"{DATA_ROOT}/waste-3cls.yaml"):
    _seen = subprocess.run("find -L /kaggle/input -maxdepth 4 | head -40", shell=True, capture_output=True, text=True).stdout
    raise FileNotFoundError(f"waste-3cls.yaml not found (DATA_ROOT={DATA_ROOT}); add the dataset as input "
                            f"or set WASTE_DATA. /kaggle/input holds:\n{_seen}")
DATA, DATA_CFG = prepare_data(DATA_ROOT, WORK_DIR)
