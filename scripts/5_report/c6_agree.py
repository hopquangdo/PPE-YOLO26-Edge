"""Agreement between the baseline's detections and each compressed model's on every test image.

Boxes are matched one-to-one by class and IoU >= 0.5; per image it gives the Dice of the two box sets and the mean IoU of
the matched pairs. Writes /tmp/agree.json.

One-off analysis for Chapter 6 of the thesis; model paths point to the exp16 runs on the GPU server and outputs go
to /tmp, edit them before reuse.

Output format: "DONE <model>" per compressed model, then "ALLDONE <number of images>" once /tmp/agree.json
is written.
"""

import os, glob, json
import numpy as np
from ultralytics import YOLO

BASE = "dataset/ppe9/"
TEST_DIRS = ["BASELINE/v1/test/images", "BASELINE/v2/test/images", "CLIENT 1/test/images", "CLIENT 2/test/images",
             "CLIENT 3/test/images", "CLIENT 4/test/images"]
E = "runs/exp16-ppe9-sho"
V = "/home/ubuntu/dqh/ViTrashNet/runs/detect/runs/exp16-ppe9-sho"
MODELS = [
    ("goc", "_c2/n-sho.pt", False),
    ("A_ft", E + "/train/n-sho-finetune-p50/weights/best.pt", False),
    ("A_qat", V + "/train/n-sho-qat-p50/weights/best.pt", True),
    ("B_ft", E + "/kdB/n-kdB-finetune-p50/weights/best.pt", False),
    ("B_qat", V + "/kdB/n-kdB-qat-p50/weights/best.pt", True),
]
imgs = []
for d in TEST_DIRS:
    for ip in sorted(glob.glob(BASE + d + "/*")):
        if ip.lower().endswith((".jpg", ".jpeg", ".png")) and len(ip) < 190:
            imgs.append(ip)
P = {k: {} for k, _, _ in MODELS}
for k, p, nf in MODELS:
    m = YOLO(p)
    if nf:
        m.model.fuse = lambda *a, _m=m, **kw: _m.model
    for ip in imgs:
        r = m.predict(ip, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        P[k][ip] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
    print("DONE", k, flush=True)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def agree(A, B):
    (ba, ca), (bb, cb) = A, B
    if len(ba) == 0 and len(bb) == 0:
        return 1.0, 1.0
    if len(ba) == 0 or len(bb) == 0:
        return 0.0, 0.0
    M = iou(ba, bb)
    used = set()
    n, s = 0, 0.0
    for i in range(len(ba)):
        best, bj = 0.5, -1
        for j in range(len(bb)):
            if j not in used and ca[i] == cb[j] and M[i, j] >= best:
                best, bj = M[i, j], j
        if bj >= 0:
            used.add(bj)
            n += 1
            s += best
    dice = 2 * n / (len(ba) + len(bb))
    return dice, (s / n if n else 0.0)


out = []
for ip in imgs:
    g = P["goc"][ip]
    row = {"img": ip, "n_goc": int(len(g[0]))}
    for k in ("A_ft", "A_qat", "B_ft", "B_qat"):
        d, mi = agree(g, P[k][ip])
        row[k] = [round(d, 3), round(mi, 3)]
    out.append(row)
json.dump(out, open("/tmp/agree.json", "w"))
print("ALLDONE", len(out), flush=True)
