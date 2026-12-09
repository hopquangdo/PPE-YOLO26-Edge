"""Picks test images where the compressed models err most against the baseline and renders them side by side.

Reads /tmp/anal/stat_<model>.json from anal.py and writes the ground truth and each model's detections to /tmp/fail.

One-off analysis for Chapter 6 of the thesis; model paths point to the exp16 runs on the GPU server and outputs go
to /tmp, edit them before reuse.

Output format: "IMG <index> <image path>" per rendered image in /tmp/fail, then ALLDONE.
"""

import os, json
import numpy as np
import cv2
from ultralytics import YOLO

E = "runs/exp16-ppe9-sho"
V = "/home/ubuntu/dqh/ViTrashNet/runs/detect/runs/exp16-ppe9-sho"
MODELS = {
    "goc": ("_c2/n-sho.pt", False),
    "A_ft": (E + "/train/n-sho-finetune-p50/weights/best.pt", False),
    "A_qat": (V + "/train/n-sho-qat-p50/weights/best.pt", True),
    "B_ft": (E + "/kdB/n-kdB-finetune-p50/weights/best.pt", False),
    "B_qat": (V + "/kdB/n-kdB-qat-p50/weights/best.pt", True),
}
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "boots", "no_boots"]
S = {k: {d["img"]: d for d in json.load(open("/tmp/anal/stat_%s.json" % k))["per_img"]} for k in MODELS}
cand = []
for ip, d in S["goc"].items():
    if len(ip) > 180:
        continue
    gt = d["tp"] + d["fn"]
    if gt < 3 or gt > 14:
        continue
    eg = d["fp"] + d["fn"]
    score = (S["A_qat"][ip]["fp"] + S["A_qat"][ip]["fn"] - eg) + (S["B_qat"][ip]["fp"] + S["B_qat"][ip]["fn"] - eg)
    cand.append((score, ip))
cand.sort(reverse=True)
sel = [ip for _, ip in cand[:10]]
os.makedirs("/tmp/fail", exist_ok=True)
models = {}
for k, (p, nf) in MODELS.items():
    m = YOLO(p)
    if nf:
        m.model.fuse = lambda *a, **kw: m.model
    models[k] = m
for n, ip in enumerate(sel):
    img = cv2.imread(ip)
    h, w = img.shape[:2]
    lp = ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    g = img.copy()
    for l in open(lp).read().splitlines():
        if not l.strip():
            continue
        c, cx, cy, bw, bh = l.split()[:5]
        c = int(c)
        x1, y1, x2, y2 = [int(v) for v in ((float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h, (float(cx) + float(bw) / 2) * w, (float(cy) + float(bh) / 2) * h)]
        cv2.rectangle(g, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(g, NAMES[c], (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0), 1)
    cv2.imwrite("/tmp/fail/%d_gt.jpg" % n, cv2.resize(g, (480, 360)))
    for k, m in models.items():
        r = m.predict(ip, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        cv2.imwrite("/tmp/fail/%d_%s.jpg" % (n, k), cv2.resize(r.plot(line_width=2, font_size=10), (480, 360)))
    print("IMG", n, ip, flush=True)
print("ALLDONE")
