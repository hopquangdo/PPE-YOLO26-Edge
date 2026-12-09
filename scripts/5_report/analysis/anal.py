"""Per-image error statistics of the baseline and the four compressed models on the pooled test set.

For each model: TP / FP / FN per class and per box-size tercile (by box area), mAP50 and the F1-confidence curve.
Writes buckets.json, stat_<model>.json and f1_<model>.npz to /tmp/anal; fail.py reads them.

One-off analysis for Chapter 6 of the thesis; model paths point to the exp16 runs on the GPU server and outputs go
to /tmp, edit them before reuse.

Output format (stdout; files in /tmp/anal):
    images <count>
    area terciles <q1> <q2>
    DONE <model>          (one per model, after stat_<model>.json and f1_<model>.npz are written)
    ALLDONE
"""

import os, json, glob
import numpy as np
from ultralytics import YOLO

BASE = "dataset/ppe9/"
TEST_DIRS = ["BASELINE/v1/test/images", "BASELINE/v2/test/images", "CLIENT 1/test/images", "CLIENT 2/test/images",
             "CLIENT 3/test/images", "CLIENT 4/test/images"]
E = "runs/exp16-ppe9-sho"
V = "/home/ubuntu/dqh/ViTrashNet/runs/detect/runs/exp16-ppe9-sho"
MODELS = {
    "goc": ("_c2/n-sho.pt", False),
    "A_ft": (E + "/train/n-sho-finetune-p50/weights/best.pt", False),
    "A_qat": (V + "/train/n-sho-qat-p50/weights/best.pt", True),
    "B_ft": (E + "/kdB/n-kdB-finetune-p50/weights/best.pt", False),
    "B_qat": (V + "/kdB/n-kdB-qat-p50/weights/best.pt", True),
}
OUT = "/tmp/anal"
os.makedirs(OUT, exist_ok=True)
CONF = 0.25
IOU_T = 0.5

# ảnh và nhãn của tập kiểm thử
items = []
for d in TEST_DIRS:
    for ip in sorted(glob.glob(BASE + d + "/*")):
        if not ip.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lp = ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        gt = np.zeros((0, 5))
        if os.path.exists(lp):
            rows = [l.split() for l in open(lp).read().splitlines() if l.strip()]
            if rows:
                gt = np.array([[float(x) for x in r[:5]] for r in rows])
        items.append((ip, gt))
print("images", len(items), flush=True)
areas = np.concatenate([g[:, 3] * g[:, 4] for _, g in items if len(g)])
q1, q2 = np.quantile(areas, [1 / 3, 2 / 3])
print("area terciles", q1, q2, flush=True)
json.dump({"q1": float(q1), "q2": float(q2), "n_gt": int(len(areas))}, open(OUT + "/buckets.json", "w"))


def bucket(a):
    return 0 if a < q1 else (1 if a < q2 else 2)


def iou_mat(a, b):
    # a: (n,4) xyxy, b: (m,4) xyxy
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


for key, (path, nofuse) in MODELS.items():
    m = YOLO(path)
    if nofuse:
        m.model.fuse = lambda *a, **k: m.model
    # đường cong F1 theo ngưỡng từ validator
    r = m.val(data=BASE + "ppe-all.yaml", split="test", imgsz=960, batch=8, device=0, plots=False, verbose=False)
    cr = r.box.curves_results
    f1 = np.array(cr[1][1])
    px = np.array(cr[1][0])
    np.savez(OUT + "/f1_%s.npz" % key, px=px, f1=f1)
    # khớp dự đoán với nhãn ở ngưỡng cố định
    tp = np.zeros(9)
    fp = np.zeros(9)
    fn = np.zeros(9)
    gtc = np.zeros(9)
    bt = np.zeros(3)
    bn = np.zeros(3)
    per_img = []
    for ip, gt in items:
        res = m.predict(ip, imgsz=960, conf=CONF, device=0, verbose=False)[0]
        pb = res.boxes.xyxyn.cpu().numpy()
        pc = res.boxes.cls.cpu().numpy().astype(int)
        ps = res.boxes.conf.cpu().numpy()
        order = np.argsort(-ps)
        pb, pc = pb[order], pc[order]
        if len(gt):
            g = gt.copy()
            gxyxy = np.stack([g[:, 1] - g[:, 3] / 2, g[:, 2] - g[:, 4] / 2, g[:, 1] + g[:, 3] / 2, g[:, 2] + g[:, 4] / 2], 1)
            gc = g[:, 0].astype(int)
            ga = g[:, 3] * g[:, 4]
        else:
            gxyxy, gc, ga = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
        matched = np.zeros(len(gc), bool)
        itp = ifp = 0
        if len(pb) and len(gc):
            M = iou_mat(pb, gxyxy)
        else:
            M = np.zeros((len(pb), len(gc)))
        for i in range(len(pb)):
            best, bj = IOU_T, -1
            for j in range(len(gc)):
                if not matched[j] and gc[j] == pc[i] and M[i, j] >= best:
                    best, bj = M[i, j], j
            if bj >= 0:
                matched[bj] = True
                tp[pc[i]] += 1
                itp += 1
            else:
                fp[pc[i]] += 1
                ifp += 1
        for j in range(len(gc)):
            gtc[gc[j]] += 1
            b = bucket(ga[j])
            bn[b] += 1
            if matched[j]:
                bt[b] += 1
            else:
                fn[gc[j]] += 1
        per_img.append({"img": ip, "tp": itp, "fp": ifp, "fn": int((~matched).sum())})
    json.dump({"tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist(), "gt": gtc.tolist(), "b_tp": bt.tolist(),
               "b_n": bn.tolist(), "map50": float(r.box.map50), "per_img": per_img}, open(OUT + "/stat_%s.json" % key, "w"))
    print("DONE", key, flush=True)
print("ALLDONE", flush=True)
