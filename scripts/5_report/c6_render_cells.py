"""Renders the detections of the baseline and the four compressed models on two chosen test images.

Writes /tmp/qual/<image>_<model>.jpg (480x360) for the qualitative comparison figure.

One-off analysis for Chapter 6 of the thesis; model paths point to the exp16 runs on the GPU server and outputs go
to /tmp, edit them before reuse.

Output format: "DONE <model>" per model after its /tmp/qual/<image>_<model>.jpg files are written, then ALLDONE.
"""

import os
import cv2
from ultralytics import YOLO

E = "runs/exp16-ppe9-sho"
V = "/home/ubuntu/dqh/ViTrashNet/runs/detect/runs/exp16-ppe9-sho"
MODELS = [
    ("goc", "_c2/n-sho.pt", False),
    ("A_ft", E + "/train/n-sho-finetune-p50/weights/best.pt", False),
    ("A_qat", V + "/train/n-sho-qat-p50/weights/best.pt", True),
    ("B_ft", E + "/kdB/n-kdB-finetune-p50/weights/best.pt", False),
    ("B_qat", V + "/kdB/n-kdB-qat-p50/weights/best.pt", True),
]
IMGS = [
    "dataset/ppe9/BASELINE/v1/test/images/dhh__img_000526.jpg",
    "dataset/ppe9/CLIENT 3/test/images/portrait-of-a-beautiful-architect-at-the-construction-site_jpg.rf.f47b1cd14aae586a0577d518b38fd964.jpg",
]
os.makedirs("/tmp/qual", exist_ok=True)
for k, p, nf in MODELS:
    m = YOLO(p)
    if nf:
        m.model.fuse = lambda *a, _m=m, **kw: _m.model
    for i, ip in enumerate(IMGS):
        r = m.predict(ip, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        cv2.imwrite("/tmp/qual/%d_%s.jpg" % (i, k), cv2.resize(r.plot(line_width=2, font_size=10), (480, 360)))
    print("DONE", k, flush=True)
print("ALLDONE")
