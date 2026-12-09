"""PR curve, confusion matrix and per-class AP50 of the two QAT models (test split, no fuse so the quantizers stay).

Writes /tmp/c6fig/<model>.npz next to the output of c6fig.py.

One-off analysis for Chapter 6 of the thesis; model paths point to the exp16 runs on the GPU server and outputs go
to /tmp, edit them before reuse.

Output format: "DONE <model> <test mAP50>" per model after /tmp/c6fig/<model>.npz is written, then ALLDONE.
"""

import os
import numpy as np
from ultralytics import YOLO

V = "/home/ubuntu/dqh/ViTrashNet/runs/detect/runs/exp16-ppe9-sho"
M = {"A_qat": V + "/train/n-sho-qat-p50/weights/best.pt", "B_qat": V + "/kdB/n-kdB-qat-p50/weights/best.pt"}
os.makedirs("/tmp/c6fig", exist_ok=True)
for k, p in M.items():
    m = YOLO(p)
    m.model.fuse = lambda *a, **kw: m.model
    r = m.val(data="dataset/ppe9/ppe-all.yaml", split="test", imgsz=960, batch=8, device=0, plots=True,
              project="/tmp/c6fig/val", name=k, exist_ok=True, verbose=False)
    cr = r.box.curves_results[0]
    np.savez("/tmp/c6fig/%s.npz" % k, px=np.array(cr[0]), py=np.array(cr[1]), cm=np.array(r.confusion_matrix.matrix),
             ap50=np.array(r.box.ap50), map50=np.array([r.box.map50]), cls=np.array(r.box.ap_class_index))
    print("DONE", k, r.box.map50, flush=True)
print("ALLDONE")
