import sys, os
import numpy as np
from ultralytics import YOLO

E = "runs/exp16-ppe9-sho"
M = {
    "goc": "_c2/n-sho.pt",
    "A": E + "/train/n-sho-finetune-p50/weights/best.pt",
    "B": E + "/kdB/n-kdB-finetune-p50/weights/best.pt",
}
os.makedirs("/tmp/c6fig", exist_ok=True)
for k, p in M.items():
    m = YOLO(p)
    r = m.val(data="dataset/ppe9/ppe-all.yaml", split="test", imgsz=960, batch=8, device=0, plots=True,
              project="/tmp/c6fig/val", name=k, exist_ok=True, verbose=False)
    cr = r.box.curves_results[0]
    np.savez("/tmp/c6fig/%s.npz" % k, px=np.array(cr[0]), py=np.array(cr[1]), cm=np.array(r.confusion_matrix.matrix),
             ap50=np.array(r.box.ap50), map50=np.array([r.box.map50]), cls=np.array(r.box.ap_class_index))
    print("DONE", k, r.box.map50, flush=True)
print("ALLDONE")
