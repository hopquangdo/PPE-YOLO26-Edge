"""Chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh) với cấu hình của đồ án.

Teacher YOLO26s-SHO đóng băng, siêu tham số SHO của YOLO26n, ảnh 960, 100 epoch, dis = 0.14. Với --dis 0 là tinh chỉnh
cùng cấu hình (so sánh công bằng giữa chưng cất và tinh chỉnh).

    python scripts/run/run_distill.py TEACHER.pt STUDENT.pt [--seeds 0 1 2] [--dis 0]

    student = yolo26n.pt                      -> chưng cất YOLO26s -> YOLO26n
    student = <prune>/p50/yolo26_pruned.pt    -> phục hồi model đã prune (tự nhận ra nhờ maskbndict)

Kết quả: PROJECT/kd-<tên student>-s<seed>/weights/best_clean.pt (đã bỏ projector, dùng cho đánh giá, QAT, export).

Đầu ra: hai dòng cho mỗi seed, log chi tiết ở PROJECT/logs/<tên>.log:
    [<ngày giờ>] bắt đầu kd-<tên student>-s<seed> (log: PROJECT/logs/kd-<tên student>-s<seed>.log)
    [<ngày giờ>] xong kd-<tên student>-s<seed> exit=<mã thoát> -> PROJECT/kd-<tên student>-s<seed>/weights/best_clean.pt
"""

from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("teacher", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--dis", type=float, default=None, help="hệ số chưng cất (mặc định của distill.py: 0.14; 0 = tinh chỉnh)")
    p.add_argument("--data", default="dataset/ppe9/ppe-all.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--project", type=Path, default=Path("runs/distill"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    for f in (a.teacher, a.student, Path(a.data)):
        if not f.exists():
            sys.exit(f"không thấy file: {f}")
    (a.project / "logs").mkdir(parents=True, exist_ok=True)
    tag = "ft" if a.dis == 0 else "kd"
    for s in a.seeds:
        name = f"{tag}-{a.student.stem}-s{s}"
        cmd = [sys.executable, str(ROOT / "scripts/2_compress/distill.py"), "--teacher", str(a.teacher), "--student",
               str(a.student), "--data", a.data, "--seed", str(s), "--device", a.device, "--workers", str(a.workers),
               "--project", str(a.project), "--name", name, "--exist-ok"]
        if a.dis is not None:
            cmd += ["--dis", str(a.dis)]
        print(f"[{datetime.datetime.now():%F %T}] bắt đầu {name} (log: {a.project}/logs/{name}.log)")
        with open(a.project / "logs" / f"{name}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[{datetime.datetime.now():%F %T}] xong {name} exit={rc} -> {a.project}/{name}/weights/best_clean.pt")
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
