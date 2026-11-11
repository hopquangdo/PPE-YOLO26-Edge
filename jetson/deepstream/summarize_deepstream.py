"""Gộp tệp jsonl của run_deepstream.sh: trung vị các lần chạy theo (mô hình, số camera), in bảng Markdown.

    python3 summarize_deepstream.py ds_run.jsonl
"""
import json
import statistics
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.startswith("{")]
groups = defaultdict(list)
for r in rows:
    groups[(r["model"], r["cameras"])].append(r)
med = lambda xs: statistics.median([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
models = list(dict.fromkeys(r["model"] for r in rows))
cams = sorted({r["cameras"] for r in rows})
print("| Mô hình | Số camera | FPS mỗi camera | FPS tổng | Trung vị (ms) | p95 (ms) | Đối tượng/khung | Lõi CPU | Số lần |")
print("|---|---|---|---|---|---|---|---|---|")
for m in models:
    for n in cams:
        g = groups.get((m, n))
        if not g:
            continue
        f = lambda k, d=2: (lambda v: "—" if v is None else f"{v:.{d}f}")(med([x[k] for x in g]))
        print(f"| {m} | {n} | {f('fps_per_camera', 1)} | {f('fps_total', 1)} | {f('latency_median_ms', 1)} | {f('latency_p95_ms', 1)} | {f('objects_per_frame')} | {f('cpu_cores')} | {len(g)} |")
