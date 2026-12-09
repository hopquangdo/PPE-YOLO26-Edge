"""One benchmark run of the DeepStream pipeline: N cameras of one file at a given source rate, for some seconds.

    python3 ds_bench.py ENGINE CAMERAS SECONDS [SOURCE_FPS]

SOURCE_FPS 0 (default) lets the file play as fast as the pipeline allows (saturation); a positive value paces every camera
at that rate (like a live camera). Prints one JSON line: frames and fps per camera, latency of a detection to the
handler (time since the frame left the muxer is not measurable here, so the latency is the gap between a camera's
consecutive frames, p95), and the GPU / CPU use sampled during the run.

Output format:
    RESULT {"engine": ..., "native_fps": ..., "drop_interval": ..., "cameras": N, "source_fps": ..., "seconds": ...,
            "fps_per_camera": {...}, "fps_total": ..., "detections": ..., "gap_p50_ms": ..., "gap_p95_ms": ...,
            "gap_p99_ms": ..., "gpu_util_mean": ..., "gpu_util_max": ..., "gpu_mem_mib_max": ...,
            "python_cpu_pct_of_core": ...}
"""
import collections
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/srv/edge/src")
sys.path.insert(0, "/srv/edge_link/src")

from edge.bootstrap.config import CameraSource, DeepStreamConfig  # noqa: E402
from edge.infrastructure.deepstream.pipeline import DeepStreamStream  # noqa: E402

engine, cameras, seconds = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
rate = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
video = os.environ.get("VIDEO", "/data/sample.mp4")
warm = float(os.environ.get("WARM", "5"))

import cv2  # noqa: E402

native = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30.0
cams = tuple(CameraSource(i + 1, "file://" + video) for i in range(cameras))
cfg = DeepStreamConfig(
    cameras=cams, engine_path=Path(engine),
    class_names=("person", "helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "boots", "no_boots"),
    work_dir=Path("/tmp/ds_work"), mux_timeout_us=int(1e6 / rate) if rate else 66667,
    mux_width=960, mux_height=540, sync=rate > 0, drop_frame_interval=max(1, round(native / rate)) if rate else 0,
)
stream = DeepStreamStream(cfg)

began = time.time()
counts, last, gaps = collections.Counter(), {}, collections.defaultdict(list)
detections = [0]
measuring = [False]


def handler(camera_id, ts, w, h, dets, get_image):
    now = time.time()
    if measuring[0]:
        counts[camera_id] += 1
        detections[0] += len(dets)
        if camera_id in last:
            gaps[camera_id].append(now - last[camera_id])
    last[camera_id] = now


gpu, cpu = [], []


def sampler():
    while not stop.is_set():
        if measuring[0]:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.split(",")
                gpu.append((float(out[0]), float(out[1])))
            except Exception:
                pass
            try:
                with open("/proc/self/stat") as f:
                    parts = f.read().split(")")[-1].split()
                cpu.append((time.time(), int(parts[11]) + int(parts[12])))
            except Exception:
                pass
        time.sleep(1.0)


stop = threading.Event()
threading.Thread(target=sampler, daemon=True).start()


def begin_measure():
    measuring[0] = True


threading.Timer(warm, begin_measure).start()
threading.Timer(warm + seconds, stop.set).start()
stream.run(handler, stop)
took = seconds
per = {c: round(counts[c] / took, 1) for c in sorted(counts)}
all_gaps = [g for v in gaps.values() for g in v]
all_gaps.sort()
p = lambda q: round(all_gaps[min(len(all_gaps) - 1, int(q * len(all_gaps)))] * 1000, 1) if all_gaps else None
ticks = os.sysconf("SC_CLK_TCK")
cpu_pct = None
if len(cpu) > 1:
    cpu_pct = round(100 * (cpu[-1][1] - cpu[0][1]) / ticks / (cpu[-1][0] - cpu[0][0]), 1)  # of one core
print("RESULT " + json.dumps({
    "engine": Path(engine).name, "native_fps": native, "drop_interval": cfg.drop_frame_interval, "cameras": cameras, "source_fps": rate, "seconds": took,
    "fps_per_camera": per, "fps_total": round(sum(counts.values()) / took, 1), "detections": detections[0],
    "gap_p50_ms": p(0.5), "gap_p95_ms": p(0.95), "gap_p99_ms": p(0.99),
    "gpu_util_mean": round(statistics.mean(g[0] for g in gpu), 1) if gpu else None,
    "gpu_util_max": max((g[0] for g in gpu), default=None),
    "gpu_mem_mib_max": max((g[1] for g in gpu), default=None), "python_cpu_pct_of_core": cpu_pct,
}))
