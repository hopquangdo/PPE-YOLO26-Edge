"""Đo pipeline DeepStream của Edge: FPS mỗi camera và độ trễ theo số camera.

Chạy đúng lớp DeepStreamStream của dịch vụ edge (nvurisrcbin x N -> nvstreammux -> nvinfer -> nvtracker -> hai probe Python),
không dựng pipeline riêng. Mỗi camera là một bản của cùng một tệp video, phát vòng lặp không chờ nhịp (sync=False), nên số đo
là thông lượng tối đa của pipeline với N camera.

Độ trễ của một khung là thời gian từ lúc lô chứa nó rời nvstreammux đến lúc probe sau nvtracker nhận kết quả: gồm chuyển đổi
màu, nvinfer, bộ theo vết và hai probe Python. Thời gian giải mã và chờ ghép lô ở nvstreammux không nằm trong số này.

Chạy trong container DeepStream có gói edge (edge-ds:dev):
    python3 bench_deepstream.py --engine X.engine --cameras 4 --video sample.mp4 --out r.json
"""
import argparse
import json
import os
import statistics
import tempfile
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from edge.bootstrap.config.deepstream import CameraSource, DeepStreamConfig  # noqa: E402
from edge.infrastructure.deepstream.pipeline import DeepStreamStream  # noqa: E402


class TimedStream(DeepStreamStream):
    """DeepStreamStream cộng một probe đóng dấu thời gian khi lô rời nvstreammux."""

    def __init__(self, config):
        super().__init__(config)
        self.t_in: dict[tuple[int, int], float] = {}

    def _build(self, gst):
        pipeline, infer, last = super()._build(gst)
        pipeline.get_by_name("mux").get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, self._stamp)
        return pipeline, infer, last

    def _stamp(self, _pad, info):
        buffer = info.get_buffer()
        if buffer is not None:
            now = time.perf_counter()
            for _batch, frame in self._frames(buffer):
                self.t_in[(frame.source_id, round(frame.buf_pts))] = now
        return Gst.PadProbeReturn.OK


def measure(args) -> dict:
    uri = Path(args.video).resolve().as_uri()
    cameras = tuple(CameraSource(camera_id=i, uri=uri) for i in range(args.cameras))
    cfg = DeepStreamConfig(
        cameras=cameras, engine_path=Path(args.engine), class_names=tuple(f"c{i}" for i in range(args.classes)),
        precision=args.precision, net_size=args.imgsz, conf=args.conf, tracking=not args.no_tracking,
        unified_memory=not args.no_unified_memory, work_dir=Path(tempfile.mkdtemp(prefix="dsbench_")), sync=False,
    )
    stream = TimedStream(cfg)
    stop = threading.Event()
    lock = threading.Lock()
    state = {"first": None, "frames": [0] * args.cameras, "objects": 0, "lat": [], "t0": None, "cpu0": None, "t1": None, "cpu1": None}

    def handler(camera_id, pts, _w, _h, detections, _picture):
        now = time.perf_counter()
        sent = stream.t_in.pop((camera_id, round(pts * 1e9)), None)
        with lock:
            if state["first"] is None:
                state["first"] = now
            if now - state["first"] < args.warmup:
                return
            if state["t0"] is None:
                state["t0"], state["cpu0"] = now, sum(os.times()[:2])
            state["frames"][camera_id] += 1
            state["objects"] += len(detections)
            if sent is not None:
                state["lat"].append((now - sent) * 1000)
            state["t1"], state["cpu1"] = now, sum(os.times()[:2])

    def timer():
        while not stop.is_set():
            time.sleep(0.5)
            with lock:
                done = state["t0"] is not None and time.perf_counter() - state["t0"] >= args.seconds
            if done:
                stop.set()
        # no frame ever came: give up after a generous wait
    threading.Thread(target=timer, daemon=True).start()
    threading.Timer(args.timeout, stop.set).start()
    stream.run(handler, stop)

    span = (state["t1"] - state["t0"]) if state["t0"] and state["t1"] else 0.0
    frames = state["frames"]
    lat = sorted(state["lat"])
    pick = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None
    return {
        "engine": Path(args.engine).name, "cameras": args.cameras, "tracking": not args.no_tracking, "seconds": round(span, 2),
        "frames_total": sum(frames), "fps_per_camera": round(statistics.mean(frames) / span, 2) if span else None,
        "fps_min_camera": round(min(frames) / span, 2) if span else None,
        "fps_total": round(sum(frames) / span, 2) if span else None,
        "latency_median_ms": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_ms": round(pick(0.95), 2) if lat else None,
        "objects_per_frame": round(state["objects"] / max(1, sum(frames)), 2),
        "cpu_cores": round((state["cpu1"] - state["cpu0"]) / span, 2) if span else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--cameras", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=20, help="độ dài cửa sổ đo")
    ap.add_argument("--warmup", type=float, default=6, help="giây bỏ qua sau khung đầu tiên")
    ap.add_argument("--timeout", type=float, default=180, help="dừng hẳn sau chừng này giây dù chưa đủ khung")
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--classes", type=int, default=9)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--no-tracking", action="store_true")
    ap.add_argument("--no-unified-memory", action="store_true", help="trên Jetson, bộ nhớ chung CPU và GPU không cần bật")
    ap.add_argument("--out")
    a = ap.parse_args()
    result = measure(a)
    print(json.dumps(result, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
