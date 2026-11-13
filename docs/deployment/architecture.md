# Deployment Architecture

> The INT8 engine runs inside a DeepStream multi-stream pipeline on each edge node at the construction site. Nodes confirm violations locally and send events with evidence images to one cloud service over MQTT. The cloud stores the events and shows them on a web dashboard.

## Overview

```
 site                                              cloud
┌────────────────────────────────────────┐        ┌───────────────────────────────────────┐
│ cameras ─RTSP─▶ edge node (DeepStream)  │ MQTT   │ Mosquitto ─▶ cloud service ─▶ web app  │
│                 decode → batch → TRT    │──TLS──▶│               │   PostgreSQL, Redis    │
│                 → tracker → rules       │        │               └─▶ MCP ─▶ chat agent    │
│                 disk queue (offline)    │        │                       (Dunly)          │
└────────────────────────────────────────┘        └───────────────────────────────────────┘
```

The edge node runs continuously without supervision. A failing camera must not stop the others, all cameras of a node share one model and one GPU batch, and no event may be lost when the network is down.

## Components

### Edge node

| Stage | What it does |
|---|---|
| Decode | One source per camera, RTSP or file, with hardware decoding. Live sources reconnect after 10 s. |
| Batch | One frame per camera is batched and resized to 960×540. A late camera, about one frame at 15 FPS, does not hold the batch. |
| Inference | One TensorRT engine call for the whole batch. The engine's max batch must be at least the camera count. INT8 or FP16 is decided by the engine, not by the pipeline config. |
| Python probe 1 | Decodes the raw output tensor into boxes and maps them from the padded square back to camera pixels. The end-to-end model needs no NMS. |
| Tracker | IoU tracker, separate per source. |
| Python probe 2 | Groups tracked objects per camera and applies the violation rules. |
| Event | Copies the frame to CPU only for a confirmed violation, draws boxes, encodes JPEG, queues on disk, publishes over MQTT. |

**Violation rules.** The model has explicit `no_*` classes, so a violation is read directly from a box label, without matching equipment to persons. For each `(track id, label)` key:

- **Confirmation:** the key must be seen at least `m = 3` times. A key not seen for 10 s is forgotten.
- **Cooldown:** a key reports at most once every 5 s.

If per-frame false positives were independent with probability `q`, confirmation would reduce false alarms from `q` to about `q^m`. Consecutive frames are correlated, so the real reduction is smaller.

### Cloud

| Container | Role |
|---|---|
| `ppe-mosquitto` | MQTT broker with TLS. Each node has its own user and may only publish under `ppe/<node id>/`. |
| `ppe-cloud` | Users, sites, nodes, cameras, violations, evidence images, reports. REST API and MCP endpoint `/mcp`. |
| `ppe-db` | PostgreSQL 16. |
| `ppe-redis` | Deduplication of edge events. |
| `ppe-qdrant`, `ppe-embedding` | Vector search over safety regulations for the chat assistant. |
| `ppe-web` | Web dashboard. |
| `ppe-mediamtx` | Fake RTSP cameras that loop video, for testing. |

The chat assistant is an agent in Dunly, an external platform. It reads cloud data through the MCP endpoint.

## Performance

Engine latency is measured with `trtexec` and CUDA graph, without host↔device copies, at batch 1, 2, 4, 8 and 16, over three runs, reporting the median. Multi-stream throughput is measured on the full pipeline.

| Measurement | Proposed model |
|---|---|
| Engine latency, batch 1 | 7.90 ms |
| Multi-stream, one camera | 121.0 FPS |
| Multi-stream, eight cameras | 17.9 FPS per camera, above the 15 FPS target |

**These numbers come from an emulated edge device.** No Jetson was available for long-term use, so an RTX 3090 was restricted to 10 % of its SMs through MPS, with the GPU clock locked at 1005 MHz, 8 GB of pinned memory, 6 CPU cores and 8 GB of RAM. Memory bandwidth and CPU differ from a real Jetson Orin Nano, so the absolute numbers are for comparing models, not a speed guarantee on real hardware.

## Code

| Path | Content |
|---|---|
| `app/services/edge/` | Edge node: DeepStream pipeline, probes, rules, disk queue, MQTT client. |
| `app/services/cloud/` | Cloud service. |
| `app/docker-compose.yml` | Cloud stack. |
| [`edge-agent.md`](edge-agent.md) | How to run the edge agent. |
| [`app/README.md`](../../app/README.md) | How to run the cloud stack. |
