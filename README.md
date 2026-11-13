<div align="center">

# PPE-YOLO26-Edge

**Model Compression and Multi-Stream Inference for Real-Time PPE Detection on Edge Devices**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-YOLO26n-orange)
![Edge](https://img.shields.io/badge/edge-Jetson%20Orin%20Nano-76B900)
[![Paper](https://img.shields.io/badge/CIB%202026-10.7771%2F3067--4883.2206-informational)](https://doi.org/10.7771/3067-4883.2206)

[Highlights](#highlights) •
[Results](#main-results) •
[Installation](#installation) •
[Reproduce](#reproduce) •
[Citation](#citation)

</div>

---

## Highlights

- **SHO hyperparameter search.** A Sea-Horse Optimizer (Zhao et al., 2023) tunes YOLO26 training hyperparameters. It ships as `ultralytics/engine/sho/`, an alternative to the built-in evolutionary tuner.
- **Distill → sparsify → prune → recover → QAT.** The proposed model removes **43.0 % of parameters** and **22.8 % of GFLOPs** from YOLO26n-SHO and keeps **94 % of its mAP50** (0.601 vs 0.639 on the test set).
- **INT8 TensorRT on the edge.** It runs at **7.90 ms** per frame at batch 1, which is **2.0× faster than FP32** and 6.4 % faster than FP16 of the uncompressed model.
- **Multi-stream inference.** A DeepStream pipeline delivers **121.0 FPS** with one camera and **17.9 FPS per camera** with eight cameras, above the 15 FPS real-time target.

## Overview

The task is detecting 9 classes of personal protective equipment on construction sites: `person`, `helmet`, `no_helmet`, `vest`, `no_vest`, `gloves`, `no_gloves`, `boots`, `no_boots`. The data is pooled from one baseline source and four client sources.

<p align="center">
  <img src="assets/readme/pipeline.png" width="100%" alt="Compression pipeline">
  <br>
  <em>Compression pipeline: (a) two branches, (b) BatchNorm sparsity training, (c) global channel pruning, (d) accuracy recovery, (e) quantization and deployment.</em>
</p>

Two compression branches start from the SHO-tuned YOLO26n and are compared at a 50 % channel-pruning ratio:

| Branch | Chain | INT8 model |
|---|---|---|
| A | sparsity training → prune → fine-tune → QAT | Prune-FT-QAT |
| B | distillation from YOLO26s-SHO → sparsity training → prune → distillation → QAT | **Distill-Prune-KD-QAT** (proposed) |

## Main Results

Test-set mAP50. Latency is for a TensorRT engine at batch 1, 960 px, on the edge target.

| Model | Params (M) | GFLOPs | Engine (MB) | mAP50 val | mAP50 test | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-SHO FP32 | 2.51 | 13.02 | 18.01 | **0.679** | **0.639** | 15.80 |
| YOLO26n-SHO FP16 | 2.51 | 13.02 | **10.85** | **0.679** | **0.639** | 8.44 |
| YOLO26n-SHO QAT | 2.51 | 13.02 | 11.74 | 0.676 | 0.632 | **7.10** |
| Prune-FT-QAT (A) | **1.32** | **9.35** | 11.53 | 0.639 | 0.581 | 7.69 |
| **Distill-Prune-KD-QAT (B, proposed)** | 1.43 | 10.05 | 11.02 | 0.638 | 0.601 | 7.90 |

**Accuracy along the chain at 50 % pruning** (test mAP50 / mAP50-95):

| Step | Branch A | Branch B |
|---|---|---|
| YOLO26n-SHO FP32 | 0.639 / 0.375 | 0.639 / 0.375 |
| Pre-distillation | — | 0.637 / 0.381 |
| Sparsity training | 0.627 / 0.361 | 0.597 / 0.339 |
| Pruned, not recovered | 0.012 / 0.004 | 0.585 / 0.331 |
| Recovered by fine-tuning | 0.610 / 0.353 | 0.611 / 0.349 |
| Recovered by distillation | 0.618 / 0.354 | 0.617 / 0.352 |
| PTQ after fine-tuning | 0.577 / 0.322 | 0.469 / 0.252 |
| PTQ after distillation | 0.480 / 0.274 | 0.527 / 0.293 |
| QAT after fine-tuning | 0.581 / 0.332 | 0.586 / 0.328 |
| QAT after distillation | 0.586 / 0.334 | **0.601 / 0.342** |

The two takeaways are these. Distilling before sparsity training removes the accuracy collapse at pruning time. QAT is stable across all models, while PTQ drops up to 26.7 %. The full analysis is in Chapter 5 of the thesis.

## Installation

```bash
git clone https://github.com/hopquangdo/PPE-YOLO26-Edge.git
cd PPE-YOLO26-Edge
uv sync            # or: pip install -e .
```

QAT, PTQ and the Q/DQ ONNX export also need CUDA and NVIDIA `pytorch-quantization`.

## Dataset

`dataset/ppe-all.yaml` pools all sources with unified class ids. The `dataset/eval-*.yaml` files define the per-source evaluation subsets. The dataset is versioned with DVC on DagsHub.

## Reproduce

Run every script from the repository root. The exact commands used for the thesis are in `scripts/run/*.sh`.

### 1. SHO hyperparameter search

```bash
python scripts/1_sho/experiment.py --model weights/yolo26n.pt \
    --data dataset/ppe9/ppe-all.yaml --space optim --optimizer AdamW
```

### 2. Sparsity training

```bash
python scripts/2_compress/train_sparsity.py --weights <yolo26n_sho>.pt \
    --data dataset/ppe9/ppe-all.yaml --epochs 200 --imgsz 960 --sr 5e-3
```

Branch B starts from the YOLO26n-SHO checkpoint distilled from YOLO26s-SHO. Branch A starts from YOLO26n-SHO directly.

### 3. Channel pruning

```bash
python scripts/2_compress/prune.py --weights <sparsity>/weights/last.pt \
    --model-size n --prune-ratio 0.5 --save-dir <prune>
```

### 4. Recovery

Recover by distillation:

```bash
python scripts/2_compress/distill.py --teacher <yolo26s_sho>.pt \
    --student-checkpoint <prune>/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml \
    --epochs 100 --lr0 3e-4 --lambda-cwd 2 --imgsz 960
```

Or recover by fine-tuning:

```bash
python scripts/2_compress/finetune.py --weights <prune>/yolo26_pruned.pt \
    --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 3e-4 --patience 30 --imgsz 960
```

### 5. INT8 quantization

QAT:

```bash
python scripts/3_quantize/qat.py --checkpoint <recovered>/weights/best.pt \
    --data dataset/ppe9/ppe-all.yaml --epochs 20 --lr0 1e-2 --lrf 0.1 \
    --calib-method histogram --calib-amax mse --imgsz 960
```

PTQ baseline:

```bash
python scripts/3_quantize/ptq.py --checkpoint <recovered>/weights/best.pt --name <name> --project <dir>
```

Export to ONNX with Q/DQ nodes for TensorRT:

```bash
python scripts/3_quantize/export_qat_onnx.py --checkpoint <qat>/weights/best.pt --imgsz 960
```

### 6. Evaluation

Add `--no-fuse` for QAT and PTQ checkpoints.

```bash
python scripts/4_eval/eval_sets.py --name <name> --model <weights>.pt --imgsz 960
```

### 7. Figures and error analysis

```bash
python scripts/5_report/analysis/anal.py
```

## Deployment

The edge node runs the INT8 engine in a DeepStream multi-stream pipeline. The cloud service hosts the monitoring dashboard and the Q&A agent. Both are in [`app/`](app/), with run guides in [`app/README.md`](app/README.md).

## Repository Structure

```
├── ultralytics/            # Ultralytics fork, with SHO in engine/sho/
├── scripts/                # 1_sho → 2_compress → 3_quantize → 4_eval → 5_report, run/ for server jobs
├── notebooks/              # orchestration notebooks
├── app/                    # edge (DeepStream) + cloud services
├── dataset/                # dataset configs
├── tests/
└── archive/                # superseded experiments and scripts
```

## Citation

```bibtex
@thesis{do2026ppe,
  author      = {Do, Hop Quang},
  title       = {Real-Time Personal Protective Equipment Detection: Model Compression and Multi-Stream Inference on EdgeAI},
  type        = {Bachelor's thesis},
  institution = {Hanoi University of Civil Engineering},
  year        = {2026}
}

@inproceedings{luong2026edge,
  author    = {Luong, Tam Thanh and Do, Hop Quang and Nguyen, Anh Tien and Trinh, Khanh Bao and
               Trieu, Dat Quoc and Hoang, Giang Minh and Hoang, Thang Nam},
  title     = {Edge {AI} for Real-Time Recyclable Waste Sorting in {Viet Nam}: A Practical Approach for Smart and Sustainable Cities},
  booktitle = {CIB Conferences},
  volume    = {2},
  number    = {1},
  pages     = {Article 48},
  year      = {2026},
  doi       = {10.7771/3067-4883.2206}
}

@software{jocher2023ultralytics,
  author  = {Jocher, Glenn and Qiu, Jing and Chaurasia, Ayush},
  title   = {Ultralytics {YOLO}},
  version = {8.0.0},
  year    = {2023},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```

## Acknowledgements

This work was supervised by Dr. Thang Nam Hoang at Hanoi University of Civil Engineering. It builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and inherits its AGPL-3.0 license.
