# 4. INT8 Quantization: PTQ, QAT and Q/DQ Export

> Converts the recovered pruned model to INT8 with NVIDIA `pytorch-quantization`, either by calibration only (PTQ) or by calibration plus 20 epochs of fake-quantized fine-tuning (QAT), then exports an ONNX graph with Q/DQ nodes that TensorRT builds into an INT8 engine.

## Why

Pruning reduces parameters but barely changes latency on TensorRT. INT8 halves the FP32 latency. Explicit Q/DQ nodes fix the quantization scales in the graph, so the engine reproduces the accuracy measured in PyTorch. Implicit TensorRT PTQ has no such guarantee.

## How it works

**Quantizer placement.** Every `Conv2d` becomes a `QuantConv2d`, with per-output-channel weight quantization and per-tensor input quantization. Per-channel weights are required: after BN folding, per-tensor weight scales would leave a median of about 41 usable levels per channel, and 36 % of channels under 32 levels. Concat, Split, Add and Upsample also get input quantizers by patching their `forward`, so they stay in INT8 instead of becoming precision boundaries. Only the two attention blocks, C2PSA (layer 10) and the attention C3k2 (layer 22), stay in floating point because softmax is sensitive to quantization error. Everything else, including the Detect head, is INT8.

**Calibration.** Input-quantizer ranges are calibrated on 256 training batches with a histogram, and the range is chosen by MSE.

**PTQ** stops after calibration. **QAT** fine-tunes for 20 more epochs with fake quantization in the forward pass, BN statistics frozen and AMP off, so the model adapts to the INT8 grid without shifting the calibrated activation distribution.

**Q/DQ export** has three steps:

1. **Restore patched quantizers.** The Concat/Split/Add/Upsample quantizers live on patched class methods, which a checkpoint does not keep, so they are re-attached before export.
2. **Tie scales.** Quantizers that touch the same tensor are grouped by tracing one forward pass, and each group takes the largest scale in the group. This avoids redundant INT8↔FP conversions at Concat and MaxPool. The cost is one forward pass plus union-find, with no retraining.
3. **Export ONNX** (opset 13, dynamic batch), so one engine serves several cameras.

TensorRT reads the scales from the Q/DQ nodes and fuses Conv + BN + SiLU into a single INT8 conv.

## Implementation

| File | Role |
|---|---|
| `scripts/3_quantize/ptq.py` | Inserts quantizers and calibrates. Writes a checkpoint with the same layout as QAT. |
| `scripts/3_quantize/qat.py` | PTQ followed by QAT fine-tuning. |
| `scripts/3_quantize/tie_qat_scales.py` | Restores patched quantizers, ties scales, exports a tied checkpoint and ONNX. |
| `scripts/3_quantize/export_qat_onnx.py` | Exports a QAT checkpoint to ONNX with Q/DQ. |
| `ultralytics/qat/nvidia_tensorrt/qat_trainer_yolo26.py` | QAT trainer: frozen BN, AMP off, SGD. |
| `ultralytics/qat/nvidia_tensorrt/quant_ops_pruned_yolo26.py` | Quantized forwards of the pruned YOLO26 blocks. |

## Configuration used

| Setting | PTQ | QAT |
|---|---|---|
| Input | recovered model, 50 % pruning | same |
| Calibration | histogram, MSE, 256 batches | same |
| Fine-tuning | none | 20 epochs, SGD, momentum 0.9 |
| Learning rate | — | effective 1e-4 (1/100 of `lr0 = 1e-2`), decaying to 1/10 (`lrf = 0.1`) |
| Batch, image size | 8, 960 | 8, 960 |
| BN, AMP | — | frozen, off |
| Engine | `trtexec --int8 --fp16` | same |

## Usage

```bash
python scripts/3_quantize/qat.py --checkpoint <recovered>/weights/best.pt --data dataset/ppe9/ppe-all.yaml \
    --epochs 20 --lr0 1e-2 --lrf 0.1 --calib-method histogram --calib-amax mse \
    --batch 8 --imgsz 960 --device 0

python scripts/3_quantize/ptq.py --checkpoint <recovered>/weights/best.pt --name <name> --project <dir>

python scripts/3_quantize/tie_qat_scales.py --checkpoint <qat>/weights/best.pt --out-ckpt tied.pt --out-onnx tied.onnx

python scripts/4_eval/eval_sets.py --name <name> --model <qat>/weights/best.pt --no-fuse --imgsz 960
```

QAT and PTQ need CUDA and NVIDIA `pytorch-quantization`.

## Results

Test mAP50 / mAP50-95 at 50 % pruning:

| | Branch A | Branch B |
|---|---|---|
| PTQ after fine-tuning | 0.577 / 0.322 | 0.469 / 0.252 |
| PTQ after distillation | 0.480 / 0.274 | 0.527 / 0.293 |
| QAT after fine-tuning | 0.581 / 0.332 | 0.586 / 0.328 |
| **QAT after distillation** | 0.586 / 0.334 | **0.601 / 0.342** |

- PTQ is unstable across models, losing between 9.8 % and 26.7 % mAP50. QAT stays within 6.0–9.0 % on every model.
- The proposed model, branch B with distillation and QAT, runs at 7.90 ms at batch 1, 2.0× faster than FP32 (15.80 ms) and 6.4 % faster than FP16 of the unpruned model (8.44 ms).
- Its INT8 engine is 11.02 MB, which is smaller than FP32 (18.01 MB) but larger than the unpruned FP16 engine (10.85 MB). INT8 engines contain more layers and kernels, and most of an engine's size is kernel code and metadata, not weights.

Full results are in thesis Chapter 5.

## Pitfalls

- **Evaluate with `--no-fuse`.** `fuse()` folds BN into conv and removes the fake-quant path, so a fused QAT model reports FP32 accuracy instead of INT8 accuracy.
- **Patched quantizers are not saved.** An ONNX exported straight from a checkpoint only has Q/DQ around Conv, which differs from the calibrated graph. Always re-attach them first, which `tie_qat_scales.py` does.
- **Untied scales break fusion.** If the inputs of a Concat or MaxPool have different scales, TensorRT inserts extra reformat layers and INT8 can end up no faster than FP16. Compare the engine graph with `trex` against an implicit-PTQ engine as the reference.
- **Ties use the group maximum.** This avoids clipping the largest branch but costs resolution on smaller ones. Other choices, such as the mean, were not compared.
- **Installing `pytorch-quantization`.** Its CUDA extension needs the CUDA 13 toolkit, which the server did not have. The thesis uses source version 2.2.1 with a pure-PyTorch fallback for fake quantization, which gives the same numbers and only trains slower.
- **Calibrate the recovered model, not the raw pruned one.** QAT on a freshly pruned checkpoint starts from a weak model and does not recover.
- **CPU post-processing hides the INT8 gain.** Reference DeepStream numbers show INT8 at 264 FPS with CUDA post-processing but only 135 FPS with CPU post-processing, equal to FP16. Time the parser separately when measuring end to end.
