# 2. Sparsity Training and Channel Pruning

> Pushes unimportant BatchNorm scale factors γ toward zero with an L1 penalty, then removes the channels whose |γ| falls under one global threshold. The output is a physically smaller YOLO26 model that still needs accuracy recovery.

## Why

YOLO26n-SHO has 2.51 M parameters and 13.0 GFLOPs. Structured channel pruning removes whole filters, so the saving is real on any runtime, including TensorRT, unlike unstructured sparsity. Without sparsity training, |γ| is spread out and pruning removes channels that still carry signal. Sparsity training separates |γ| into two clusters, so the threshold falls in the gap between them.

## How it works

This is Network Slimming (Liu et al., 2017), adapted to YOLO26.

**Sparsity training.** The training loss becomes

```
L = L_det + λ Σ |γ_c|
```

It is implemented at gradient level: after `backward()`, `λ_e · sign(γ)` is added to the gradient of every BatchNorm γ. `λ_e` decays linearly over training, as `λ_e = λ (1 − 0.9 e/E)`, so the pressure is strongest early and the network can settle at the end.

**Pruning.** All prunable channels are ranked by |γ| on a single axis. The threshold is the |γ| value at the requested pruning ratio `p`, and channels with |γ| below it are removed. A global threshold lets redundant layers lose many channels while important layers keep theirs. The β of a removed channel is folded into the bias of the next layer, so removing channels with γ ≈ 0 barely changes the output.

**Structural constraints of YOLO26:**

- **Residual connections.** Tensors that are added must have the same width, so the input of SPPF's shortcut branch and the inputs of Bottlenecks with shortcuts are not pruned.
- **Channel splits.** In C3k2 and C2PSA, the output is split in half, so the kept channel count is rounded up to an even number.
- **Detect head.** The final conv layers have no BatchNorm, and the one2one head mirrors one2many, so the Detect head keeps its widths. Only the input layer of each Detect branch takes the pruned width.
- **Floor.** Every layer keeps at least `max(8, 10 %)` of its channels, so no layer is emptied.

Removing a layer's output channels also removes the matching input channels of every consumer layer. In the neck, the mask is propagated through Concat. The full producer → consumer table is in thesis Chapter 4.

## Implementation

| File | Role |
|---|---|
| `scripts/2_compress/train_sparsity.py` | Sparsity training entry point (`--sr` sets λ). |
| `ultralytics/engine/trainer.py` | Adds `λ_e · sign(γ)` to BN gradients, forces SGD, warmup 0, accumulate 1, and AMP off when `sr > 0`. |
| `scripts/2_compress/prune.py` | Global threshold, channel masks, weight transfer into the pruned model. |
| `scripts/2_compress/check_prune.py` | Compares source and pruned models layer by layer. |
| `ultralytics/nn/tasks_pruned.py`, `ultralytics/nn/modules/block_pruned.py`, `ultralytics/nn/modules/head_pruned.py` | Pruned versions of the YOLO26 modules, built from per-layer channel counts. |
| `ultralytics/utils/prune_utils.py` | `build_ignore_bn_set()`: the BatchNorm layers that must not be pruned. |
| `ultralytics/cfg/models/26/yolo26-pruned.yaml` | Model config for the pruned architecture. |

The pruned checkpoint stores `maskbndict`, the per-layer BN masks. The trainer saves it again in later checkpoints, so a pruned model can be fine-tuned, distilled and quantized without losing its architecture.

## Configuration used

| Setting | Value | Reason |
|---|---|---|
| Optimizer | SGD | AdamW normalizes the L1 term by the second moment, so shrinkage is no longer proportional to λ |
| λ (`--sr`) | 5e-3, decaying linearly to 10 % | ~740 updates per epoch at batch 8; small enough per epoch, enough in total over 200 epochs |
| Epochs, batch, image size | 200, 8, 960 | |
| Warmup, accumulation | 0, 1 | γ gets the full learning rate from epoch 1; one batch is one update |
| AMP | off | FP16 rounds tiny γ to zero and distorts the distribution |
| Pruning ratios | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 | 0.5 is the main ratio; the others trace the accuracy curve |

## Usage

```bash
python scripts/2_compress/train_sparsity.py --weights <yolo26n_sho>.pt --data dataset/ppe9/ppe-all.yaml \
    --epochs 200 --patience 200 --batch 8 --imgsz 960 --sr 5e-3

python scripts/2_compress/prune.py --weights <sparsity>/weights/last.pt \
    --model-size n --prune-ratio 0.5 --save-dir <prune>/p50
```

Use `last.pt`, not `best.pt`, from sparsity training. The last epoch has the most separated |γ| distribution.

## Results

Test mAP50 at a 50 % pruning ratio:

| Step | Branch A | Branch B |
|---|---:|---:|
| Before sparsity training | 0.639 | 0.637 |
| After sparsity training | 0.627 | 0.597 |
| After pruning, not recovered | 0.012 | 0.585 |

- Sparsity training costs branch A only 0.012 mAP50 while pushing 16.0 % of channels near zero. In the distilled branch B, more than half of the γ values go to zero.
- Pruning without recovery holds up to 20 %, loses 0.033 at 30 %, collapses from 40 % and reaches zero from 60 % in branch A. Branch B degrades smoothly.
- At 50 %, the pruned model has 47.5 % fewer parameters in branch A and 43.0 % fewer in branch B.

Recovery is covered in [3. Distillation](3_distillation.md). Full results are in thesis Chapter 5.

## Pitfalls

- **AdamW silently breaks L1.** The original code forced AdamW when `sr > 0`. A 10× smaller `sr` only slowed γ decay by about 4–5×, not 10×. Sparsity training now forces SGD.
- **Constant λ kills accuracy.** With a fixed `sr`, val mAP collapsed to zero from epoch 4. The linear decay `λ (1 − 0.9 e/E)` fixes this.
- **Prune at ratio 0 must be lossless.** This is the key regression test. Six bugs were found by comparing the original model with a "pruned" model at `--prune-ratio 0.0` layer by layer, until the two matched to every decimal:
  1. `shortcut` was read from the YAML slot that actually holds the `c3k` flag, so some C3k2 blocks lost their residual.
  2. `SPPFPruned.cv1` was missing `act=False`.
  3. `num_heads` was hard-coded to 1 in the attention C3k2 instead of `max(c // 64, 1)`.
  4. `one2one_cv2/cv3` weights were overwritten by copies of `cv2/cv3`. In a trained model, the two heads diverge, so one2one must keep its own weights, pruned with the one2many mask.
  5. The threshold comparison was `>` instead of `>=`, so ratio 0 removed the channel sitting exactly at the threshold.
  6. `DetectPruned` hard-coded `xywh=True`. For end-to-end YOLO26 it must be `False`, otherwise the post-processing reads xywh boxes as xyxy.
- **Pruning an untrained model collapses.** Without sparsity training, |γ| is not separated, and even a small ratio destroys accuracy.
