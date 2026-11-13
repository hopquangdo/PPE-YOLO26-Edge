# 3. Accuracy Recovery: Fine-Tuning and Knowledge Distillation

> Retrains the pruned model to recover accuracy, either by plain fine-tuning or by distillation from the frozen YOLO26s-SHO teacher. Branch B also distills the full YOLO26n-SHO once before sparsity training.

## Why

Pruning at 50 % drops test mAP50 to 0.012 in branch A and 0.585 in branch B, so the model must be retrained. Distillation adds a training signal from a stronger teacher at no inference cost: all distillation modules are removed when the checkpoint is saved. Both recovery methods use the same batch size, epochs, learning rate and early stopping, so the only difference is the distillation terms in the loss.

## How it works

Teacher YOLO26s-SHO and student YOLO26n-SHO belong to the same family, so their neck outputs P3, P4, P5 (layers 16, 19, 22) have the same spatial size and differ only in channel count.

The loss used in the thesis (`kd_method="cwd_kd"`) is

```
L = L_det + λ_cwd · L_CWD(P3, P4, P5) + α_e · (L_cls-KD + L_reg-KD)
```

- **CWD (channel-wise distillation)** on P3, P4, P5 with temperature `T = 4`. Each level has an adapter, a 1×1 conv plus BN, that maps student channels to teacher channels.
- **Output distillation** for the DFL-free YOLO26 head: KL divergence on class distributions, plus SmoothL1 and GIoU on boxes.
- **`α_e` follows a cosine schedule**, so the student relies more on ground truth near the end of training.

**Pre-distillation (branch B only).** Before sparsity training, the full YOLO26n-SHO is distilled from YOLO26s-SHO with the same loss. A full-width student absorbs more from the teacher, and every later step starts from a better model.

**Fine-tuning** is plain training of the pruned model with a small learning rate.

## Implementation

| File | Role |
|---|---|
| `scripts/2_compress/finetune.py` | Fine-tuning of a pruned checkpoint. |
| `scripts/2_compress/distill.py` | Distillation entry point (`--teacher`, `--student-checkpoint`, `--lambda-cwd`, `--kd-method`). |
| `ultralytics/models/yolo/detect/distill_trainer.py` | `DistillTrainer`: frozen teacher, adapters, KD losses. |
| `ultralytics/nn/distill_adapters.py` | `build_adapters()`: probes channel counts with a dummy forward pass. |
| `ultralytics/utils/distill_utils.py` | CWD and output-KD losses. |
| `ultralytics/utils/distill_methods.py` | Alternative methods `builtin` and `ckd_b`, plus `strip_distill()`. |
| `tests/test_distill_ban_b.py` | CPU tests for `ckd_b` and `builtin`. |

When the student checkpoint contains `maskbndict`, the trainer rebuilds the pruned architecture before attaching the adapters. Adapters are dropped when saving, so the deployed model is a plain (pruned) YOLO26n.

### Alternative method `ckd_b`

`kd_method="ckd_b"` implements CrossKD, PKD and a two-head agreement weight. The student's features go through a projector and the frozen teacher head, and are compared with the teacher's own predictions.

```
F′s  = Proj(Fs)                                  Conv1×1 → ReLU → Conv1×1, training only
L_PKD = ½ · MSE(norm(F′s), norm(Ft))             per-image, per-channel normalization
w    = (p_m + p_o)/2 · (1 − |p_m − p_o|)         agreement of one2many and one2one teacher heads
L    = L_task + dis · B · Σ_P (L_PKD + L_cross-head)    dis = 0.14
```

On the final data (test mAP50-95, 100 epochs, seed 0), `ckd_b` gives 0.2968, against 0.2945 for `builtin` and 0.2877 without KD. **The thesis results use `cwd_kd`, not `ckd_b`.** Call `strip_distill()` on a `ckd_b` checkpoint before QAT or export.

## Configuration used

| Setting | Fine-tuning | Distillation (recovery) | Pre-distillation (B) |
|---|---|---|---|
| Initialization | pruned model | pruned model | YOLO26n-SHO |
| Optimizer, `lr0` | AdamW, 3e-4 | AdamW, 3e-4 | AdamW, see note |
| Epochs, patience | 100, 30 | 100, 30 | 100, 30 |
| Batch, image size | 8, 960 | 8, 960 | see note, 960 |
| `warmup_bias_lr` | 0 | 0 | 0 |
| `λ_cwd`, `T` | — | 2, 4 | 2, 4 |

Note: for pre-distillation, the thesis hyperparameter table gives `lr0` 1.57e-3 and batch 16, while Section 4.4 gives `lr0` 3e-4 and batch 4. Check the training log of `yolo26n_sho_kdB_s1.pt` before reproducing.

## Usage

```bash
python scripts/2_compress/distill.py --teacher <yolo26s_sho>.pt \
    --student-checkpoint <prune>/p50/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml \
    --epochs 100 --lr0 0.0003 --lambda-cwd 2 --patience 30 --batch 8 --imgsz 960 --seed 0

python scripts/2_compress/finetune.py --weights <prune>/p50/yolo26_pruned.pt \
    --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --patience 30 --batch 8 --imgsz 960 --seed 0
```

## Results

Test mAP50 / mAP50-95 at 50 % pruning:

| Recovery | Branch A | Branch B |
|---|---|---|
| Fine-tuning | 0.610 / 0.353 | 0.611 / 0.349 |
| **Distillation** | **0.618 / 0.354** | **0.617 / 0.352** |

Pre-distillation keeps the full model at 0.637 / 0.381, against 0.639 / 0.375 for YOLO26n-SHO, so mAP50-95 rises. Its main effect shows later: branch B does not collapse at pruning time, and after QAT it ends 0.015 mAP50 higher than branch A (0.601 vs 0.586). See [4. Quantization](4_quantization.md).

## Pitfalls

- **`warmup_bias_lr` must be 0.** The Ultralytics default of 0.1 is about 300× `lr0` when fine-tuning, and it wrecked the trained head within a few hundred steps. This applies to every recovery and QAT run.
- **`λ_cwd = 50` diverges.** That value, recommended by the CWD paper, makes the distillation term tens of times larger than the detection loss on YOLO26. Values from 1 to 5 keep the terms on the same scale.
- **Adapters on the wrong device.** Adapters were built on CPU while the teacher was on GPU, which failed at the first forward pass. `build_adapters()` now runs its probe on each model's own device.
- **GIoU overflows in FP16.** At 1280 px, box areas reach about 1.6·10⁶ px², above the FP16 maximum of 65,504, and with AMP the whole loss became NaN. The regression term is computed in FP32.
- **Full-width students.** The trainer first assumed every student was pruned and looked for `maskbndict`, which broke pre-distillation in branch B. Pruned mode is now enabled only when the checkpoint has a mask.
- **Known issue in `cwd_kd`.** `task_loss` is a 3-element vector (box, cls, l1) already scaled by batch size, so adding the KD term to it counts KD three times when the trainer sums the vector, and KD is not scaled by batch size. Fixing it changes the scale of the chosen `λ_cwd`, so it is left as is to keep the thesis results reproducible.
