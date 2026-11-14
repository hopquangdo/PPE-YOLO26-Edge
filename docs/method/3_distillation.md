# 3. Accuracy Recovery: Fine-Tuning and Knowledge Distillation

> Trains a YOLO26n student against the frozen YOLO26s-SHO teacher with the project's distillation method ("bản B": CrossKD + PKD + two-branch agreement weight). The same script distills the full YOLO26n and recovers pruned checkpoints.

## Why

Distillation adds a training signal from a stronger teacher at no inference cost: every distillation module is removed after training, so the deployed model has the same parameters, GFLOPs and latency as a plain YOLO26n. After pruning, it also recovers the accuracy lost when channels are removed.

## How it works

Teacher YOLO26s-SHO and student YOLO26n belong to the same family, so their neck outputs P3, P4, P5 (layers 16, 19, 22) have the same spatial size and differ only in channel count (64/128/256 vs 128/256/512; fewer for pruned students).

```
F′s   = Proj_P(Fs)                                    Conv1×1 → ReLU → Conv1×1 per level, training only
L_PKD = ½ · MSE(norm(F′s), norm(Ft))                  per-image, per-channel normalization ≈ 1 − Pearson r
(ẑ, d̂) = H_t^o2m(F′s)                                 student features through the frozen teacher head (cross-head)
w     = (p_m + p_o)/2 · (1 − |p_m − p_o|)             agreement of the teacher's one2many and one2one branches
L_KD  = Σ_P L_PKD + Σ w·QFL(ẑ, σ(z_t)) / (Σw·C) + 4 · Σ w·|d̂ − d_t| / (Σw·4)
L     = L_det + dis · B · L_KD                         dis = 0.14, B = batch size
```

- **PKD** (Pearson correlation distillation, NeurIPS 2022) compares normalized features, so the student matches the teacher's spatial pattern instead of its magnitude.
- **Cross-head** (CrossKD, CVPR 2024): the projected student features go through the frozen teacher head and are compared with the teacher's own predictions (QFL for classes, L1 on the four box distances because YOLO26 has no DFL). The KD gradient reaches the student's backbone and neck through the teacher head; the student head learns only from ground truth.
- **Two-branch agreement weight `w`** (new, specific to dual-assignment NMS-free heads): high where both teacher branches fire (the anchor used at inference), low on neighbouring anchors where only one2many fires, near zero on background. It carries the whole gain over the Ultralytics built-in KD (+0.0045 mAP50-95, 5/5 seeds on the earlier dataset; +0.0006 without it).

## Implementation

| File | Role |
|---|---|
| `scripts/run/run_distill.py` | Entry point: `python scripts/run/run_distill.py <teacher.pt> <student.pt> [--seeds 0 1 2] [--dis 0]`. |
| `scripts/2_compress/distill.py` | Distillation script with the thesis hyperparameters built in; writes `weights/best_clean.pt`. |
| `ultralytics/models/yolo/detect/distill_trainer.py` | `DistillTrainer`: frozen teacher, projectors, adds the KD term to the detection loss. |
| `ultralytics/utils/distill_methods.py` | The loss (`ckd_b_loss`), projectors and `strip_distill()`. |
| `ultralytics/utils/distill_utils.py` | Forward hooks that capture the neck features. |
| `tests/test_distill.py` | CPU tests: projector shapes, gradient flow, agreement weight, checkpoint stripping. |

When the student checkpoint contains `maskbndict`, `distill.py` sets `finetune=True` so the trainer rebuilds the pruned architecture; otherwise the student is trained as a normal YOLO26n. Distillation cannot change channel counts: rounding channels (`prune.py --round-to`) happens at prune time.

## Configuration used

| Setting | Value |
|---|---|
| Teacher | YOLO26s-SHO (`yolo26s_sho_best.pt`), frozen |
| Student | `yolo26n.pt` (COCO) for the full model, or a pruned checkpoint |
| `dis` | 0.14 |
| Epochs, batch, image size | 100, 16, 960 |
| Optimizer | AdamW, `lr0` 1.574e-3, `lrf` 0.1412, momentum 0.8464, weight decay 7.62e-5 (SHO for YOLO26n) |
| Warmup | 4.02 epochs, momentum 0.552, bias lr 0.1 |
| Loss gains | box 7.5, cls 0.5, dfl 1.5 (L1 on box distances for YOLO26) |
| Patience, close_mosaic | 30, 10 |

`--hp-from <ckpt>` reads the training hyperparameters from another checkpoint's `train_args` instead.

## Usage

```bash
# full YOLO26n, three seeds
python scripts/run/run_distill.py <yolo26s_sho>.pt weights/yolo26n.pt --seeds 0 1 2

# recover a pruned checkpoint
python scripts/run/run_distill.py <yolo26s_sho>.pt <prune>/p50/yolo26_pruned.pt --seeds 0
```

Optional environment variables: `DATA` (default `dataset/ppe9/ppe-all.yaml`), `DEVICE`, `PROJECT` (default `runs/distill`), `WORKERS`. Output: `runs/distill/kd-<student>-s<seed>/weights/best_clean.pt` (projectors removed, `maskbndict` kept for pruned students, ready for evaluation, QAT or export).

## Results

Test set of `ppe-all.yaml` (924 images), mAP50-95:

| Model | Without KD | With KD |
|---|---|---|
| YOLO26n (3 seeds) | 0.3671 ± 0.0075 | **0.3810 ± 0.0008** |
| Pruned 50 %, 1.43 M params (3 seeds) | 0.3304 (right after pruning) | **0.3517 ± 0.0034** |
| Pruned 30 %, 1.96 M params (1 seed) | 0.3311 (right after pruning) | **0.3777** |

Teacher YOLO26s-SHO: 0.4089. KD wins on all 3 seeds for the full model and cuts the seed-to-seed spread by about 9×; the gain grows with the IoU threshold (mAP50 +1.7 %, mAP75 +5.0 %).

## Pitfalls

- **Pruned students restart from a re-initialized head bias.** With `finetune=True` the trainer calls `bias_init()` on the head, so mAP drops to about 0 in the first epochs and recovers by about epoch 25. Train the full 100 epochs.
- **Checkpoints keep feature hooks.** `best.pt` still carries the hooks that capture P3/P4/P5 and the projectors; always use `best_clean.pt` (written by `distill.py`, or call `strip_distill()`).
- **QAT needs `maskbndict`.** The trainer does not save it; `strip_distill(..., pruned_ckpt=...)` copies it back from the pruned checkpoint.
- **Old methods were removed.** `kd_method` other than `ckd_b`, `lambda_cwd`, `kd_temperature` and `kd_alpha_max_epoch` now raise an error instead of silently training something else.
