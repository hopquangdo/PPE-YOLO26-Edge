# 1. SHO Hyperparameter Search

> Tunes six AdamW optimizer hyperparameters of YOLO26 with the Sea-Horse Optimizer (SHO) on short proxy trainings, then trains the best configuration in full. The output, YOLO26n-SHO, is the starting model for every compression step.

## Why

The Ultralytics defaults are tuned for COCO with SGD. Our PPE data is smaller, has 9 classes with several hard ones (gloves, boots), and is trained with AdamW at 960 px. A short, budgeted search over the optimizer settings gives a stronger uncompressed baseline, and every later step (pruning, distillation, QAT) inherits it.

SHO was chosen because prior work on PPE detection at the same university applied it to YOLOv5 (thesis Appendix B).

## How it works

SHO (Zhao et al., 2023) is a population-based metaheuristic. Each iteration has three phases:

1. **Movement.** Each sea horse either follows a spiral Lévy-flight step around the elite (exploitation) or drifts with Brownian motion (exploration).
2. **Predation.** Positions are pulled toward the elite with a factor `α = (1 − t/T)^(2t/T)`. The pull is weak early and strong at the end.
3. **Reproduction.** The sorted population is split into fathers and mothers, and children are produced by linear crossover. The best `pop` of parents and children survive.

The search minimizes `f(x) = 1 − mAP50-95` on the validation split, where `x` is a vector of hyperparameters inside `[LB, UB]`.

## Implementation

| File | Role |
|---|---|
| `ultralytics/engine/sho/sho.py` | The algorithm: `sho()`, `initialization()`, `levy()`. Pure NumPy, independent of YOLO. |
| `ultralytics/engine/sho/objective.py` | `build_yolo_objective()`: decodes a position into `train()` overrides and returns `1 − mAP50-95`. |
| `scripts/1_sho/search.py` | Minimal CLI search over the full 18-parameter space. |
| `scripts/1_sho/experiment.py` | Full experiment used in the thesis: search, then full training of SHO and default configurations, then evaluation. |
| `tests/test_sho.py` | Unit tests on benchmark functions. |

`experiment.py` runs four stages. Each stage is skipped if its output already exists, so a crashed run resumes where it stopped:

1. Snapshot of environment, config and dataset → `env.json`, `config.json`, `dataset.json`
2. SHO search → `sho_candidates.csv`, `sho_history.jsonl`, `best_hyperparameters.yaml`
3. Full training of the SHO and default configurations, run concurrently → `train/{sho,baseline}/`
4. Evaluation of both on val and test → `summary.csv`, `per_class.csv`

`sho()` accepts `fobj_batch`, which evaluates the candidates of one phase together. `experiment.py` uses it to train `--parallel` candidates as separate processes on one GPU. Candidates within a phase are independent, so the result is identical to sequential evaluation.

## Configuration used

Search space (`--space optim`). The optimizer is fixed to AdamW, and augmentation and loss gains stay at Ultralytics defaults.

| Hyperparameter | Range | Default | Found, YOLO26n | Found, YOLO26s |
|---|---|---:|---:|---:|
| `lr0` | [1e-4, 3e-3] | 0.01 | 0.00157 | 0.000576 |
| `lrf` | [0.01, 0.5] | 0.01 | 0.141 | 0.0157 |
| `momentum` (AdamW β1) | [0.8, 0.98] | 0.937 | 0.846 | 0.8 |
| `weight_decay` | [0, 1e-3] | 5e-4 | 7.6e-5 | 0 |
| `warmup_epochs` | [0, 5] | 3.0 | 4.02 | 1.29 |
| `warmup_momentum` | [0.5, 0.95] | 0.8 | 0.552 | 0.5 |

Budget:

| | YOLO26n | YOLO26s |
|---|---|---|
| Population × generations | 10 × 5 | 6 × 3 |
| Valid evaluations | 50 | 33 |
| Proxy training | 10 epochs, 640 px, batch 32, mosaic off for the last 2 | same |
| Full training | ≤ 100 epochs, 960 px, batch 16, patience 30 | same |

## Usage

```bash
python scripts/1_sho/experiment.py --model weights/yolo26n.pt --data dataset/ppe9/ppe-all.yaml \
    --space optim --optimizer AdamW --pop 10 --gmax 5 --parallel 2 \
    --proxy-epochs 10 --proxy-imgsz 640 --proxy-batch 32 --proxy-close-mosaic 2 --out runs/sho-n
```

`--pop` must be even, because reproduction pairs the population into fathers and mothers.

## Results

Test set, same data and seed, only the six hyperparameters differ:

| Model | mAP50 | mAP50-95 |
|---|---:|---:|
| YOLO26n default | 0.622 | 0.362 |
| **YOLO26n-SHO** | **0.639** | **0.375** |
| YOLO26s default | 0.639 | 0.376 |
| **YOLO26s-SHO** | **0.677** | **0.408** |

The gain is larger on hard classes. For YOLO26n, gloves AP50 rises by 0.058 while helmet drops by 0.015. Full analysis is in thesis Appendix B.

**Caveat.** The initial population of YOLO26n already contained a candidate at 0.309 proxy mAP50-95, against 0.310 for the final best. Much of the gain may therefore come from sampling a good starting point rather than from the evolutionary steps. No random-search baseline was run, and each configuration was trained once, so small differences have no confidence interval.

## Pitfalls

- **OOM with parallel trainings.** With `cache=ram`, every process loads its own copy of the dataset, and two concurrent full trainings were OOM-killed. Read images from disk instead, so the OS page cache is shared across processes.
- **Duplicate candidates.** In the last iteration `α = 0`, which collapses the population onto the elite, so many candidates are identical. Training is deterministic with a fixed seed, so identical positions reuse the earlier result and are marked `reused` in `sho_candidates.csv`.
- **Diverged candidates.** A candidate that crashes or returns NaN gets fitness 1.0, the worst value, instead of stopping the search.
- **Search space.** The first experiment (exp01) searched the 18-parameter space of the reference thesis, including augmentation. From exp02 on, the search covers only the six optimizer parameters with AdamW-sized bounds. Augmentation is left out because its effect is hard to separate from the data (thesis Appendix B). `--space full` still runs the 18-parameter search.
- **Proxy vs full ranking.** Proxy trainings are at 640 px for 10 epochs, but full training is at 960 px. The proxy only ranks candidates. Its absolute mAP is not comparable with full-training results.
