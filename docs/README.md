# Documentation

Technical notes for each step of the pipeline. For installation, main results and the commands to reproduce them, see the [project README](../README.md).

## Method

Each page follows the same layout: Why, How it works, Implementation, Configuration used, Usage, Results, Pitfalls.

- [1. SHO hyperparameter search](method/1_sho.md): tunes six AdamW hyperparameters with the Sea-Horse Optimizer on short proxy trainings.
- [2. Sparsity training and channel pruning](method/2_sparsity_pruning.md): L1 penalty on BatchNorm γ, then global-threshold channel pruning.
- [3. Accuracy recovery](method/3_distillation.md): fine-tuning, or CWD plus output distillation from YOLO26s-SHO.
- [4. INT8 quantization](method/4_quantization.md): PTQ vs QAT, Q/DQ placement, scale tying for TensorRT.

## Deployment

- [Architecture](deployment/architecture.md): DeepStream edge node, cloud service, emulated edge measurements.
- [Edge agent](deployment/edge-agent.md): how to run the edge agent.

## History

[`history/`](history/) holds the planning notes written during development. They are kept as a log and are not updated, so parts of them are outdated.
