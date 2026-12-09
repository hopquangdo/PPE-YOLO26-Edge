"""Post-training quantization of a recovered (pruned) YOLO26 checkpoint: same quantizer placement and calibration as qat.py, no fine-tuning.

    python scripts/3_quantize/ptq.py --checkpoint runs/.../weights/best.pt --name n-sho-ptq-p50 --project runs/exp16-ppe9-sho/ptq

The checkpoint written to <project>/<name>/weights/best.pt has the same layout as a QAT checkpoint, so scripts/3_quantize/tie_qat_scales.py and
scripts/4_eval/eval_sets.py (with --no-fuse) take it as they take a QAT one. Needs CUDA and NVIDIA ``pytorch-quantization`` (same environment as qat.py).

Example output (runs/ppe9/4_int8/B/ptq.log, branch B; one calibration line per quantizer, shortened):
    ... tensor_quantizer.py:261] Load calibrated amax, shape=torch.Size([]).
    ... tensor_quantizer.py:261] Load calibrated amax, shape=torch.Size([64, 1, 1, 1]).
    PTQ checkpoint saved to <project>/<name>/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.qat.nvidia_tensorrt.qat_trainer_yolo26 import QATTrainerYolo26  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model as de_parallel  # noqa: E402


class PTQTrainerYolo26(QATTrainerYolo26):
    """Builds and calibrates the quantized model exactly as the QAT trainer does, then saves it instead of training."""

    def _do_train(self):
        self._setup_train()
        model = de_parallel(self.model)
        ckpt = {"epoch": -1, "best_fitness": None, "model": None, "ema": deepcopy(model).float().cpu(), "updates": 0,
                "optimizer": None, "train_args": vars(self.args)}  # fmt: skip
        torch.save(ckpt, self.best)
        torch.save(ckpt, self.last)
        print(f"PTQ checkpoint saved to {self.best}")


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="pruned and recovered checkpoint")
    parser.add_argument("--data", default="dataset/ppe9/ppe-all.yaml")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--calib-batches", type=int, default=256)
    parser.add_argument("--calib-method", choices=["max", "histogram"], default="histogram")
    parser.add_argument("--calib-amax", choices=["entropy", "percentile", "mse"], default="mse")
    parser.add_argument("--calib-percentile", type=float, default=99.99)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main(opt):
    model = YOLO(opt.checkpoint)
    model.train(
        trainer=PTQTrainerYolo26, data=opt.data, epochs=1, optimizer="SGD", batch=opt.batch, imgsz=opt.imgsz,
        calib_method=opt.calib_method, calib_amax=opt.calib_amax, calib_percentile=opt.calib_percentile,
        calib_batches=opt.calib_batches, project=opt.project, name=opt.name, workers=opt.workers, device=opt.device,
        seed=opt.seed, exist_ok=True, plots=False,
    )  # fmt: skip


if __name__ == "__main__":
    main(parse_opt())
