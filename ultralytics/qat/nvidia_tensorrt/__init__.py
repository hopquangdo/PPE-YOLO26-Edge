"""NVIDIA TensorRT INT8 quantization for pruned YOLO26: QAT trainer, quantized module forwards and Q/DQ scale ties.

    qat_trainer_yolo26.py       QATTrainerYolo26 and calibration (used by scripts/3_quantize/qat.py and ptq.py)
    quant_ops_pruned_yolo26.py  quantized forwards for the split/concat/add/upsample of the pruned modules
    qdq_ties.py                 one scale per tensor before ONNX export (used by scripts/3_quantize/tie_qat_scales.py)

Needs CUDA and NVIDIA ``pytorch-quantization``.
"""
