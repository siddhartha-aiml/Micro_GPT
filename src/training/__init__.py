"""Training and evaluation package for LecterMicroGPT."""

from src.training.dataset import (
    BOS_ID,
    DOC_ID,
    EOS_ID,
    LECTER_ID,
    MOOD_ID,
    PAD_ID,
    PERSONA_ID,
    PERSONAS,
    SCENE_ID,
    TURN_END_ID,
    USER_ID,
    PretrainMemmapDataset,
    SFTDataset,
    build_sft_labels,
    sft_collate_fn,
)
from src.training.telemetry import (
    LayerUpdateTracker,
    TrainingTelemetryLogger,
    compute_layer_grad_norms,
    compute_layer_weight_norms,
    get_memory_allocated_mb,
)

__all__ = [
    "BOS_ID",
    "DOC_ID",
    "EOS_ID",
    "LECTER_ID",
    "MOOD_ID",
    "PAD_ID",
    "PERSONA_ID",
    "PERSONAS",
    "SCENE_ID",
    "TURN_END_ID",
    "USER_ID",
    "LayerUpdateTracker",
    "PretrainMemmapDataset",
    "SFTDataset",
    "TrainingTelemetryLogger",
    "build_sft_labels",
    "compute_layer_grad_norms",
    "compute_layer_weight_norms",
    "get_memory_allocated_mb",
    "sft_collate_fn",
]
