"""Point2Print: Core model architecture and Proximity Affinity Distillation (PAD)."""

from .decoder import BoundaryAwareDecoder, build_boundary_target, compute_task_loss
from .encoders import ColorPointTokenEncoder, LightweightPointViT, VoxelGeometryEncoder
from .fusion import CrossGatedFusion
from .model import Point2PrintStudent
from .pad import (
    ProximityAffinityDistillation,
    affinity_distillation_weight,
    deterministic_fps,
    local_alignment_loss,
    observation_support,
    proximal_affinity_loss,
    spatial_distillation_weight,
)

__all__ = [
    "Point2PrintStudent",
    "ColorPointTokenEncoder",
    "LightweightPointViT",
    "VoxelGeometryEncoder",
    "CrossGatedFusion",
    "BoundaryAwareDecoder",
    "build_boundary_target",
    "compute_task_loss",
    "ProximityAffinityDistillation",
    "local_alignment_loss",
    "proximal_affinity_loss",
    "observation_support",
    "deterministic_fps",
    "spatial_distillation_weight",
    "affinity_distillation_weight",
]
