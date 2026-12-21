"""Point2Print dual-path point-cloud student network (Section 3.1 & 3.2)."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import BoundaryAwareDecoder
from .encoders import ColorPointTokenEncoder, LightweightPointViT, VoxelGeometryEncoder
from .fusion import CrossGatedFusion


class Norm2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class Point2PrintStudent(nn.Module):
    """Dual-path ALS point-cloud student for domain-generalized footprint extraction.

    Inference operates directly on raw ALS point clouds without the 2D VFM teacher
    or RGB rasterization. When per-point RGB attributes are absent, passing
    ``colors=None`` automatically fills neutral RGB values (0.5, 0.5, 0.5).
    """

    def __init__(
        self,
        grid_size: int = 32,
        num_strata: int = 3,
        flat_height_threshold_m: float = 0.6,
        token_dim: int = 1024,
        vit_embed_dim: int = 384,
        vit_depth: int = 12,
        vit_num_heads: int = 6,
        vit_mlp_ratio: float = 4.0,
        vit_drop_path_rate: float = 0.1,
        visual_dim: int = 256,
        teacher_dim: int = 1024,
        voxel_xy_cells: int = 128,
        voxel_z_cells: int = 16,
        voxel_channels: int = 24,
        decode_channels: int = 64,
        num_classes: int = 2,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.visual_dim = int(visual_dim)
        self.teacher_dim = int(teacher_dim)

        # Point-driven visual branch (E_V)
        self.point_tokenizer = ColorPointTokenEncoder(
            grid_size=self.grid_size,
            num_strata=num_strata,
            token_dim=token_dim,
            flat_height_threshold_m=flat_height_threshold_m,
        )
        self.visual_backbone = LightweightPointViT(
            input_dim=token_dim,
            embed_dim=vit_embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            mlp_ratio=vit_mlp_ratio,
            drop_path_rate=vit_drop_path_rate,
            grid_size=self.grid_size,
            output_dim=self.visual_dim,
        )
        # Training-only projection from student visual dim D to teacher dim C (F_S)
        self.distill_proj = nn.Conv2d(self.visual_dim, self.teacher_dim, kernel_size=1)

        # Four-scale visual feature pyramid (128^2, 64^2, 32^2, 16^2)
        self.fpn1x = nn.Sequential(
            nn.ConvTranspose2d(self.visual_dim, self.visual_dim, kernel_size=2, stride=2),
            Norm2d(self.visual_dim),
            nn.GELU(),
            nn.ConvTranspose2d(self.visual_dim, self.visual_dim, kernel_size=2, stride=2),
        )
        self.fpn2x = nn.ConvTranspose2d(self.visual_dim, self.visual_dim, kernel_size=2, stride=2)
        self.fpn3x = nn.Identity()
        self.fpn4x = nn.MaxPool2d(kernel_size=2, stride=2)

        # Color-invariant 3D geometry branch (E_X)
        self.geometry_encoder = VoxelGeometryEncoder(
            xy_cells=voxel_xy_cells,
            z_cells=voxel_z_cells,
            voxel_channels=voxel_channels,
            out_channels=self.visual_dim,
        )

        # Multi-scale Cross-Gated Fusion (G) and Boundary-Aware Decoder (D)
        self.fusions = nn.ModuleList(CrossGatedFusion(self.visual_dim) for _ in range(4))
        self.decoder = BoundaryAwareDecoder(
            encoder_channels=(self.visual_dim,) * 4,
            decode_channels=decode_channels,
            dropout=0.1,
            window_size=8,
            num_classes=num_classes,
        )

    @classmethod
    def from_config(cls, config: Dict) -> "Point2PrintStudent":
        model_cfg = config["model"]
        data_cfg = config["data"]
        return cls(
            grid_size=int(model_cfg.get("grid_size", 32)),
            num_strata=int(model_cfg.get("point_height_strata", 3)),
            flat_height_threshold_m=float(model_cfg.get("flat_height_threshold_m", 0.6)),
            token_dim=int(model_cfg.get("token_dim", 1024)),
            vit_embed_dim=int(model_cfg.get("vit_embed_dim", 384)),
            vit_depth=int(model_cfg.get("vit_depth", 12)),
            vit_num_heads=int(model_cfg.get("vit_num_heads", 6)),
            vit_mlp_ratio=float(model_cfg.get("vit_mlp_ratio", 4.0)),
            vit_drop_path_rate=float(model_cfg.get("vit_drop_path_rate", 0.1)),
            visual_dim=int(model_cfg.get("visual_dim", 256)),
            teacher_dim=int(model_cfg.get("teacher_dim", 1024)),
            voxel_xy_cells=int(data_cfg.get("voxel_xy_cells", 128)),
            voxel_z_cells=int(data_cfg.get("voxel_z_cells", 16)),
            voxel_channels=int(model_cfg.get("voxel_channels", 24)),
            decode_channels=int(model_cfg.get("decode_channels", 64)),
            num_classes=int(model_cfg.get("num_classes", 2)),
        )

    def encode_visual(
        self,
        points: torch.Tensor,
        point_valid: torch.Tensor,
        point_height_m: torch.Tensor,
        height_span_m: torch.Tensor,
        colors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run E_V on raw point clouds; fills neutral RGB 0.5 when colors is None."""
        if colors is None:
            colors = torch.full_like(points, 0.5)
        patch_tokens, support_weight = self.point_tokenizer(
            points, colors, point_height_m, point_valid, height_span_m
        )
        visual_features = self.visual_backbone(patch_tokens)
        return visual_features, support_weight

    def project_for_distillation(self, visual_features: torch.Tensor) -> torch.Tensor:
        """Map pre-fusion visual features V (D) to teacher feature space F_S (C)."""
        return self.distill_proj(visual_features)

    def fuse_and_decode(
        self,
        visual_features: torch.Tensor,
        points: torch.Tensor,
        point_valid: torch.Tensor,
        output_size: Tuple[int, int] = (512, 512),
    ) -> Dict[str, torch.Tensor]:
        out_h, out_w = output_size
        visual_pyramid = (
            self.fpn1x(visual_features),
            self.fpn2x(visual_features),
            self.fpn3x(visual_features),
            self.fpn4x(visual_features),
        )
        base_geometry, base_occupancy = self.geometry_encoder(points, point_valid)

        fused_pyramid = []
        for visual_scale, fusion in zip(visual_pyramid, self.fusions):
            scale_hw = visual_scale.shape[-2:]
            geom_scale = F.interpolate(
                base_geometry, size=scale_hw, mode="bilinear", align_corners=False
            )
            occ_scale = F.interpolate(base_occupancy, size=scale_hw, mode="nearest")
            fused_pyramid.append(fusion(visual_scale, geom_scale, occ_scale))

        seg_logits, boundary_logits = self.decoder(
            *fused_pyramid, out_h, out_w, return_boundary=True
        )
        return {
            "seg": seg_logits[..., :out_h, :out_w],
            "boundary": boundary_logits[..., :out_h, :out_w],
        }

    def forward(
        self,
        points: torch.Tensor,
        point_valid: torch.Tensor,
        point_height_m: torch.Tensor,
        height_span_m: torch.Tensor,
        colors: Optional[torch.Tensor] = None,
        output_size: Tuple[int, int] = (512, 512),
        return_distill_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        visual_features, support_weight = self.encode_visual(
            points=points,
            point_valid=point_valid,
            point_height_m=point_height_m,
            height_span_m=height_span_m,
            colors=colors,
        )
        outputs = self.fuse_and_decode(
            visual_features=visual_features,
            points=points,
            point_valid=point_valid,
            output_size=output_size,
        )
        outputs["support_weight"] = support_weight
        if return_distill_features:
            outputs["visual_features"] = visual_features
            outputs["distill_features"] = self.project_for_distillation(visual_features)
        return outputs
