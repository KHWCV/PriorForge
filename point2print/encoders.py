"""Dual-path point-cloud encoders for Point2Print (Section 3.2)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, probability: float = 0.0):
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class ViTBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended = self.attention(normalized, normalized, normalized, need_weights=False)[0]
        x = x + self.drop_path(attended)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class ColorPointTokenEncoder(nn.Module):
    """Elevation-stratified point tokenization on the 32x32 teacher-aligned grid.

    Computes 8-channel per-stratum descriptors (5 geometric/density channels + 3 RGB
    channels), aggregates non-empty strata by point count into cell tokens, and
    returns the deterministic observation support map W_u (Eqs. 2-3 and Eq. 7).
    """

    def __init__(
        self,
        grid_size: int = 32,
        num_strata: int = 3,
        token_dim: int = 1024,
        flat_height_threshold_m: float = 0.6,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_strata = int(num_strata)
        self.flat_height_threshold_m = float(flat_height_threshold_m)
        self.stratum_mlp = nn.Sequential(
            nn.Linear(8, 128),
            nn.GELU(),
            nn.Linear(128, token_dim),
        )
        self.empty_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        points: torch.Tensor,
        colors: torch.Tensor,
        point_height_m: torch.Tensor,
        point_valid: torch.Tensor,
        height_span_m: torch.Tensor,
    ):
        batch_size = points.shape[0]
        num_cells = self.grid_size * self.grid_size

        xy = points[..., :2].clamp(0.0, 1.0)
        ix = (xy[..., 0] * self.grid_size).long().clamp(max=self.grid_size - 1)
        iy = (xy[..., 1] * self.grid_size).long().clamp(max=self.grid_size - 1)
        cell = iy * self.grid_size + ix

        height_fraction = (point_height_m / height_span_m[:, None].clamp_min(1e-3)).clamp(0.0, 1.0)
        stratum = (height_fraction * self.num_strata).long().clamp(max=self.num_strata - 1)
        is_flat = (height_span_m < self.flat_height_threshold_m)[:, None]
        stratum = torch.where(is_flat, torch.zeros_like(stratum), stratum)
        bin_index = cell + stratum * num_cells

        cell_center_x = (ix.to(points.dtype) + 0.5) / self.grid_size
        cell_center_y = (iy.to(points.dtype) + 0.5) / self.grid_size
        local_xy = torch.stack(
            (xy[..., 0] - cell_center_x, xy[..., 1] - cell_center_y), dim=-1
        ) * self.grid_size
        intra_stratum_h = torch.where(
            is_flat,
            torch.zeros_like(height_fraction),
            height_fraction * self.num_strata - stratum,
        )

        values = torch.cat(
            (
                local_xy,
                intra_stratum_h.unsqueeze(-1),
                colors,
                points[..., 2:3],
                torch.zeros_like(intra_stratum_h.unsqueeze(-1)),
            ),
            dim=-1,
        )
        valid_mask = point_valid.unsqueeze(-1)
        values = values * valid_mask

        num_bins = self.num_strata * num_cells
        sums = points.new_zeros(batch_size, num_bins, 8)
        sums.scatter_add_(1, bin_index.unsqueeze(-1).expand(-1, -1, 8), values)
        counts = points.new_zeros(batch_size, num_bins, 1)
        counts.scatter_add_(1, bin_index.unsqueeze(-1), valid_mask.to(points.dtype))

        means = sums / counts.clamp_min(1.0)
        means[..., 7] = (torch.log1p(counts[..., 0]) / 8.0).clamp(max=1.0)

        embedded = self.stratum_mlp(means) * (counts > 0)
        embedded = embedded.view(batch_size, self.num_strata, num_cells, -1)
        counts = counts.view(batch_size, self.num_strata, num_cells, 1)

        total_count = counts.sum(dim=1)
        tokens = (embedded * counts).sum(dim=1) / total_count.clamp_min(1.0)
        occupied = total_count > 0
        tokens = torch.where(occupied, tokens, self.empty_token.expand(batch_size, num_cells, -1))

        # Observation support weight W_u = 1[N_u > 0] * (1 - exp(-N_u / 4)) * (max_l n_{ul} / N_u)
        layer_concentration = counts.max(dim=1).values / total_count.clamp_min(1.0)
        support_weight = (1.0 - torch.exp(-total_count / 4.0)) * layer_concentration
        support_weight = support_weight * occupied.to(support_weight.dtype)

        return self.norm(tokens), support_weight.view(batch_size, 1, self.grid_size, self.grid_size)


class LightweightPointViT(nn.Module):
    """12-layer ViT-S backbone operating on the 32x32 point-driven token sequence."""

    def __init__(
        self,
        input_dim: int = 1024,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        grid_size: int = 32,
        output_dim: int = 256,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.input_projection = nn.Linear(input_dim, embed_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.grid_size ** 2, embed_dim)
        )
        drop_rates = torch.linspace(0.0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            ViTBlock(embed_dim, num_heads, mlp_ratio, rate) for rate in drop_rates
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, output_dim)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, point_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, _ = point_tokens.shape
        expected_tokens = self.grid_size ** 2
        if token_count != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} point tokens, received {token_count}."
            )
        x = self.input_projection(point_tokens) + self.position_embedding
        for block in self.blocks:
            x = block(x)
        x = self.output_projection(self.norm(x))
        return x.transpose(1, 2).reshape(batch_size, -1, self.grid_size, self.grid_size).contiguous()


class VoxelGeometryEncoder(nn.Module):
    """Color-invariant 3D voxel residual encoder with BEV projection (Eqs. 4-5)."""

    def __init__(
        self,
        xy_cells: int = 128,
        z_cells: int = 16,
        voxel_channels: int = 24,
        out_channels: int = 256,
    ):
        super().__init__()
        self.xy_cells = int(xy_cells)
        self.z_cells = int(z_cells)
        self.stem = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.Conv3d(16, voxel_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(voxel_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(voxel_channels, voxel_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(voxel_channels),
            nn.GELU(),
            nn.Conv3d(voxel_channels, voxel_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(voxel_channels),
        )
        self.project = nn.Sequential(
            nn.Conv2d(voxel_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            ConvBNReLU(out_channels, out_channels),
        )

    def forward(self, points: torch.Tensor, point_valid: torch.Tensor):
        batch_size = points.shape[0]
        gx = gy = self.xy_cells
        gz = self.z_cells

        xyz = points.clamp(0.0, 1.0)
        ix = torch.clamp((xyz[..., 0] * gx).long(), max=gx - 1)
        iy = torch.clamp((xyz[..., 1] * gy).long(), max=gy - 1)
        iz = torch.clamp((xyz[..., 2] * gz).long(), max=gz - 1)
        voxel_indices = iz * (gy * gx) + iy * gx + ix

        valid_mask = point_valid.unsqueeze(-1)
        point_values = torch.cat((xyz, torch.ones_like(xyz[..., :1])), dim=-1) * valid_mask
        num_voxels = gz * gy * gx

        values = points.new_zeros(batch_size, 4, num_voxels)
        values.scatter_add_(2, voxel_indices.unsqueeze(1).expand(-1, 4, -1), point_values.transpose(1, 2))

        counts = points.new_zeros(batch_size, 1, num_voxels)
        counts.scatter_add_(2, voxel_indices.unsqueeze(1), point_valid.unsqueeze(1).to(points.dtype))

        occupancy = counts > 0
        mean_xyz = values[:, :3] / counts.clamp_min(1.0)
        log_density = torch.log1p(counts).clamp(max=6.0) / 6.0
        voxel = torch.cat((mean_xyz, log_density), dim=1).view(batch_size, 4, gz, gy, gx)
        occupancy_3d = occupancy.view(batch_size, 1, gz, gy, gx)

        features = self.stem(voxel)
        features = F.gelu(features + self.refine(features))
        features = features.masked_fill(~occupancy_3d, 0.0)

        bev_features = features.amax(dim=2)
        planar_occupancy = occupancy_3d.any(dim=2)
        bev_features = self.project(bev_features) * planar_occupancy
        return bev_features, planar_occupancy.to(points.dtype)
