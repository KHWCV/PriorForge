"""Proximity Affinity Distillation (PAD) module (Section 3.3 & Algorithm 1)."""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_distillation_weight(
    update: int,
    max_weight: float = 0.10,
    warmup_updates: int = 1500,
) -> float:
    """Linear warmup schedule for local feature alignment weight lambda_S."""
    if warmup_updates <= 0:
        return float(max_weight)
    return float(max_weight) * min(1.0, float(update) / float(warmup_updates))


def affinity_distillation_weight(
    update: int,
    max_weight: float = 0.05,
    warmup_updates: int = 1500,
    ramp_end: int = 4499,
) -> float:
    """Staged linear schedule for proximal affinity weight lambda_A."""
    if update < warmup_updates:
        return 0.0
    if update >= ramp_end:
        return float(max_weight)
    return float(max_weight) * (update - warmup_updates) / (ramp_end - warmup_updates)


def observation_support(
    points: torch.Tensor,
    point_valid: torch.Tensor,
    spatial_weight: torch.Tensor,
    grid_size: int = 32,
    fine_grid: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute fine-grid planar occupancy ratio q_u and relational support s_u (Eq. 11)."""
    batch_size = points.shape[0]
    if fine_grid % grid_size != 0:
        raise ValueError("fine_grid must be divisible by grid_size.")
    ratio = fine_grid // grid_size

    xy = points[..., :2].clamp(0.0, 1.0)
    ix = (xy[..., 0] * fine_grid).long().clamp(max=fine_grid - 1)
    iy = (xy[..., 1] * fine_grid).long().clamp(max=fine_grid - 1)
    flat_index = iy * fine_grid + ix

    occupied = points.new_zeros(batch_size, fine_grid * fine_grid)
    occupied.scatter_add_(1, flat_index, point_valid.to(points.dtype))
    occupied = (occupied > 0).view(batch_size, 1, fine_grid, fine_grid).float()

    q_u = occupied.view(batch_size, 1, grid_size, ratio, grid_size, ratio).mean(dim=(3, 5))
    valid = spatial_weight > 0
    s_u = valid.float() * (0.25 + 0.75 * q_u)
    return s_u, q_u


def deterministic_fps(
    candidate_mask: torch.Tensor, limit: int, grid_size: Optional[int] = None
) -> torch.Tensor:
    """Deterministic greedy farthest-point sampling over 2D grid coordinates."""
    flat_mask = candidate_mask.flatten()
    indices = torch.nonzero(flat_mask, as_tuple=False).flatten()
    if indices.numel() <= limit:
        return indices
    if grid_size is None:
        width = candidate_mask.shape[-1] if candidate_mask.ndim == 2 else int(round(flat_mask.numel() ** 0.5))
    else:
        width = int(grid_size)
    y = torch.div(indices, width, rounding_mode="floor").float()
    x = (indices % width).float()
    coords = torch.stack((x, y), dim=1)

    first = torch.argmin(y * width + x)
    selected = [first]
    min_dist_sq = torch.full((indices.numel(),), float("inf"), device=candidate_mask.device)
    for _ in range(1, limit):
        delta = coords - coords[selected[-1]]
        min_dist_sq = torch.minimum(min_dist_sq, delta.square().sum(dim=1))
        selected.append(torch.argmax(min_dist_sq))
    return indices[torch.stack(selected)]


def local_alignment_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    spatial_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Observation-supported local feature cosine alignment loss L_S (Eqs. 6 & 8)."""
    if student_features.shape != teacher_features.shape or student_features.ndim != 4:
        raise ValueError("student_features and teacher_features must share [B, C, H, W] shape.")
    with torch.autocast(device_type=student_features.device.type, enabled=False):
        f_s = F.normalize(student_features.float(), p=2, dim=1, eps=eps)
        f_t = F.normalize(teacher_features.detach().float(), p=2, dim=1, eps=eps)
        weight = F.interpolate(
            spatial_weight.float(), size=student_features.shape[-2:], mode="area"
        ).clamp(0.0, 1.0)
        cosine = (f_s * f_t).sum(dim=1, keepdim=True)
        cosine_dist = (1.0 - cosine).clamp_min(0.0)
        return (cosine_dist * weight).sum() / weight.sum().clamp_min(1.0)


def proximal_affinity_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    points: torch.Tensor,
    point_valid: torch.Tensor,
    spatial_weight: torch.Tensor,
    instance_coverage: Sequence[torch.Tensor],
    ring_coverage: Sequence[torch.Tensor],
    instance_ids: Optional[Sequence[Sequence[int]]] = None,
    max_cells_per_set: int = 16,
    grid_size: int = 32,
    fine_grid: int = 128,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Building-centered proximal affinity distillation loss L_A (Eqs. 9-13).

    Transfers pairwise teacher cosine affinities within individual buildings and
    between each building and its dilated non-building surroundings, using
    two-level hierarchical averaging over valid relation types and valid instances.
    """
    if student_features.shape != teacher_features.shape or student_features.ndim != 4:
        raise ValueError("student_features and teacher_features must share [B, C, H, W] shape.")
    batch_size, _, height, width = student_features.shape
    if (height, width) != (grid_size, grid_size):
        raise ValueError("Feature map spatial dimensions must equal (grid_size, grid_size).")

    with torch.autocast(device_type=student_features.device.type, enabled=False):
        f_s = F.normalize(student_features.float(), p=2, dim=1, eps=1e-6).flatten(2)
        f_t = F.normalize(teacher_features.detach().float(), p=2, dim=1, eps=1e-6).flatten(2)

        support, q_u = observation_support(
            points, point_valid, spatial_weight, grid_size=grid_size, fine_grid=fine_grid
        )
        location_valid = spatial_weight > 0

        # Pairwise cosine affinity matrices a_S and a_T: [B, HW, HW]
        student_affinity = torch.bmm(f_s.transpose(1, 2), f_s)
        teacher_affinity = torch.bmm(f_t.transpose(1, 2), f_t)

        instance_losses: List[torch.Tensor] = []
        intra_values: List[torch.Tensor] = []
        context_values: List[torch.Tensor] = []
        valid_buildings = 0
        valid_relations = 0
        skipped_buildings = 0

        for b in range(batch_size):
            instances = instance_coverage[b]
            rings = ring_coverage[b]
            if instances.shape != rings.shape:
                raise ValueError("instance_coverage and ring_coverage must have identical shapes.")
            if instance_ids is not None and len(instance_ids[b]) != instances.shape[0]:
                raise ValueError("instance_ids length must match number of instances.")

            valid_flat = location_valid[b, 0].flatten()
            support_flat = support[b, 0].flatten()

            for m in range(instances.shape[0]):
                c_in = instances[m].flatten().float()
                c_out = rings[m].flatten().float()

                building_candidates = (c_in > 0) & valid_flat
                ring_candidates = (c_out > 0) & valid_flat

                building_idx = deterministic_fps(
                    building_candidates, max_cells_per_set, grid_size=grid_size
                )
                ring_idx = deterministic_fps(
                    ring_candidates, max_cells_per_set, grid_size=grid_size
                )

                if building_idx.numel() == 0 and ring_idx.numel() == 0:
                    skipped_buildings += 1
                    continue

                relation_losses: List[torch.Tensor] = []

                # Intra-building pairs E_m^{in}: {(u, v) in B_hat x B_hat | u < v}
                if building_idx.numel() >= 2:
                    left, right = torch.triu_indices(
                        building_idx.numel(),
                        building_idx.numel(),
                        offset=1,
                        device=student_features.device,
                    )
                    u, v = building_idx[left], building_idx[right]
                    pair_weight = support_flat[u] * support_flat[v] * c_in[u] * c_in[v]
                    good = pair_weight > 0
                    if good.any():
                        err = F.smooth_l1_loss(
                            student_affinity[b, u[good], v[good]],
                            teacher_affinity[b, u[good], v[good]],
                            beta=beta,
                            reduction="none",
                        )
                        val = (err * pair_weight[good]).sum() / pair_weight[good].sum().clamp_min(1e-12)
                        relation_losses.append(val)
                        intra_values.append(val.detach())
                        valid_relations += int(good.sum())

                # Building-to-surrounding pairs E_m^{out}: {(u, v) in B_hat x N_hat | u != v}
                if building_idx.numel() > 0 and ring_idx.numel() > 0:
                    u = building_idx[:, None].expand(-1, ring_idx.numel()).reshape(-1)
                    v = ring_idx[None, :].expand(building_idx.numel(), -1).reshape(-1)
                    pair_weight = support_flat[u] * support_flat[v] * c_in[u] * c_out[v]
                    good = (pair_weight > 0) & (u != v)
                    if good.any():
                        err = F.smooth_l1_loss(
                            student_affinity[b, u[good], v[good]],
                            teacher_affinity[b, u[good], v[good]],
                            beta=beta,
                            reduction="none",
                        )
                        val = (err * pair_weight[good]).sum() / pair_weight[good].sum().clamp_min(1e-12)
                        relation_losses.append(val)
                        context_values.append(val.detach())
                        valid_relations += int(good.sum())

                if relation_losses:
                    instance_losses.append(torch.stack(relation_losses).mean())
                    valid_buildings += 1
                else:
                    skipped_buildings += 1

        if instance_losses:
            loss_a = torch.stack(instance_losses).mean()
        else:
            loss_a = student_features.float().sum() * 0.0

        stats: Dict[str, object] = {
            "intra_loss": torch.stack(intra_values).mean() if intra_values else loss_a.detach() * 0.0,
            "context_loss": torch.stack(context_values).mean() if context_values else loss_a.detach() * 0.0,
            "valid_buildings": valid_buildings,
            "valid_relations": valid_relations,
            "skipped_buildings": skipped_buildings,
            "support_mean": support.mean().detach(),
            "q_mean": q_u.mean().detach(),
        }
        return loss_a, stats


class ProximityAffinityDistillation(nn.Module):
    """Combined PAD objective: L_PAD = lambda_S * L_S + lambda_A * L_A (Eq. 14)."""

    def __init__(
        self,
        max_cells_per_set: int = 16,
        grid_size: int = 32,
        fine_grid: int = 128,
        beta: float = 1.0,
    ):
        super().__init__()
        self.max_cells_per_set = int(max_cells_per_set)
        self.grid_size = int(grid_size)
        self.fine_grid = int(fine_grid)
        self.beta = float(beta)

    def forward(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
        points: torch.Tensor,
        point_valid: torch.Tensor,
        spatial_weight: torch.Tensor,
        instance_coverage: Sequence[torch.Tensor],
        ring_coverage: Sequence[torch.Tensor],
        lambda_s: float = 0.10,
        lambda_a: float = 0.05,
        instance_ids: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        loss_s = local_alignment_loss(student_features, teacher_features, spatial_weight)
        loss_a, stats = proximal_affinity_loss(
            student_features=student_features,
            teacher_features=teacher_features,
            points=points,
            point_valid=point_valid,
            spatial_weight=spatial_weight,
            instance_coverage=instance_coverage,
            ring_coverage=ring_coverage,
            instance_ids=instance_ids,
            max_cells_per_set=self.max_cells_per_set,
            grid_size=self.grid_size,
            fine_grid=self.fine_grid,
            beta=self.beta,
        )
        total_pad = float(lambda_s) * loss_s + float(lambda_a) * loss_a
        stats["loss_s"] = loss_s.detach()
        stats["loss_a"] = loss_a.detach()
        stats["loss_pad"] = total_pad.detach()
        return total_pad, stats
