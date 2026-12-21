"""Self-contained sanity check for Point2Print student inference and PAD distillation.

Runs on synthetic ALS point-cloud tensors (CPU or CUDA) without requiring external
datasets or pretrained teacher weights:
  1. Dual-path student inference with per-point RGB attributes.
  2. Dual-path student inference without RGB attributes (neutral 0.5 fallback).
  3. Training-time Proximity Affinity Distillation (PAD) + task loss + backward pass.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from point2print import (  # noqa: E402
    Point2PrintStudent,
    ProximityAffinityDistillation,
    affinity_distillation_weight,
    compute_task_loss,
    spatial_distillation_weight,
)


def make_synthetic_batch(batch_size: int = 2, num_points: int = 4096, device: torch.device = torch.device("cpu")):
    torch.manual_seed(42)
    points = torch.rand(batch_size, num_points, 3, device=device)
    colors = torch.rand(batch_size, num_points, 3, device=device)
    height_span_m = torch.tensor([18.5, 12.0][:batch_size], device=device)
    point_height_m = points[..., 2] * height_span_m[:, None]
    point_valid = torch.ones(batch_size, num_points, dtype=torch.bool, device=device)
    mask = torch.zeros(batch_size, 512, 512, dtype=torch.long, device=device)
    mask[:, 128:256, 128:256] = 1
    mask[:, 300:364, 300:364] = 1

    # Synthetic soft coverage maps on the 32x32 teacher lattice (2 buildings per tile)
    instance_coverage = []
    ring_coverage = []
    for _ in range(batch_size):
        inst = torch.zeros(2, 32, 32, device=device)
        ring = torch.zeros(2, 32, 32, device=device)
        inst[0, 8:16, 8:16] = 1.0
        ring[0, 6:18, 6:18] = 1.0
        ring[0, 8:16, 8:16] = 0.0
        inst[1, 19:23, 19:23] = 0.85
        ring[1, 17:25, 17:25] = 0.75
        ring[1, 19:23, 19:23] = 0.0
        instance_coverage.append(inst)
        ring_coverage.append(ring)

    return {
        "points": points,
        "colors": colors,
        "point_height_m": point_height_m,
        "height_span_m": height_span_m,
        "point_valid": point_valid,
        "mask": mask,
        "instance_coverage": instance_coverage,
        "ring_coverage": ring_coverage,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify Point2Print core modules and PAD loss.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    config_path = REPO_ROOT / "configs" / "point2print_vits_pad.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = Point2PrintStudent.from_config(config).to(device)
    pad_cfg = config["pad"]
    pad_criterion = ProximityAffinityDistillation(
        max_cells_per_set=int(pad_cfg["max_cells_per_set"]),
        grid_size=int(config["model"]["grid_size"]),
        fine_grid=int(config["data"]["voxel_xy_cells"]),
        beta=float(pad_cfg["smooth_l1_beta"]),
    )

    vit_params = sum(p.numel() for p in model.visual_backbone.parameters()) / 1e6
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Device: {device}")
    print(f"Visual backbone (ViT-S) parameters: {vit_params:.2f} M")
    print(f"Total student parameters (incl. training-only distill_proj): {total_params:.2f} M")

    batch = make_synthetic_batch(batch_size=2, num_points=4096, device=device)

    # 1. Inference with per-point RGB
    model.eval()
    with torch.no_grad():
        out_rgb = model(
            points=batch["points"],
            point_valid=batch["point_valid"],
            point_height_m=batch["point_height_m"],
            height_span_m=batch["height_span_m"],
            colors=batch["colors"],
        )
    assert out_rgb["seg"].shape == (2, 2, 512, 512)
    assert out_rgb["boundary"].shape == (2, 1, 512, 512)
    print("[PASS] Inference with RGB:", tuple(out_rgb["seg"].shape), tuple(out_rgb["boundary"].shape))

    # 2. Inference without RGB (neutral 0.5 fallback)
    with torch.no_grad():
        out_no_rgb = model(
            points=batch["points"],
            point_valid=batch["point_valid"],
            point_height_m=batch["point_height_m"],
            height_span_m=batch["height_span_m"],
            colors=None,
        )
    assert out_no_rgb["seg"].shape == (2, 2, 512, 512)
    assert torch.isfinite(out_no_rgb["seg"]).all()
    print("[PASS] Inference without RGB:", tuple(out_no_rgb["seg"].shape))

    # 3. Training step with PAD + task loss + backward verification
    model.train()
    outputs = model(
        points=batch["points"],
        point_valid=batch["point_valid"],
        point_height_m=batch["point_height_m"],
        height_span_m=batch["height_span_m"],
        colors=batch["colors"],
        return_distill_features=True,
    )
    teacher_features = torch.randn(
        2, config["model"]["teacher_dim"], 32, 32, device=device, requires_grad=True
    )

    update_step = 3000
    lam_s = spatial_distillation_weight(
        update_step, pad_cfg["lambda_s_max"], pad_cfg["lambda_s_warmup_updates"]
    )
    lam_a = affinity_distillation_weight(
        update_step,
        pad_cfg["lambda_a_max"],
        pad_cfg["lambda_a_warmup_updates"],
        pad_cfg["lambda_a_ramp_end_update"],
    )

    task_loss, task_stats = compute_task_loss(
        outputs["seg"],
        outputs["boundary"],
        batch["mask"],
        boundary_weight=float(config["training"]["boundary_loss_weight"]),
        boundary_kernel_size=int(config["training"]["boundary_kernel_size"]),
    )
    pad_loss, pad_stats = pad_criterion(
        student_features=outputs["distill_features"],
        teacher_features=teacher_features,
        points=batch["points"],
        point_valid=batch["point_valid"],
        spatial_weight=outputs["support_weight"],
        instance_coverage=batch["instance_coverage"],
        ring_coverage=batch["ring_coverage"],
        lambda_s=lam_s,
        lambda_a=lam_a,
    )
    total_loss = task_loss + pad_loss
    assert torch.isfinite(total_loss)
    total_loss.backward()

    # Stop-gradient check on teacher features
    assert teacher_features.grad is None, "Teacher features must not receive gradients."
    student_grads_ok = any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert student_grads_ok

    print(
        f"[PASS] Training + PAD backward (update={update_step}): "
        f"L_total={total_loss.item():.4f}, L_task={task_loss.item():.4f} "
        f"(seg={task_stats['seg_loss'].item():.4f}, bdry={task_stats['boundary_loss'].item():.4f}), "
        f"L_PAD={pad_loss.item():.4f} "
        f"(L_S={pad_stats['loss_s'].item():.4f}, L_A={pad_stats['loss_a'].item():.4f}, "
        f"valid_buildings={pad_stats['valid_buildings']}, valid_relations={pad_stats['valid_relations']})"
    )


if __name__ == "__main__":
    main()
