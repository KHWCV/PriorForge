# Point2Print

**Unlocking Vision Foundation Priors via Proximity Affinity Distillation for Domain-Generalized Building Footprint Extraction from ALS Point Clouds**

Kuihao Wang<sup>a,b,&dagger;</sup>, Yujun Liu<sup>a,c,&dagger;</sup>, Ruisheng Wang<sup>a,d,*</sup>, Zikai Wei<sup>a</sup>, Jialu Sui<sup>c</sup>, Hongsheng Zhang<sup>c</sup>, and Yibin Tian<sup>e</sup>

<sup>a</sup> School of Architecture and Urban Planning, Shenzhen University, Shenzhen, China  
<sup>b</sup> Intelligent Computing Center, Shenzhen University, Shenzhen, China  
<sup>c</sup> Department of Geography, The University of Hong Kong, Hong Kong, China  
<sup>d</sup> State Key Laboratory of Subtropical Building and Urban Science, Shenzhen University, Shenzhen, China  
<sup>e</sup> College of Mechatronics and Control Engineering, Shenzhen University, Shenzhen, China  
<sup>&dagger;</sup> Equal contribution &nbsp;|&nbsp; <sup>*</sup> Corresponding author (`ruiswang@szu.edu.cn`)

---

## Release Status

> **Core Code Preview (Under Review):**  
> This repository currently provides the core model architecture (**dual-path ALS point-cloud student**) and the **Proximity Affinity Distillation (PAD)** implementation of **Point2Print**, together with the paper hyperparameters and a self-contained forward/backward verification script.  
> Full training/evaluation pipelines, curated target-domain evaluation manifests, and pretrained checkpoints will be released upon paper acceptance.

---

## Overview

![Point2Print Architecture](assets/architecture.png)

**Point2Print** is a 2D-to-3D distillation framework that unlocks 2D vision foundation model (VFM) priors for domain-generalized building footprint extraction directly from raw airborne laser scanning (ALS) point clouds:

- **Dual-Path Point-Cloud Student (`Point2PrintStudent`)**: Combines a point-driven visual branch (`ColorPointTokenEncoder` + 12-layer `LightweightPointViT` ViT-S) with a parallel color-invariant 3D voxel geometry branch (`VoxelGeometryEncoder`), fused via occupancy-aware multi-scale Cross-Gated Fusion (`CrossGatedFusion`) and decoded by a Boundary-Aware Decoder (`BoundaryAwareDecoder`).
- **Proximity Affinity Distillation (`ProximityAffinityDistillation`, PAD)**: Operates solely during training using a frozen pretrained 2D VFM teacher (DINOv3 ViT-L/16):
  1. **Observation-supported local feature alignment ($\mathcal{L}_{\mathrm{S}}$)**: Weights cell-wise cosine distance by deterministic spatial support $W_u$ combining point count saturation and vertical stratum concentration.
  2. **Building-centered proximal affinity transfer ($\mathcal{L}_{\mathrm{A}}$)**: Distills pairwise teacher cosine affinities within individual buildings and between buildings and their dilated non-building surroundings using deterministic farthest-point sampling (FPS), fine-grid planar support $s_u$, soft area coverage, and two-level hierarchical averaging.
- **Zero Additional Inference Overhead**: The teacher and PAD are removed at inference, enabling direct raw point-cloud execution at **0.0918 s/tile (642.5 km²/h)** without RGB projection—and remaining color-resilient on RGB-free ALS surveys.

---

## Repository Structure

```text
Point2Print/
├── assets/
│   └── architecture.png             # Overview of the Point2Print architecture (Fig. 2)
├── configs/
│   └── point2print_vits_pad.json    # Core architecture, PAD, and training hyperparameters
├── point2print/
│   ├── __init__.py
│   ├── encoders.py                  # Elevation-stratified point tokenizer, ViT-S, 3D voxel encoder
│   ├── fusion.py                    # Occupancy-aware multi-scale Cross-Gated Fusion (CGF)
│   ├── decoder.py                   # Boundary-Aware Decoder (BAR) and task losses
│   ├── model.py                     # Complete dual-path Point2Print student network
│   └── pad.py                       # Proximity Affinity Distillation (PAD: L_S, L_A, Algorithm 1)
├── scripts/
│   └── verify_forward.py            # Synthetic-tensor forward, RGB-free, and PAD backward check
├── LICENSE                          # MIT License
├── README.md
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies

Install PyTorch for your platform (the paper uses PyTorch 2.5.1 with CUDA 12.1), then install the minimal core requirements:

```bash
pip install -r requirements.txt
```

### 2. Verify Core Model & PAD Distillation

Run the self-contained verification script (works on CPU or CUDA without external datasets or teacher weights):

```bash
python scripts/verify_forward.py
```

This checks:
1. Dual-path student inference on raw point clouds with RGB attributes;
2. RGB-free inference (`colors=None`, automatic neutral `0.5` fallback);
3. Training-time PAD loss ($\mathcal{L}_{\mathrm{S}}$ and $\mathcal{L}_{\mathrm{A}}$) + task loss ($\mathcal{L}_{\mathrm{seg}} + \lambda_{\mathrm{b}}\mathcal{L}_{\mathrm{boundary}}$) + gradient flow and teacher stop-gradient verification.

### 3. Minimal Usage Example

```python
import json
import torch
from point2print import Point2PrintStudent, ProximityAffinityDistillation

config = json.load(open("configs/point2print_vits_pad.json"))
student = Point2PrintStudent.from_config(config).eval()

# Inference directly on raw ALS point clouds (set colors=None for RGB-free surveys)
with torch.no_grad():
    outputs = student(
        points=points,                 # [B, N, 3] normalized to [0, 1]
        point_valid=point_valid,       # [B, N] bool mask
        point_height_m=point_height_m, # [B, N] height above 2nd percentile (m)
        height_span_m=height_span_m,   # [B] 98th - 2nd percentile span (m)
        colors=None,                   # optional [B, N, 3] in [0, 1]
    )
mask_logits = outputs["seg"]           # [B, 2, 512, 512]
boundary_logits = outputs["boundary"]  # [B, 1, 512, 512]
```

---

## Main Results

### In-Domain Performance (PCFootprint Mainland)

| Method | mAP (%) | AP<sub>50</sub> (%) | AP<sub>75</sub> (%) | AR (%) | Time (s/tile) &darr; | Throughput (km²/h) &uarr; |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MFNet | 49.80 | 76.10 | 57.80 | 54.10 | 3.858 | 15.29 |
| GeoBE | 53.30 | 79.40 | 61.40 | 57.00 | 3.878 | 15.21 |
| **Point2Print (Ours)** | **58.10** | **82.20** | **67.40** | **62.00** | **0.0918** | **642.5** |

### Zero-Shot Cross-Domain Generalization (Building IoU, %)

| Method | PCFootprint Islands (RGB) | Map2ImLas (RGB) | DALES 2 (No RGB) | Denver-3DEP (No RGB) | *P*<sup>3</sup> (No RGB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GeoBE | 73.58 | 27.03 | 5.16 | 0.76 | 6.08 |
| MFNet | 70.21 | 32.24 | 30.30 | 9.47 | 25.49 |
| **Point2Print (Ours)** | **76.23** | **40.12** | **53.32** | **47.50** | **43.24** |

---

## Citation

If you find **Point2Print** useful in your research, please consider citing:

```bibtex
@article{wang2026point2print,
  title   = {Unlocking Vision Foundation Priors via Proximity Affinity Distillation for Domain-Generalized Building Footprint Extraction from ALS Point Clouds},
  author  = {Wang, Kuihao and Liu, Yujun and Wang, Ruisheng and Wei, Zikai and Sui, Jialu and Zhang, Hongsheng and Tian, Yibin},
  journal = {GIScience \& Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
