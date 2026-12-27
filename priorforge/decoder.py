"""Boundary-aware decoder (BAR) and task supervision losses (Section 3.2 & 3.4)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(),
        )


class ConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )


class Conv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        bias: bool = False,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                bias=bias,
            )
        )


class SeparableConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        )


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        drop: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, bias=True)
        self.act = nn.ReLU6()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, bias=True)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class GlobalLocalAttention(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 16, window_size: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.ws = window_size
        self.qkv = Conv(dim, 3 * dim, kernel_size=1)
        self.local1 = ConvBN(dim, dim, kernel_size=3)
        self.local2 = ConvBN(dim, dim, kernel_size=1)
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)
        self.attn_x = nn.AvgPool2d(
            (window_size, 1), stride=1, padding=(window_size // 2 - 1, 0)
        )
        self.attn_y = nn.AvgPool2d(
            (1, window_size), stride=1, padding=(0, window_size // 2 - 1)
        )
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flat = torch.flatten(coords, 1)
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative.sum(-1))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_w = (-width) % self.ws
        pad_h = (-height) % self.ws
        if pad_w or pad_h:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        local = self.local2(x) + self.local1(x)
        x = self._pad(x)
        _, _, padded_h, padded_w = x.shape
        q, k, v = rearrange(
            self.qkv(x),
            "b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d",
            h=self.num_heads,
            d=channels // self.num_heads,
            hh=padded_h // self.ws,
            ww=padded_w // self.ws,
            qkv=3,
            ws1=self.ws,
            ws2=self.ws,
        )
        dots = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.relative_position_bias_table[self.relative_position_index.flatten()]
        bias = bias.view(self.ws * self.ws, self.ws * self.ws, self.num_heads)
        dots = dots + bias.permute(2, 0, 1).unsqueeze(0)
        attn = rearrange(
            dots.softmax(dim=-1) @ v,
            "(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)",
            b=batch,
            hh=padded_h // self.ws,
            ww=padded_w // self.ws,
            h=self.num_heads,
            d=channels // self.num_heads,
            ws1=self.ws,
            ws2=self.ws,
        )[:, :, :height, :width]
        out = self.attn_x(F.pad(attn, (0, 0, 0, 1), mode="reflect"))
        out = out + self.attn_y(F.pad(attn, (0, 1, 0, 0), mode="reflect"))
        out = self.proj(F.pad(out + local, (0, 1, 0, 1), mode="reflect"))
        return out[:, :, :height, :width]


class DecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        window_size: int = 8,
    ):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = GlobalLocalAttention(dim, num_heads=num_heads, window_size=window_size)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dim)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class WeightedFusion(nn.Module):
    def __init__(self, in_channels: int = 256, decode_channels: int = 64):
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.eps = 1e-8
        self.post_conv = ConvBNReLU(decode_channels, decode_channels)

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        weights = F.relu(self.weights)
        weights = weights / (weights.sum() + self.eps)
        return self.post_conv(weights[0] * self.pre_conv(res.contiguous()) + weights[1] * x)


class FeatureRefinementHead(nn.Module):
    def __init__(self, in_channels: int = 256, decode_channels: int = 64):
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.post_conv = ConvBNReLU(decode_channels, decode_channels)
        self.pa = nn.Sequential(
            nn.Conv2d(decode_channels, decode_channels, 3, padding=1, groups=decode_channels),
            nn.Sigmoid(),
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Conv(decode_channels, decode_channels // 16, 1),
            nn.ReLU6(),
            Conv(decode_channels // 16, decode_channels, 1),
            nn.Sigmoid(),
        )
        self.shortcut = ConvBN(decode_channels, decode_channels, 1)
        self.proj = SeparableConvBN(decode_channels, decode_channels, 3)
        self.act = nn.ReLU6()

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        weights = F.relu(self.weights)
        weights = weights / (weights.sum() + 1e-8)
        x = self.post_conv(weights[0] * self.pre_conv(res.contiguous()) + weights[1] * x)
        shortcut = self.shortcut(x)
        x = self.pa(x) * x + self.ca(x) * x
        return self.act(self.proj(x) + shortcut)


class BoundaryAwareDecoder(nn.Module):
    """Top-down multi-scale decoder with Boundary-Aware Refinement (BAR, Eq. 7)."""

    def __init__(
        self,
        encoder_channels=(256, 256, 256, 256),
        decode_channels: int = 64,
        dropout: float = 0.1,
        window_size: int = 8,
        num_classes: int = 2,
    ):
        super().__init__()
        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, 1)
        self.b4 = DecoderBlock(decode_channels, num_heads=8, window_size=window_size)
        self.p3 = WeightedFusion(encoder_channels[-2], decode_channels)
        self.b3 = DecoderBlock(decode_channels, num_heads=8, window_size=window_size)
        self.p2 = WeightedFusion(encoder_channels[-3], decode_channels)
        self.b2 = DecoderBlock(decode_channels, num_heads=8, window_size=window_size)
        self.p1 = FeatureRefinementHead(encoder_channels[-4], decode_channels)
        self.low_level_proj = ConvBNReLU(encoder_channels[-4], decode_channels, kernel_size=1)
        self.boundary_fuse = ConvBNReLU(decode_channels * 2, decode_channels)
        self.boundary_head = Conv(decode_channels, 1, kernel_size=1, bias=True)
        self.edge_refine = nn.Sequential(
            ConvBNReLU(decode_channels * 3, decode_channels),
            ConvBNReLU(decode_channels, decode_channels),
        )
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decode_channels, decode_channels),
            nn.Dropout2d(p=dropout, inplace=True),
            Conv(decode_channels, num_classes, kernel_size=1),
        )

    def forward(
        self,
        res1: torch.Tensor,
        res2: torch.Tensor,
        res3: torch.Tensor,
        res4: torch.Tensor,
        height: int,
        width: int,
        return_boundary: bool = False,
    ):
        x = self.b4(self.pre_conv(res4))
        x = self.b3(self.p3(x, res3))
        x = self.b2(self.p2(x, res2))
        x = self.p1(x, res1)
        low_level = self.low_level_proj(res1)
        boundary_feat = self.boundary_fuse(torch.cat((x, low_level), dim=1))
        boundary_logits = self.boundary_head(boundary_feat)
        x = self.edge_refine(
            torch.cat((x, low_level, x * torch.sigmoid(boundary_logits)), dim=1)
        )
        seg_logits = F.interpolate(
            self.segmentation_head(x),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        if return_boundary:
            upsampled_boundary = F.interpolate(
                boundary_logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            return seg_logits, upsampled_boundary
        return seg_logits


def build_boundary_target(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Morphological boundary target Y_bdry from binary mask Y_seg (Eq. 8)."""
    mask_f = mask.float().unsqueeze(1)
    dilated = F.max_pool2d(mask_f, kernel_size, stride=1, padding=kernel_size // 2)
    eroded = -F.max_pool2d(-mask_f, kernel_size, stride=1, padding=kernel_size // 2)
    return (dilated - eroded > 0).float()


def compute_task_loss(
    seg_logits: torch.Tensor,
    boundary_logits: torch.Tensor,
    mask: torch.Tensor,
    boundary_weight: float = 0.15,
    boundary_kernel_size: int = 3,
):
    """Joint footprint mask cross-entropy and boundary BCE loss (Eqs. 15-17)."""
    seg_loss = F.cross_entropy(seg_logits, mask)
    boundary_target = build_boundary_target(mask, kernel_size=boundary_kernel_size)
    boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target)
    total_task_loss = seg_loss + float(boundary_weight) * boundary_loss
    return total_task_loss, {"seg_loss": seg_loss.detach(), "boundary_loss": boundary_loss.detach()}
