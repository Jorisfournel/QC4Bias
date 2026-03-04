"""
DINOv2 segmentation backend.

DINOv2 (Oquab et al., 2023) uses ViT with patch_size=14, so its output stride
is 14 — not a power of 2. This makes it incompatible with SMP's DPT/UPerNet
decoders (which assume power-of-2 strides). This module provides a self-
contained wrapper that:

  1. Loads DINOv2 via timm (no external registry needed).
  2. Extracts spatial patch tokens from the last ViT block.
  3. Reshapes them to a 2D feature map (H/14 × W/14).
  4. Applies a lightweight convolutional head.
  5. Bilinear-upsamples to the input resolution.

Supported backbones (timm names):
  vit_small_patch14_dinov2.lvd142m  — ViT-S/14  (~22 M params)
  vit_base_patch14_dinov2.lvd142m   — ViT-B/14  (~86 M params)  ← default
  vit_large_patch14_dinov2.lvd142m  — ViT-L/14  (~307 M params)

target_size must be a multiple of 14.
Recommended: 196 (= 14 × 14 patches) — close to the pipeline's native 128.

I/O contract (same as all other models in this project):
  input  (B, 3, target_size, target_size)  float [0, 1]
  output (B, n_classes, target_size, target_size)  logits (before softmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None

PATCH_SIZE = 14  # all DINOv2 variants use patch_size=14


class DINOv2Seg(nn.Module):
    """
    DINOv2 backbone + lightweight convolutional segmentation decoder.

    Parameters
    ----------
    model_name : str
        timm model name, e.g. "vit_base_patch14_dinov2.lvd142m".
    n_classes : int
        Number of segmentation output classes.
    target_size : int
        Spatial input/output resolution (must be a multiple of 14).
    pretrained : bool
        Whether to load pretrained DINOv2 weights from timm.
    freeze_backbone : bool
        If True, freeze all backbone parameters (only train the head).
    """

    def __init__(
        self,
        model_name="vit_base_patch14_dinov2.lvd142m",
        n_classes=5,
        target_size=196,
        pretrained=True,
        freeze_backbone=False,
    ):
        super().__init__()

        if timm is None:
            raise ImportError(
                "timm is required for DINOv2. Install with: pip install timm"
            )

        if target_size % PATCH_SIZE != 0:
            raise ValueError(
                f"target_size={target_size} must be a multiple of {PATCH_SIZE} "
                f"(DINOv2 patch_size). Try 196 (=14×14) or 280 (=14×20)."
            )

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,         # remove classification head
            dynamic_img_size=True, # allow flexible input sizes (PE interpolation)
        )

        self.n_classes = n_classes
        self.target_size = target_size
        # num_prefix_tokens = 1 (CLS) for standard DINOv2, 5 (CLS+4 registers) for reg4 variants
        self.num_prefix = self.backbone.num_prefix_tokens
        embed_dim = self.backbone.embed_dim  # 384 / 768 / 1024

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Lightweight decoder: embed_dim → 256 → 128 → n_classes
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, n_classes, kernel_size=1),
        )

    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor
            (B, 3, target_size, target_size) float tensor in [0, 1].

        Returns
        -------
        logits : torch.Tensor
            (B, n_classes, target_size, target_size) raw logits.
        """
        B, _, H, W = x.shape
        h_patches = H // PATCH_SIZE
        w_patches = W // PATCH_SIZE

        # (B, num_prefix + h_patches*w_patches, embed_dim)
        tokens = self.backbone.forward_features(x)

        # Keep only spatial patch tokens (skip CLS and optional register tokens)
        patch_tokens = tokens[:, self.num_prefix:, :]  # (B, N, embed_dim)

        # Reshape to 2D feature map
        feat = patch_tokens.permute(0, 2, 1).reshape(B, -1, h_patches, w_patches)

        # Head + bilinear upsample to input resolution
        out = self.head(feat)
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)

        return out


def get_seg_model_dinov2(
    model_name="vit_base_patch14_dinov2.lvd142m",
    n_classes=5,
    target_size=196,
    pretrained=True,
    freeze_backbone=False,
):
    """
    Factory function matching the SMP model factory interface.

    Parameters
    ----------
    model_name : str
        timm DINOv2 model name.
    n_classes : int
        Number of segmentation classes.
    target_size : int
        Spatial input/output resolution (multiple of 14).
    pretrained : bool
        Load pretrained weights.
    freeze_backbone : bool
        Freeze backbone (train only the segmentation head).

    Returns
    -------
    DINOv2Seg
        Model ready for training or inference.
    """
    return DINOv2Seg(
        model_name=model_name,
        n_classes=n_classes,
        target_size=target_size,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
