"""
PyTorch losses for cardiac segmentation.

Mirrors the original TensorFlow weighted_bce_dice_loss:
  - Per-class inverse-frequency weighting
  - Border emphasis via average-pooled boundary detection
  - Combined weighted BCE + weighted Dice
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCEDiceLoss(nn.Module):
    """
    Combined weighted BCE + weighted Dice loss.

    Expects:
      y_pred: (B, C, H, W) softmax probabilities
      y_true: (B, C, H, W) one-hot encoded ground truth
    """

    def __init__(self, n_classes=5):
        super().__init__()
        self.n_classes = n_classes
        # Average pooling for border detection (same as TF version)
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, y_pred, y_true):
        y_true = y_true.float()
        y_pred = y_pred.float()

        # ── Compute per-class weights (inverse frequency) ──
        # N = B * H * W
        N = y_true.shape[0] * y_true.shape[2] * y_true.shape[3]
        N = float(N)

        # Border detection
        averaged_mask = self.avg_pool(y_true)
        border = ((averaged_mask > 0.5) & (averaged_mask < 0.93)).float()

        weights = []
        weights_border = []
        for i in range(self.n_classes):
            c1 = y_true[:, i, :, :].sum()
            c1 = 0.0 if c1 == 0 else N / c1
            b1 = border[:, i, :, :].sum()
            b1 = 0.0 if b1 == 0 else N / b1
            weights.append(c1)
            weights_border.append(b1)

        # Build weight map: (B, C, H, W)
        weights_t = torch.tensor(weights, device=y_pred.device, dtype=torch.float32)
        weights_border_t = torch.tensor(weights_border, device=y_pred.device, dtype=torch.float32)

        weight_map = y_true * weights_t[None, :, None, None] + border * weights_border_t[None, :, None, None]

        # ── Weighted BCE ──
        eps = 1e-7
        y_pred_clamped = y_pred.clamp(eps, 1.0 - eps)
        bce = y_true * y_pred_clamped.log() * weight_map
        bce_loss = -bce.sum() / weight_map.sum().clamp(min=1.0)

        # ── Weighted Dice ──
        smooth = 1.0
        intersection = (y_true * y_pred).sum(dim=(0, 2, 3))
        sum_true = y_true.sum(dim=(0, 2, 3))
        sum_pred = y_pred.sum(dim=(0, 2, 3))
        dice_per_class = (2.0 * intersection + smooth) / (sum_true + sum_pred + smooth)
        dice_loss = 1.0 - (dice_per_class * weights_t).sum() / weights_t.sum()

        return bce_loss + dice_loss


class DiceLossMetric(nn.Module):
    """
    Dice metric for monitoring (same as TF dice_loss_metric).

    Returns n_classes - sum(dice_per_class), so lower is better.
    """

    def __init__(self, n_classes=5):
        super().__init__()
        self.n_classes = n_classes

    @torch.no_grad()
    def forward(self, y_pred, y_true):
        smooth = 1.0
        intersection = (y_true * y_pred).sum(dim=(0, 2, 3))
        sum_true = y_true.sum(dim=(0, 2, 3))
        sum_pred = y_pred.sum(dim=(0, 2, 3))
        dice_per_class = (2.0 * intersection + smooth) / (sum_true + sum_pred + smooth)
        return float(self.n_classes) - dice_per_class.sum()
