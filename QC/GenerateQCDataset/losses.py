"""
Fonctions de perte PyTorch pour la génération de masques de qualité variable.

Traduction fidèle des losses TF de QC/GenerateErrors/losses.py, plus une
version paramétrable de dice_loss_target (target DSC variable).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Helpers ───────────────────────────────────────────────────────────────────

def _one_hot(y_true: torch.Tensor, n_classes: int) -> torch.Tensor:
    """
    Convertit un masque de labels (B, H, W) en one-hot (B, C, H, W) float32.
    """
    return F.one_hot(y_true.long(), n_classes).permute(0, 3, 1, 2).float()


# ── Loss 1 : dice_loss_target ─────────────────────────────────────────────────

class DiceLossTarget(nn.Module):
    """
    Penalise l'écart entre le DSC courant et un DSC cible.

    Traduction PyTorch exacte de dice_loss_target() de losses.py (TF).

        loss = sum_c( |DSC_c - target| * weight_c )

    Le DSC est calculé sur tout le batch (comme dans la version TF).

    Parameters
    ----------
    target_dsc : float
        DSC cible. Varie au cours de l'entraînement pour remplir l'histogramme.
    n_classes : int
        Nombre de classes (5 par défaut).
    class_weights : list[float] | None
        Poids par classe. Par défaut [0, 1, 1, 1, 1] (ignore BG).
    """

    def __init__(
        self,
        target_dsc: float = 0.5,
        n_classes: int = 5,
        class_weights=None,
    ):
        super().__init__()
        self.target_dsc = target_dsc
        self.n_classes  = n_classes

        if class_weights is None:
            # Ignorer le BG (classe 0), pondérer toutes les autres également
            weights = [0.0] + [1.0] * (n_classes - 1)
        else:
            weights = list(class_weights)

        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.register_buffer('target_dsc_t', torch.tensor(target_dsc, dtype=torch.float32))

    def set_target(self, target_dsc: float):
        """Permet de changer dynamiquement la cible sans recréer l'objet."""
        self.target_dsc = target_dsc
        self.target_dsc_t.fill_(target_dsc)

    def forward(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, C, H, W)  float32 — sorties brutes du modèle (avant softmax)
        y_true : (B, H, W)     int64   — masques GT (indices de classes)
        """
        smooth = 1.0
        probs  = torch.softmax(logits, dim=1)          # (B, C, H, W)
        y_oh   = _one_hot(y_true, self.n_classes)      # (B, C, H, W)

        # Sommes sur le batch + dimensions spatiales (comme TF: sum axis=0,1,2,3)
        # → shape (C,)
        intersection = (probs * y_oh).sum(dim=(0, 2, 3))
        sum_pred     = probs.sum(dim=(0, 2, 3))
        sum_true     = y_oh.sum(dim=(0, 2, 3))

        dsc = (2.0 * intersection + smooth) / (sum_pred + sum_true + smooth)  # (C,)

        # Pénalité absolue par rapport à la cible
        penalty = torch.abs(dsc - self.target_dsc_t) * self.weights
        return penalty.sum()


# ── Loss 2 : weighted_bce_dice_loss ──────────────────────────────────────────

class WeightedBceDiceLoss(nn.Module):
    """
    Combinaison BCE pondérée + Dice pondéré avec accentuation des bords.

    Traduction PyTorch de weighted_bce_dice_loss() de losses.py (TF).
    Utilisée pour la phase "haute qualité" (convergence vers DSC ≈ 1).

    Parameters
    ----------
    n_classes : int
        Nombre de classes de segmentation.
    """

    def __init__(self, n_classes: int = 5):
        super().__init__()
        self.n_classes = n_classes

    def forward(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, C, H, W)  float32
        y_true : (B, H, W)     int64
        """
        smooth = 1.0
        probs  = torch.softmax(logits, dim=1)         # (B, C, H, W)
        y_oh   = _one_hot(y_true, self.n_classes)     # (B, C, H, W)

        # ── Masque de bord (par classe) ─────────────────────────────────────
        # Moyenne locale 3×3 de y_oh : ~ densité de classe dans le voisinage
        averaged = F.avg_pool2d(y_oh, kernel_size=3, stride=1, padding=1)  # (B, C, H, W)
        # Bord = pixels à la frontière d'une classe (entre 0.5 et 0.93)
        border = ((averaged > 0.5) & (averaged < 0.93)).float()

        # ── Poids par classe (inversement proportionnel à la fréquence) ─────
        B, C, H, W = probs.shape
        N = float(B * H * W)

        weights        = torch.zeros(C, device=logits.device)
        weights_border = torch.zeros(C, device=logits.device)

        for i in range(C):
            c_count = y_oh[:, i].sum()
            weights[i] = (N / (c_count + 1e-6)) if c_count > 0 else 0.0

            b_count = border[:, i].sum()
            weights_border[i] = (N / (b_count + 1e-6)) if b_count > 0 else 0.0

        # ── Carte de poids spatiale ─────────────────────────────────────────
        # weight_map = y_oh * w_class  +  border * w_border   (B, C, H, W)
        weight_map = (
            y_oh    * weights[None, :, None, None] +
            border  * weights_border[None, :, None, None]
        )

        # ── BCE pondérée ────────────────────────────────────────────────────
        probs_c  = probs.clamp(1e-7, 1.0 - 1e-7)
        bce_loss = -(y_oh * torch.log(probs_c) * weight_map).sum() / \
                    (weight_map.sum() + 1e-8)

        # ── Dice pondéré ────────────────────────────────────────────────────
        intersection = (probs * y_oh).sum(dim=(0, 2, 3))   # (C,)
        sum_pred     = probs.sum(dim=(0, 2, 3))
        sum_true     = y_oh.sum(dim=(0, 2, 3))

        dice_per_class = (2.0 * intersection + smooth) / (sum_pred + sum_true + smooth)
        # Pondéré par la fréquence inverse (même esprit que TF)
        dice_loss = 1.0 - (dice_per_class * weights).sum() / (weights.sum() + 1e-8)

        return bce_loss + dice_loss


# ── Métrique : DSC par classe (pour monitoring) ───────────────────────────────

@torch.no_grad()
def dice_metric(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    n_classes: int = 5,
) -> torch.Tensor:
    """
    Calcule le DSC par classe sur un batch (pour affichage, pas pour optimiser).

    Returns
    -------
    torch.Tensor de shape (C,) — DSC par classe, sur le batch complet.
    """
    smooth = 1.0
    preds  = logits.argmax(dim=1)                                 # (B, H, W)
    p_oh   = _one_hot(preds, n_classes).float()
    t_oh   = _one_hot(y_true, n_classes).float()

    intersection = (p_oh * t_oh).sum(dim=(0, 2, 3))              # (C,)
    sum_pred     = p_oh.sum(dim=(0, 2, 3))
    sum_true     = t_oh.sum(dim=(0, 2, 3))

    return (2.0 * intersection + smooth) / (sum_pred + sum_true + smooth)
