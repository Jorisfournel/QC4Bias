"""
Module SynthGMM — augmentation SynthSeg-style pour l'entraînement.

Remplace l'IRM en entrée par une image synthétique générée depuis un masque de
segmentation (GT, GT∩Otsu, ou prédiction) en :
  1. Échantillonnant aléatoirement μ ∈ [MU_MIN, MU_MAX] et
     σ ∈ [SIGMA_MIN, SIGMA_MAX] par région (normalisé [0, 1]).
  2. Générant une image via N(μ, σ²) par région.
  3. Multipliant par un champ de biais lisse (exponentiel de bruit bas-fréquence).

Usage minimal
─────────────
    from qc4bias.synth_gmm import SynthGMMAugment

    augment = SynthGMMAugment()

    # numpy (H, W) uint8/int → float32 (H, W) [0, 1]
    synth_img = augment(mask)

    # Avec champ de biais désactivé
    augment_no_bias = SynthGMMAugment(apply_bias=False)

    # Intégration dans un générateur (remplace l'IRM 50% du temps) :
    if random.random() < 0.5:
        img = augment(segmentation_mask)

Compatibilité
─────────────
- Entrée  : np.ndarray (H, W) entier (labels ≥ 0), ou torch.Tensor (H, W) long.
- Sortie  : np.ndarray float32 (H, W) ∈ [0, 1], ou torch.Tensor float (H, W).
  Le type de sortie suit le type d'entrée.
"""

from __future__ import annotations

import numpy as np
from skimage.transform import resize as sk_resize


# ── Valeurs par défaut (SynthSeg — normalisées [0,1]) ───────────────────────
_MU_MIN    : float = 0.0
_MU_MAX    : float = 1.0
_SIGMA_MIN : float = 0.0
_SIGMA_MAX : float = 35.0 / 255.0   # ≈ 0.137

_BIAS_GRID : int   = 4
_BIAS_SMAX : float = 0.4


class SynthGMMAugment:
    """
    Transformée SynthGMM.

    Paramètres
    ----------
    mu_range : (float, float)
        Plage d'échantillonnage de μ (normalisé [0,1]).  Défaut : (0, 1).
    sigma_range : (float, float)
        Plage d'échantillonnage de σ (normalisé).  Défaut : (0, 35/255).
    apply_bias : bool
        Applique un champ de biais multiplicatif lisse.  Défaut : True.
    bias_grid_size : int
        Résolution de la grille du champ de biais avant interpolation.
    bias_sigma_max : float
        σ maximal du champ de biais (en log-espace).
    seed : int | None
        Graine pour reproductibilité (None = aléatoire à chaque appel).
    """

    def __init__(
        self,
        mu_range:       tuple[float, float] = (_MU_MIN,    _MU_MAX),
        sigma_range:    tuple[float, float] = (_SIGMA_MIN, _SIGMA_MAX),
        apply_bias:     bool  = True,
        bias_grid_size: int   = _BIAS_GRID,
        bias_sigma_max: float = _BIAS_SMAX,
        seed:           int | None = None,
    ):
        self.mu_range       = mu_range
        self.sigma_range    = sigma_range
        self.apply_bias     = apply_bias
        self.bias_grid_size = bias_grid_size
        self.bias_sigma_max = bias_sigma_max
        self._seed          = seed

    # ── Interface principale ─────────────────────────────────────────────────

    def __call__(self, mask) -> "np.ndarray | torch.Tensor":
        """
        Génère une image synthétique depuis *mask*.

        Paramètres
        ----------
        mask : np.ndarray (H, W) ou torch.Tensor (H, W)
            Masque de segmentation entier (labels ≥ 0).

        Retour
        ------
        Même type que *mask* : float32 (H, W) ∈ [0, 1].
        """
        is_torch = _is_torch(mask)
        if is_torch:
            import torch
            mask_np = mask.cpu().numpy().astype(np.int32)
        else:
            mask_np = np.asarray(mask, dtype=np.int32)

        rng   = np.random.default_rng(self._seed)
        synth = self._random_gmm(mask_np, rng)

        if self.apply_bias:
            bias  = self._random_bias(mask_np.shape, rng)
            synth = np.clip(synth * bias, 0.0, 1.0).astype(np.float32)

        if is_torch:
            import torch
            return torch.from_numpy(synth)
        return synth

    # ── Méthodes internes ────────────────────────────────────────────────────

    def _random_gmm(self, mask: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
        """Échantillonne μ,σ par label → image synthétique float32."""
        synth = np.zeros(mask.shape, dtype=np.float32)
        for label in np.unique(mask):
            if label == 0:
                continue   # fond → reste à 0
            region = mask == label
            mu     = rng.uniform(*self.mu_range)
            sigma  = rng.uniform(*self.sigma_range)
            n_px   = int(region.sum())
            synth[region] = np.clip(
                rng.normal(mu, sigma + 1e-6, n_px), 0.0, 1.0
            ).astype(np.float32)
        return synth

    def _random_bias(self, shape: tuple[int, int],
                     rng: np.random.Generator) -> np.ndarray:
        """Champ de biais lisse : grille → interpolation bicubique → exp."""
        sigma_b = rng.uniform(0.0, self.bias_sigma_max)
        small   = rng.normal(0.0, sigma_b,
                             (self.bias_grid_size, self.bias_grid_size))
        large   = sk_resize(small, shape, order=3,
                            mode="reflect", anti_aliasing=False)
        return np.exp(large).astype(np.float32)

    # ── Repr ─────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"SynthGMMAugment("
            f"mu={self.mu_range}, "
            f"sigma={self.sigma_range}, "
            f"bias={self.apply_bias}, "
            f"grid={self.bias_grid_size}, "
            f"bias_σ_max={self.bias_sigma_max})"
        )


# ── Fonction utilitaire rapide ───────────────────────────────────────────────

def apply_synth_gmm(
    mask,
    mu_range:    tuple[float, float] = (_MU_MIN,    _MU_MAX),
    sigma_range: tuple[float, float] = (_SIGMA_MIN, _SIGMA_MAX),
    apply_bias:  bool  = True,
    seed:        int | None = None,
):
    """
    Raccourci fonctionnel — équivalent à SynthGMMAugment(...)(mask).

    Exemple
    -------
    >>> synth = apply_synth_gmm(gt_mask)
    """
    return SynthGMMAugment(
        mu_range=mu_range,
        sigma_range=sigma_range,
        apply_bias=apply_bias,
        seed=seed,
    )(mask)


# ── Détection torch ──────────────────────────────────────────────────────────

def _is_torch(x) -> bool:
    try:
        import torch
        return isinstance(x, torch.Tensor)
    except ImportError:
        return False
