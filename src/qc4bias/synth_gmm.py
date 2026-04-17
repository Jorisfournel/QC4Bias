"""
SynthGMM module — SynthSeg-style augmentation for training.

Replaces the input MRI with a synthetic image generated from a segmentation
mask (GT, GT intersection Otsu, or prediction) by:
  1. Randomly sampling mu in [MU_MIN, MU_MAX] and
     sigma in [SIGMA_MIN, SIGMA_MAX] per region (normalized [0, 1]).
  2. Generating an image via N(mu, sigma^2) per region.
  3. Multiplying by a smooth bias field (exponential of low-frequency noise).

Minimal usage
-------------
    from qc4bias.synth_gmm import SynthGMMAugment

    augment = SynthGMMAugment()

    # numpy (H, W) uint8/int -> float32 (H, W) [0, 1]
    synth_img = augment(mask)

    # With bias field disabled
    augment_no_bias = SynthGMMAugment(apply_bias=False)

    # Integration in a generator (replaces the MRI 50% of the time):
    if random.random() < 0.5:
        img = augment(segmentation_mask)

Compatibility
-------------
- Input  : np.ndarray (H, W) integer (labels >= 0), or torch.Tensor (H, W) long.
- Output : np.ndarray float32 (H, W) in [0, 1], or torch.Tensor float (H, W).
  The output type follows the input type.
"""

from __future__ import annotations

import numpy as np
from skimage.transform import resize as sk_resize


# -- Default values (SynthSeg -- normalized [0,1]) ----------------------------
_MU_MIN    : float = 0.0
_MU_MAX    : float = 1.0
_SIGMA_MIN : float = 0.0
_SIGMA_MAX : float = 35.0 / 255.0   # approx 0.137

_BIAS_GRID : int   = 4
_BIAS_SMAX : float = 0.4


class SynthGMMAugment:
    """
    SynthGMM transform.

    Parameters
    ----------
    mu_range : (float, float)
        Sampling range for mu (normalized [0,1]).  Default: (0, 1).
    sigma_range : (float, float)
        Sampling range for sigma (normalized).  Default: (0, 35/255).
    apply_bias : bool
        Apply a smooth multiplicative bias field.  Default: True.
    bias_grid_size : int
        Grid resolution of the bias field before interpolation.
    bias_sigma_max : float
        Maximum sigma of the bias field (in log-space).
    seed : int | None
        Seed for reproducibility (None = random at each call).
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

    # -- Main interface --------------------------------------------------------

    def __call__(self, mask) -> "np.ndarray | torch.Tensor":
        """
        Generate a synthetic image from *mask*.

        Parameters
        ----------
        mask : np.ndarray (H, W) or torch.Tensor (H, W)
            Integer segmentation mask (labels >= 0).

        Returns
        -------
        Same type as *mask* : float32 (H, W) in [0, 1].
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

    # -- Internal methods ------------------------------------------------------

    def _random_gmm(self, mask: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
        """Sample mu, sigma per label -> synthetic float32 image."""
        synth = np.zeros(mask.shape, dtype=np.float32)
        for label in np.unique(mask):
            if label == 0:
                continue   # background -> stays at 0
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
        """Smooth bias field: grid -> bicubic interpolation -> exp."""
        sigma_b = rng.uniform(0.0, self.bias_sigma_max)
        small   = rng.normal(0.0, sigma_b,
                             (self.bias_grid_size, self.bias_grid_size))
        large   = sk_resize(small, shape, order=3,
                            mode="reflect", anti_aliasing=False)
        return np.exp(large).astype(np.float32)

    # -- Repr ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SynthGMMAugment("
            f"mu={self.mu_range}, "
            f"sigma={self.sigma_range}, "
            f"bias={self.apply_bias}, "
            f"grid={self.bias_grid_size}, "
            f"bias_sigma_max={self.bias_sigma_max})"
        )


# -- Quick utility function ---------------------------------------------------

def apply_synth_gmm(
    mask,
    mu_range:    tuple[float, float] = (_MU_MIN,    _MU_MAX),
    sigma_range: tuple[float, float] = (_SIGMA_MIN, _SIGMA_MAX),
    apply_bias:  bool  = True,
    seed:        int | None = None,
):
    """
    Functional shortcut -- equivalent to SynthGMMAugment(...)(mask).

    Example
    -------
    >>> synth = apply_synth_gmm(gt_mask)
    """
    return SynthGMMAugment(
        mu_range=mu_range,
        sigma_range=sigma_range,
        apply_bias=apply_bias,
        seed=seed,
    )(mask)


# -- Torch detection ----------------------------------------------------------

def _is_torch(x) -> bool:
    try:
        import torch
        return isinstance(x, torch.Tensor)
    except ImportError:
        return False
