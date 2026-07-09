"""
Data generator for QC model training.

Intensity augmentation (image only, DSC label unchanged):
  1. Random bias field — multiplicative polynomial + Gaussian field,
                         simulates B1 inhomogeneity in MRI

Geometric augmentation (image + mask, DSC label invariant):
  2. Horizontal / vertical flip — 50%
  3. Rotation +/-25 deg         — 50%
  4. Scale 0.9-1.1              — 50%
  5. Crop 10% (if DSC >= thr)   — 30%

Zero image (preserved from original):
  -> 30% of the time the image is set to zero to force mask-only prediction

Supported data formats:
  A. New format (GenerateQCDataset):
       image_path, pred_path,
       dc_class0..N, mvsf_class0..N
  B. Legacy format (df_2D_ultbal.csv):
       suffix, model_folder,
       dc_class0/1/2, vol_class0/1/2
"""

import os
import sys
import random
import numpy as np
import cv2
import pandas as pd
from scipy.ndimage import gaussian_filter
import tensorflow as tf

# SynthGMM (optional — relative path to installed package or repo)
try:
    from qc4bias.synth_gmm import SynthGMMAugment
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
    from qc4bias.synth_gmm import SynthGMMAugment


# -- Dataframe format detection ------------------------------------------

def detect_format(df: pd.DataFrame) -> str:
    """Return 'new' or 'old' depending on columns present."""
    if 'image_path' in df.columns and 'pred_path' in df.columns:
        return 'new'
    if 'suffix' in df.columns and 'model_folder' in df.columns:
        return 'old'
    raise ValueError("Unrecognised dataframe format. "
                     "Expected columns: (image_path, pred_path) or (suffix, model_folder)")


# -- Loading an image/mask pair ------------------------------------------

def _load_new(row: pd.Series, img_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Load from new format (image_path, pred_path).
    Supports 8-bit RGB (images_3ch) and 16-bit grayscale (images_ada).
    Returns: img (H,W) float32 [0,1], mask (H,W) uint8
    """
    img_raw = cv2.imread(row['image_path'], cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise FileNotFoundError(row['image_path'])
    if img_raw.dtype == np.uint16:
        img = img_raw.astype(np.float32) / 65535.0
    elif img_raw.ndim == 3:
        img = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        img = img_raw.astype(np.float32) / 255.0

    # Resize if needed
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    mask = cv2.imread(row['pred_path'], cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(row['pred_path'])
    if mask.shape[0] != img_size or mask.shape[1] != img_size:
        mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    return img, mask


def _load_old(row: pd.Series, img_root: str, data_root: str,
              img_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Load from legacy format (suffix, model_folder).
    img_root  : root directory for 16-bit images (templates_adapthist)
    data_root : root directory for predictions (datas/)
    """
    img_path  = os.path.join(img_root, row['suffix'])
    pred_path = os.path.join(data_root, row['model_folder'], row['suffix'])

    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(img_path)
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32) / 255.0
    if img.ndim == 3:
        img = cv2.cvtColor((img * 255).astype(np.uint8),
                           cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(pred_path)
    if mask.shape[0] != img_size or mask.shape[1] != img_size:
        mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    return img, mask


def _build_target(row: pd.Series, n_classes: int, fmt: str) -> np.ndarray:
    """
    Build the target vector [dc_class0..n-1, mvsf_class0..n-1].
    Missing columns default to 0.0.
    """
    y = np.zeros(2 * n_classes, dtype=np.float32)
    for i in range(n_classes):
        dc_col   = f'dc_class{i}'
        mvsf_col = f'mvsf_class{i}' if fmt == 'new' else f'vol_class{i}'
        y[i]            = float(row.get(dc_col,   0.0) or 0.0)
        y[n_classes + i] = float(row.get(mvsf_col, 0.0) or 0.0)
    return y


# -- Intensity augmentation ----------------------------------------------

def _bias_field(img: np.ndarray, magnitude: float = 0.4) -> np.ndarray:
    """
    Random MRI bias field — polynomial + Gaussian combination.

    Simulates B1 field inhomogeneity that creates scanner-dependent
    intensity gradients. Critical for multi-centre generalisation.

    Parameters
    ----------
    img : (H, W) float32 [0, 1]
    magnitude : maximum bias amplitude (fraction of intensity)

    Returns
    -------
    (H, W) float32 — modified image, clipped to [0, 1]
    """
    H, W = img.shape
    x = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, H, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    # Polynomial component (global gradient)
    field = np.ones((H, W), dtype=np.float32)
    for deg_i in range(1, 4):
        for deg_j in range(0, 4 - deg_i):
            amp = magnitude / (deg_i + deg_j + 1)
            field += np.random.uniform(-amp, amp) * (xx ** deg_i) * (yy ** deg_j)

    # Gaussian component (local variation)
    if random.random() < 0.8:
        noise = np.random.randn(H, W).astype(np.float32)
        sigma = random.uniform(10.0, 40.0)
        smooth = gaussian_filter(noise, sigma=sigma)
        smooth = smooth / (smooth.std() + 1e-8) * (magnitude * 0.8)
        field += smooth

    # Strictly positive multiplicative field
    field = np.clip(field, 0.05, 5.0)
    return np.clip(img * field, 0.0, 1.0)


# -- Geometric augmentation ----------------------------------------------

def apply_geometric_augmentation(
    img: np.ndarray,
    mask: np.ndarray,
    dc_primary: float = 1.0,
    dsc_min_for_crop: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Flip, rotation, scale, crop — no elastic deformation.
    All geometric transforms are gated on DSC minimum.
    """
    if dc_primary < dsc_min_for_crop:
        return img, mask

    H, W = img.shape

    # 1. Horizontal flip
    if random.random() < 0.5:
        img  = img[:, ::-1].copy()
        mask = mask[:, ::-1].copy()

    # 2. Vertical flip
    if random.random() < 0.5:
        img  = img[::-1].copy()
        mask = mask[::-1].copy()

    # 3. Rotation +/-25 deg
    if random.random() < 0.5:
        angle = random.uniform(-25.0, 25.0)
        M     = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        img   = cv2.warpAffine(img,  M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # 4. Scale 0.9-1.1
    if random.random() < 0.5:
        scale = random.uniform(0.9, 1.1)
        M     = cv2.getRotationMatrix2D((W / 2, H / 2), 0.0, scale)
        img   = cv2.warpAffine(img,  M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # 5. Crop 10% -> resize
    if random.random() < 0.3:
        frac = random.uniform(0.0, 0.10)
        d    = int(frac * H)
        if d > 0:
            y0 = random.randint(0, d)
            x0 = random.randint(0, d)
            y1 = H - random.randint(0, d)
            x1 = W - random.randint(0, d)
            img  = cv2.resize(img[y0:y1, x0:x1],  (W, H), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_NEAREST)

    return img, mask


def apply_intensity_augmentation(img: np.ndarray) -> np.ndarray:
    """Intensity augmentation: bias field only."""
    if random.random() < 0.80:
        mag = random.uniform(0.4, 2)
        img = _bias_field(img, magnitude=mag)
    return img


# -- Keras generator -----------------------------------------------------

class QCGenerator(tf.keras.utils.Sequence):
    """
    Keras data generator for QC model training.

    Supports both new and legacy dataframe formats.

    Parameters
    ----------
    df : pd.DataFrame
    n_classes : int
        Number of segmentation classes.
    img_size : int
        Spatial resolution (images resized to img_size x img_size).
    batch_size : int
    augment : bool
        Enable augmentation (False for validation).
    p_zero_image : float
        Probability of setting image to zero (mask-only prediction).
    primary_class : int
        Class index used for DSC gating of geometric augmentation.
    dsc_min_for_crop : float
        Minimum DSC to allow geometric augmentation.
    steps_per_epoch : int
        Number of batches per epoch.
    img_root : str
        Image root directory for legacy format.
    data_root : str
        Prediction root directory for legacy format.
    synth_gmm_cfg : dict or None
        SynthGMM augmentation config.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_classes: int = 5,
        img_size: int = 128,
        batch_size: int = 24,
        augment: bool = True,
        p_zero_image: float = 0.30,
        primary_class: int = 1,
        dsc_min_for_crop: float = 0.30,
        steps_per_epoch: int = 6000,
        img_root:  str = '',
        data_root: str = '',
        synth_gmm_cfg: dict | None = None,
        slice_position: bool = False,
        idx_random: bool = True,
    ):
        self.df               = df.reset_index(drop=True)
        self.n_classes        = n_classes
        self.img_size         = img_size
        self.batch_size       = batch_size
        self.augment          = augment
        self.p_zero_image     = p_zero_image
        self.primary_class    = primary_class
        self.dsc_min_for_crop = dsc_min_for_crop
        self._steps           = steps_per_epoch
        self.img_root         = img_root
        self.data_root        = data_root
        self.fmt              = detect_format(df)
        self.slice_position   = slice_position
        self.random = idx_random
        self._dc_primary_col = f'dc_class{primary_class}'

        # SynthGMM: replace MRI with a synthetic image
        cfg = synth_gmm_cfg or {}
        if cfg.get('enabled', False):
            self._synth_gmm = SynthGMMAugment(
                mu_range    = cfg.get('mu_range',    (0.0, 1.0)),
                sigma_range = cfg.get('sigma_range', (0.0, 35.0 / 255.0)),
                apply_bias  = cfg.get('apply_bias',  True),
            )
            self._p_synth_gmm = float(cfg.get('p', 0.5))
        else:
            self._synth_gmm   = None
            self._p_synth_gmm = 0.0

    def __len__(self) -> int:
        return self._steps

    def __getitem__(self, _idx: int):
        """Return a random batch (independent of _idx)."""
        if self.random:

            indices = np.random.randint(0, len(self.df), self.batch_size)
        else:
            indices = np.arange(_idx * self.batch_size,(_idx + 1) * self.batch_size) % len(self.df)    
            
        sz = self.img_size

        X_batch = np.zeros((self.batch_size, sz, sz, self.n_classes + 1),
                           dtype=np.float32)
        if self.slice_position:
            position_batch = np.zeros((self.batch_size, 1),
                           dtype=np.float32)
        Y_batch = np.zeros((self.batch_size, 1, 1, 2 * self.n_classes),
                           dtype=np.float32)

        for b, idx in enumerate(indices):
            row = self.df.iloc[idx]
            try:
                img, mask = self._load(row)
            except (FileNotFoundError, cv2.error):
                continue  # corrupted row -> silent skip

            mask = np.clip(mask, 0, self.n_classes - 1)
            dc_primary = float(row.get(self._dc_primary_col, 1.0) or 1.0)

            if self.slice_position:
                slice_position = row['Slice_Position']

            # -- Geometric augmentation ----------------------------------
            if self.augment:
                img, mask = apply_geometric_augmentation(
                    img, mask,
                    dc_primary=dc_primary,
                    dsc_min_for_crop=self.dsc_min_for_crop,
                )

            # -- SynthGMM: replace MRI with synthetic image --------------
            # Uses GT+Otsu mask (16 regions) if available via gt_otsu_path,
            # otherwise falls back to the prediction mask.
            if self._synth_gmm is not None and random.random() < self._p_synth_gmm:
                gt_otsu_path = row.get('gt_otsu_path', None)
                if gt_otsu_path and os.path.exists(str(gt_otsu_path)):
                    gmm_mask = cv2.imread(str(gt_otsu_path), cv2.IMREAD_GRAYSCALE)
                    if gmm_mask is None:
                        gmm_mask = mask
                else:
                    gmm_mask = mask
                img = self._synth_gmm(gmm_mask)
            elif self.augment:
                img = apply_intensity_augmentation(img)

            # -- Zero image (force mask-only prediction) -----------------
            if random.random() < self.p_zero_image:
                img = np.zeros_like(img)

            # -- One-hot encode the mask ---------------------------------
            mask_oh = np.eye(self.n_classes, dtype=np.float32)[mask]  # (H,W,C)

            # -- Assemble input ------------------------------------------
            X_batch[b, :, :, 0]  = img
            X_batch[b, :, :, 1:] = mask_oh

            # Position encoding if present
            if self.slice_position:
                position_batch[b,:] = slice_position

            # -- Target vector -------------------------------------------
            Y_batch[b, 0, 0, :] = _build_target(row, self.n_classes, self.fmt)
        if not self.slice_position:
            return X_batch, Y_batch
        else:
            #print(X_batch.shape, position_batch.shape)
            return (X_batch, position_batch), Y_batch

    def _load(self, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        if self.fmt == 'new':
            return _load_new(row, self.img_size)
        return _load_old(row, self.img_root, self.data_root, self.img_size)

    def on_epoch_end(self):
        """Reshuffle the dataframe between epochs."""
        self.df = self.df.sample(frac=1.0).reset_index(drop=True)


class QCGeneratorXP(tf.keras.utils.Sequence):
    """
    Keras data generator for QC model training.

    Supports both new and legacy dataframe formats.

    Parameters
    ----------
    df : pd.DataFrame
    n_classes : int
        Number of segmentation classes.
    img_size : int
        Spatial resolution (images resized to img_size x img_size).
    batch_size : int
    augment : bool
        Enable augmentation (False for validation).
    p_zero_image : float
        Probability of setting image to zero (mask-only prediction).
    primary_class : int
        Class index used for DSC gating of geometric augmentation.
    dsc_min_for_crop : float
        Minimum DSC to allow geometric augmentation.
    steps_per_epoch : int
        Number of batches per epoch.
    img_root : str
        Image root directory for legacy format.
    data_root : str
        Prediction root directory for legacy format.
    synth_gmm_cfg : dict or None
        SynthGMM augmentation config.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_classes: int = 5,
        img_size: int = 128,
        batch_size: int = 24,
        augment: bool = True,
        p_zero_image: float = 0.30,
        primary_class: int = 1,
        dsc_min_for_crop: float = 0.30,
        steps_per_epoch: int = 6000,
        img_root:  str = '',
        data_root: str = '',
        synth_gmm_cfg: dict | None = None,
        slice_position: bool = False,
        idx_random: bool = True,
    ):
        self.df               = df.reset_index(drop=True)
        self.n_classes        = n_classes
        self.img_size         = img_size
        self.batch_size       = batch_size
        self.augment          = augment
        self.p_zero_image     = p_zero_image
        self.primary_class    = primary_class
        self.dsc_min_for_crop = dsc_min_for_crop
        self._steps           = steps_per_epoch
        self.img_root         = img_root
        self.data_root        = data_root
        self.fmt              = detect_format(df)
        self.slice_position   = slice_position
        self.random = idx_random
        self._dc_primary_col = f'dc_class{primary_class}'

        # SynthGMM: replace MRI with a synthetic image
        cfg = synth_gmm_cfg or {}
        if cfg.get('enabled', False):
            self._synth_gmm = SynthGMMAugment(
                mu_range    = cfg.get('mu_range',    (0.0, 1.0)),
                sigma_range = cfg.get('sigma_range', (0.0, 35.0 / 255.0)),
                apply_bias  = cfg.get('apply_bias',  True),
            )
            self._p_synth_gmm = float(cfg.get('p', 0.5))
        else:
            self._synth_gmm   = None
            self._p_synth_gmm = 0.0

    def __len__(self) -> int:
        return self._steps

    def __getitem__(self, _idx: int):
        """Return a random batch (independent of _idx)."""
        if self.random:

            indices = np.random.randint(0, len(self.df), self.batch_size)
        else:
            indices = np.arange(_idx * self.batch_size,(_idx + 1) * self.batch_size) % len(self.df)    
            
        sz = self.img_size

        X_batch = np.zeros((self.batch_size, sz, sz, self.n_classes + 1),
                           dtype=np.float32)
        if self.slice_position:
            position_batch = np.zeros((self.batch_size, 1),
                           dtype=np.float32)
        Y_batch = np.zeros((self.batch_size, 1, 1, 2 * self.n_classes),
                           dtype=np.float32)

        for b, idx in enumerate(indices):
            row = self.df.iloc[idx]
            
            try:
                img, mask = self._load(row)
            except (FileNotFoundError, cv2.error):
                continue  # corrupted row -> silent skip

            mask = np.clip(mask, 0, self.n_classes - 1)
            
            if self.slice_position:
                slice_position = row['Slice_Position']

            # -- Zero image (force mask-only prediction) -----------------
            if random.random() < self.p_zero_image:
                img = np.zeros_like(img)

            # -- One-hot encode the mask ---------------------------------
            mask_oh = np.eye(self.n_classes, dtype=np.float32)[mask]  # (H,W,C)

            # -- Assemble input ------------------------------------------
            X_batch[b, :, :, 0]  = img
            X_batch[b, :, :, 1:] = mask_oh

            # Position encoding if present
            if self.slice_position:
                position_batch[b,:] = slice_position

        if not self.slice_position:
            return X_batch, Y_batch
        else:
            #print(X_batch.shape, position_batch.shape)
            return (X_batch, position_batch), Y_batch

    def _load(self, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        if self.fmt == 'new':
            return _load_new(row, self.img_size)
        return _load_old(row, self.img_root, self.data_root, self.img_size)

    def on_epoch_end(self):
        """Reshuffle the dataframe between epochs."""
        self.df = self.df.sample(frac=1.0).reset_index(drop=True)
