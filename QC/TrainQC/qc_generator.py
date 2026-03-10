"""
Générateur de données pour l'entraînement du modèle QC.

Améliorations par rapport à l'original (QC_2D_UO_1Do_ultbal.py) :
──────────────────────────────────────────────────────────────────
Augmentation d'intensité (image seulement, label DSC inchangé) :
  1. Bias field aléatoire      — champ multiplicatif polynomial + gaussien,
                                  simule l'inhomogénéité B1 des IRM
  2. Correction gamma           — gamma ∈ [0.5, 2.0]
  3. Bruit additif gaussien     — σ ∈ [0, 0.03]
  4. Décalage/contraste global  — shift ∈ [-0.1, 0.1], scale ∈ [0.8, 1.2]
  5. Flou gaussien léger        — σ ∈ [0, 1.0], ~30% du temps

Augmentation géométrique (image + masque, label DSC invariant) :
  6. Flip H / V                 — 50%
  7. Rotation ±25°              — 50%
  8. Affine (scale 0.9–1.1)    — 50%
  9. Crop 10% (si DSC ≥ seuil) — 30% — peut changer le label apparent
  10. Déformation élastique     — 30%, α ∈ [5,15], σ ∈ [2,4]

Image à zéro (préservée de l'original) :
  → 30% du temps l'image est mise à 0 pour forcer la prédiction masque-seul

Formats de données supportés :
  A. Nouveau format (GenerateQCDataset) :
       image_path, pred_path,
       dc_class0..4, mvsf_class0..4
  B. Ancien format (df_2D_ultbal.csv) :
       suffix, model_folder,
       dc_class0/1/2, vol_class0/1/2
"""

import os
import sys
import random
import numpy as np
import cv2
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
import tensorflow as tf

# SynthGMM (optionnel — chemin relatif au package installé ou au repo)
try:
    from qc4bias.synth_gmm import SynthGMMAugment
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
    from qc4bias.synth_gmm import SynthGMMAugment


# ── Détection du format de dataframe ─────────────────────────────────────────

def detect_format(df: pd.DataFrame) -> str:
    """Retourne 'new' ou 'old' selon les colonnes présentes."""
    if 'image_path' in df.columns and 'pred_path' in df.columns:
        return 'new'
    if 'suffix' in df.columns and 'model_folder' in df.columns:
        return 'old'
    raise ValueError("Format de dataframe non reconnu. "
                     "Colonnes attendues : (image_path, pred_path) ou (suffix, model_folder)")


# ── Chargement d'une paire image/masque ──────────────────────────────────────

def _load_new(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Charge depuis le nouveau format (image_path, pred_path).
    Retourne : img (H,W) float32 [0,1], mask (H,W) uint8
    """
    img_bgr = cv2.imread(row['image_path'], cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(row['image_path'])
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    mask = cv2.imread(row['pred_path'], cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(row['pred_path'])
    return img, mask


def _load_old(row: pd.Series, img_root: str, data_root: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Charge depuis l'ancien format (suffix, model_folder).
    img_root  : dossier racine des images 16-bit (templates_adapthist)
    data_root : dossier racine des prédictions (datas/)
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
        img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(pred_path)
    return img, mask


def _build_target(row: pd.Series, n_classes: int, fmt: str) -> np.ndarray:
    """
    Construit le vecteur cible [dc_class0..n-1, mvsf_class0..n-1].
    Gère l'absence de certaines colonnes (mis à 0.0).
    """
    y = np.zeros(2 * n_classes, dtype=np.float32)
    for i in range(n_classes):
        dc_col   = f'dc_class{i}'
        mvsf_col = f'mvsf_class{i}' if fmt == 'new' else f'vol_class{i}'
        y[i]            = float(row.get(dc_col,   0.0) or 0.0)
        y[n_classes + i] = float(row.get(mvsf_col, 0.0) or 0.0)
    return y


# ── Augmentation d'intensité ──────────────────────────────────────────────────

def _bias_field(img: np.ndarray, magnitude: float = 0.4) -> np.ndarray:
    """
    Champ de biais IRM aléatoire — combinaison polynomiale + gaussienne.

    Simule l'inhomogénéité du champ B1 qui crée un gradient d'intensité
    dépendant du scanner. Critique pour la généralisation multi-centres.

    Parameters
    ----------
    img : (H, W) float32 [0, 1]
    magnitude : amplitude maximale du biais (fraction de l'intensité)

    Returns
    -------
    (H, W) float32 — image modifiée, clippée dans [0, 1]
    """
    H, W = img.shape
    x = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, H, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    # ── Composante polynomiale (gradient global) ──────────────────────────
    field = np.ones((H, W), dtype=np.float32)
    for deg_i in range(1, 4):
        for deg_j in range(0, 4 - deg_i):
            amp = magnitude / (deg_i + deg_j + 1)
            field += np.random.uniform(-amp, amp) * (xx ** deg_i) * (yy ** deg_j)

    # ── Composante gaussienne (variation locale) — optionnelle ────────────
    if random.random() < 0.6:
        noise = np.random.randn(H, W).astype(np.float32)
        sigma = random.uniform(15.0, 55.0)
        smooth = gaussian_filter(noise, sigma=sigma)
        smooth = smooth / (smooth.std() + 1e-8) * (magnitude * 0.4)
        field += smooth

    # Champ multiplicatif strictement positif
    field = np.clip(field, 0.2, 3.0)
    return np.clip(img * field, 0.0, 1.0)


def _gamma_correction(img: np.ndarray,
                      gamma_range: tuple = (0.5, 2.0)) -> np.ndarray:
    """Correction gamma aléatoire — simule les différences de contraste scanner."""
    gamma = random.uniform(*gamma_range)
    return np.power(np.clip(img, 1e-6, 1.0), gamma).astype(np.float32)


def _gaussian_noise(img: np.ndarray,
                    sigma_max: float = 0.03) -> np.ndarray:
    """Bruit gaussien additif — simule le bruit électronique du récepteur."""
    sigma = random.uniform(0.0, sigma_max)
    noise = np.random.randn(*img.shape).astype(np.float32) * sigma
    return np.clip(img + noise, 0.0, 1.0)


def _intensity_shift_scale(img: np.ndarray,
                            shift_range: tuple = (-0.10, 0.10),
                            scale_range: tuple = (0.80, 1.20)) -> np.ndarray:
    """Décalage et échelle globaux d'intensité."""
    shift = random.uniform(*shift_range)
    scale = random.uniform(*scale_range)
    return np.clip(img * scale + shift, 0.0, 1.0).astype(np.float32)


def _gaussian_blur(img: np.ndarray,
                   sigma_max: float = 1.0) -> np.ndarray:
    """Flou gaussien léger — simule l'effet de volume partiel."""
    sigma = random.uniform(0.0, sigma_max)
    if sigma < 0.1:
        return img
    return gaussian_filter(img, sigma=sigma).astype(np.float32)


def _motion_blur(img: np.ndarray,
                 max_length: int = 7) -> np.ndarray:
    """
    Flou de mouvement directionnel — simule les artéfacts cardiaques.
    Noyau linéaire aléatoire de longueur 3–max_length.
    """
    length = random.choice(range(3, max_length + 1, 2))  # impair
    angle  = random.uniform(0.0, 180.0)
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    center = (length // 2, length // 2)
    M      = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    kernel /= kernel.sum() + 1e-8
    return cv2.filter2D(img, -1, kernel).astype(np.float32)


def apply_intensity_augmentation(img: np.ndarray) -> np.ndarray:
    """
    Pipeline d'augmentation d'intensité complet.
    Chaque transformation est appliquée indépendamment avec sa probabilité.
    """
    # Bias field (critique pour multi-scanner)
    if random.random() < 0.70:
        mag = random.uniform(0.15, 0.45)
        img = _bias_field(img, magnitude=mag)

    # Gamma (contraste)
    if random.random() < 0.60:
        img = _gamma_correction(img, gamma_range=(0.5, 2.0))

    # Décalage/échelle global
    if random.random() < 0.50:
        img = _intensity_shift_scale(img)

    # Bruit
    if random.random() < 0.40:
        img = _gaussian_noise(img, sigma_max=0.03)

    # Flou gaussien
    if random.random() < 0.30:
        img = _gaussian_blur(img, sigma_max=1.0)

    # Flou de mouvement
    if random.random() < 0.20:
        img = _motion_blur(img, max_length=7)

    return img


# ── Augmentation géométrique ──────────────────────────────────────────────────

def _elastic_transform(img: np.ndarray, mask: np.ndarray,
                       alpha_range: tuple = (5.0, 15.0),
                       sigma_range: tuple = (2.0, 4.0)) -> tuple:
    """
    Déformation élastique (Simard et al. 2003).
    Appliquée à l'image (bilinéaire) et au masque (plus proche voisin).
    """
    H, W = img.shape
    alpha = random.uniform(*alpha_range)
    sigma = random.uniform(*sigma_range)

    dx = gaussian_filter(np.random.randn(H, W), sigma) * alpha
    dy = gaussian_filter(np.random.randn(H, W), sigma) * alpha

    grid_y, grid_x = np.mgrid[0:H, 0:W]
    src_y = np.clip(grid_y + dy, 0, H - 1)
    src_x = np.clip(grid_x + dx, 0, W - 1)

    img_aug  = map_coordinates(img,  [src_y.ravel(), src_x.ravel()],
                                order=1).reshape(H, W).astype(np.float32)
    mask_aug = map_coordinates(mask.astype(np.float32),
                                [src_y.ravel(), src_x.ravel()],
                                order=0).reshape(H, W).astype(np.uint8)
    return img_aug, mask_aug


def apply_geometric_augmentation(
    img: np.ndarray,
    mask: np.ndarray,
    dc_primary: float = 1.0,
    dsc_min_for_crop: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Augmentation géométrique sur image et masque simultanément.

    Note : flip et rotation ne modifient pas le DSC (invariance géométrique).
    Le crop est restreint aux prédictions de qualité ≥ dsc_min_for_crop pour
    éviter l'incohérence label/image après recadrage.

    Parameters
    ----------
    img           : (H, W) float32
    mask          : (H, W) uint8
    dc_primary    : DSC de la classe principale (pour conditionner le crop)
    dsc_min_for_crop : seuil DSC au-dessus duquel le crop est autorisé
    """
    H, W = img.shape

    # 1. Flip horizontal
    if random.random() < 0.5:
        img  = img[:, ::-1].copy()
        mask = mask[:, ::-1].copy()

    # 2. Flip vertical
    if random.random() < 0.5:
        img  = img[::-1].copy()
        mask = mask[::-1].copy()

    # 3. Rotation ±25°
    if random.random() < 0.5:
        angle = random.uniform(-25.0, 25.0)
        M     = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        img   = cv2.warpAffine(img,  M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # 4. Affine (scale 0.9–1.1)
    if random.random() < 0.5:
        scale = random.uniform(0.9, 1.1)
        M     = cv2.getRotationMatrix2D((W / 2, H / 2), 0.0, scale)
        img   = cv2.warpAffine(img,  M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # 5. Crop 10% → resize (conditionné au DSC)
    if random.random() < 0.3 and dc_primary >= dsc_min_for_crop:
        frac = random.uniform(0.0, 0.10)
        d    = int(frac * H)
        if d > 0:
            y0 = random.randint(0, d)
            x0 = random.randint(0, d)
            y1 = H - random.randint(0, d)
            x1 = W - random.randint(0, d)
            img  = cv2.resize(img[y0:y1, x0:x1],  (W, H), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_NEAREST)

    # 6. Déformation élastique légère
    if random.random() < 0.30:
        img, mask = _elastic_transform(img, mask)

    return img, mask


# ── Générateur Keras ──────────────────────────────────────────────────────────

class QCGenerator(tf.keras.utils.Sequence):
    """
    Générateur Keras pour l'entraînement du modèle QC.

    Supporte les deux formats de dataframe (nouveau et ancien).

    Parameters
    ----------
    df : pd.DataFrame
    n_classes : int
        Nombre de classes (default 5).
    batch_size : int
    augment : bool
        Activer l'augmentation (False pour validation).
    p_zero_image : float
        Probabilité de mettre l'image à zéro (voir original).
    steps_per_epoch : int
        Nombre de batches par epoch (utilisé dans __len__).
    img_root : str
        Dossier racine images pour l'ancien format.
    data_root : str
        Dossier racine prédictions pour l'ancien format.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_classes: int = 5,
        batch_size: int = 24,
        augment: bool = True,
        p_zero_image: float = 0.30,
        dsc_min_for_crop: float = 0.30,
        steps_per_epoch: int = 6000,
        img_root:  str = '',
        data_root: str = '',
        synth_gmm_cfg: dict | None = None,
    ):
        self.df               = df.reset_index(drop=True)
        self.n_classes        = n_classes
        self.batch_size       = batch_size
        self.augment          = augment
        self.p_zero_image     = p_zero_image
        self.dsc_min_for_crop = dsc_min_for_crop
        self._steps           = steps_per_epoch
        self.img_root         = img_root
        self.data_root        = data_root
        self.fmt              = detect_format(df)

        # Indice de la classe primaire pour conditionner le crop
        # (classe 1 = Myo dans le nouveau format, classe 1 dans l'ancien)
        self._dc_primary_col = 'dc_class1'

        # SynthGMM : remplace l'IRM par une image synthétique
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
        """Renvoie un batch aléatoire (indépendant de _idx)."""
        indices = np.random.randint(0, len(self.df), self.batch_size)

        X_batch = np.zeros((self.batch_size, 128, 128, self.n_classes + 1),
                           dtype=np.float32)
        Y_batch = np.zeros((self.batch_size, 1, 1, 2 * self.n_classes),
                           dtype=np.float32)

        for b, idx in enumerate(indices):
            row = self.df.iloc[idx]
            try:
                img, mask = self._load(row)
            except (FileNotFoundError, cv2.error):
                continue   # ligne corrompue → skip silencieux

            mask = np.clip(mask, 0, self.n_classes - 1)
            dc_primary = float(row.get(self._dc_primary_col, 1.0) or 1.0)

            # ── Augmentation géométrique ──────────────────────────────────
            if self.augment and dc_primary >= self.dsc_min_for_crop:
                img, mask = apply_geometric_augmentation(
                    img, mask,
                    dc_primary=dc_primary,
                    dsc_min_for_crop=self.dsc_min_for_crop,
                )

            # ── SynthGMM : remplace l'IRM par une image synthétique ───────
            # Utilise le masque GT+Otsu (16 régions) si disponible via
            # gt_otsu_path, sinon repli sur le masque de prédiction.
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

            # ── Image à zéro (forcer prédiction masque-seul) ──────────────
            if random.random() < self.p_zero_image:
                img = np.zeros_like(img)

            # ── One-hot encode le masque ──────────────────────────────────
            mask_oh = np.eye(self.n_classes, dtype=np.float32)[mask]  # (H,W,C)

            # ── Assemblage entrée ─────────────────────────────────────────
            X_batch[b, :, :, 0]   = img
            X_batch[b, :, :, 1:]  = mask_oh

            # ── Vecteur cible ─────────────────────────────────────────────
            Y_batch[b, 0, 0, :] = _build_target(row, self.n_classes, self.fmt)

        return X_batch, Y_batch

    def _load(self, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        if self.fmt == 'new':
            return _load_new(row)
        return _load_old(row, self.img_root, self.data_root)

    def on_epoch_end(self):
        """Optionnel : re-mélange du DF entre les epochs."""
        self.df = self.df.sample(frac=1.0).reset_index(drop=True)
