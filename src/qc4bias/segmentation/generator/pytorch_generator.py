"""
PyTorch Dataset and DataLoader factory for cardiac segmentation.

Drop-in replacement for the Keras DataGenerator: reads the same PNG files,
applies the same augmentations (via imgaug), and returns tensors in
PyTorch convention (C, H, W).
"""

import random

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug as ia
import imgaug.augmenters as iaa

from qc4bias.ds_creation.analysis import get_paths_from_dataset_DF
from qc4bias.synth_gmm import SynthGMMAugment

# ── Augmentation pipeline (identical to TF version) ─────────────────────────
ia.seed(1)

seq = iaa.Sequential(
    [
        iaa.Sometimes(0.5, iaa.Fliplr(1)),
        iaa.Sometimes(0.5, iaa.Flipud(1)),
        iaa.Sometimes(0.3, iaa.Crop(percent=0.2, sample_independently=False)),
        iaa.Sometimes(
            0.3,
            iaa.Affine(
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                rotate=(-15, 15),
            ),
        ),
    ],
    random_order=True,
)


# ── Dataset ──────────────────────────────────────────────────────────────────
class SegmentationDataset(Dataset):
    """
    PyTorch Dataset that mirrors the original Keras DataGenerator.

    Parameters
    ----------
    img_paths : list[str]
        Paths to 128x128 RGB PNGs.
    label_paths : list[str]
        Paths to 128x128 single-channel segmentation mask PNGs.
    n_classes : int
        Number of segmentation classes.
    augment : bool
        Whether to apply data augmentation (True for training).
    scale : float
        Value to divide pixel intensities by (255 for RGB).
    target_size : int or None
        If set, resize image and label to (target_size, target_size) after
        augmentation. Required for encoders with a fixed patch size that does
        not divide 128 evenly (e.g. DINOv2 patch_size=14 → target_size=196).
    """

    def __init__(self, img_paths, label_paths, n_classes=5, augment=True, scale=255.0,
                 target_size=None, synth_gmm_cfg=None):
        self.img_paths = img_paths
        self.label_paths = label_paths
        self.n_classes = n_classes
        self.augment = augment
        self.scale = scale
        self.target_size = target_size

        # SynthGMM : remplace l'IRM par une image synthétique depuis le GT label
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

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # Load image (H, W, 3) uint8
        image = cv2.imread(self.img_paths[idx])
        image = image.astype(np.float32) / self.scale

        # Load label (H, W) uint8
        label = cv2.imread(self.label_paths[idx], cv2.IMREAD_GRAYSCALE)
        if self.n_classes == 3:
            label[label > 2] = 2

        # Augmentation
        if self.augment:
            segmap = SegmentationMapsOnImage(label, shape=label.shape)
            image, label = seq(image=image, segmentation_maps=segmap)
            label = label.get_arr()

        # SynthGMM : remplace l'image par une version synthétique depuis le GT label.
        # Appliqué après l'augmentation géométrique (label déjà augmenté).
        # L'image résultante est répétée sur les 3 canaux pour conserver le format RGB.
        if self._synth_gmm is not None and random.random() < self._p_synth_gmm:
            synth = self._synth_gmm(label)          # (H, W) float32
            image = np.stack([synth, synth, synth], axis=-1)   # (H, W, 3)

        # Resize to target_size (after augmentation, before one-hot)
        if self.target_size is not None:
            image = cv2.resize(image, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)

        # One-hot encode label → (H, W, n_classes)
        label_onehot = np.eye(self.n_classes, dtype=np.float32)[label]

        # Convert to PyTorch tensors (C, H, W)
        # .copy() is needed because imgaug flips can produce negative strides
        image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        label_tensor = torch.from_numpy(np.ascontiguousarray(label_onehot.transpose(2, 0, 1)))

        return image_tensor, label_tensor


# ── DataLoader factory (same interface as get_train_test_generators) ─────────
def get_train_test_dataloaders(
    df_experiment,
    df_current_pseudo,
    bias_axis,
    group_train_DA,
    n_classes,
    batch_size,
    hp_max_ratio=False,
    num_workers=4,
    target_size=None,
    synth_gmm_cfg=None,
):
    """
    Build PyTorch DataLoaders with the same split/balancing logic as
    the original Keras ``get_train_test_generators``.

    Returns
    -------
    train_loader : DataLoader
    val_loader   : DataLoader
    n_gt_human   : int
    n_gt_pseudo  : int
    """
    df_experiment_DA = df_experiment[df_experiment["Usage"] == "DA"]

    x_all_train, _, y_train = get_paths_from_dataset_DF(df_experiment_DA)

    if df_current_pseudo.empty:
        x_all_pseudo, _, y_pseudo = [], [], []
    else:
        x_all_pseudo, _, y_pseudo = get_paths_from_dataset_DF(df_current_pseudo, True)

    n_total = len(x_all_train)
    n_gt_human, n_gt_pseudo = n_total, len(x_all_pseudo)

    split = int(0.80 * n_total)
    x_all_train, x_all_val = x_all_train[:split], x_all_train[split:]
    y_train, y_val = y_train[:split], y_train[split:]

    ratio_human_pseudo = len(x_all_pseudo) / max(len(x_all_train), 1)
    print("Ratio pseudo to human annotations is:", ratio_human_pseudo)

    if hp_max_ratio and ratio_human_pseudo > hp_max_ratio:
        coef = len(x_all_pseudo) / (len(x_all_train) * 0.25)
        integer = int(coef)
        residual = int((coef % 1) * n_total)

        if integer > 0:
            x_all_train = list(np.repeat(x_all_train, integer))
            y_train = list(np.repeat(y_train, integer))

        shuffle_idx = np.random.choice(range(n_total), residual, replace=False)
        x_all_train += [x_all_train[i] for i in shuffle_idx]
        y_train += [y_train[i] for i in shuffle_idx]

        ratio_human_pseudo = len(x_all_pseudo) / len(x_all_train) + 1
        print("Ratio pseudo to human annotations is now:", ratio_human_pseudo)

    # Separate reference-group vs. non-reference-group pseudo-labels
    x_all_pseudo_non_GA = [
        x for x in x_all_pseudo
        if group_train_DA != df_experiment[
            df_experiment["Patient_Name"] == x.split("/")[-3]
        ]["Pathological_Group"].values[0]
    ]
    x_all_pseudo_GA = [
        x for x in x_all_pseudo
        if group_train_DA == df_experiment[
            df_experiment["Patient_Name"] == x.split("/")[-3]
        ]["Pathological_Group"].values[0]
    ]
    y_pseudo_non_GA = [
        x for x in y_pseudo
        if group_train_DA != df_experiment[
            df_experiment["Patient_Name"] == x.split("/")[-3]
        ]["Pathological_Group"].values[0]
    ]
    y_pseudo_GA = [
        x for x in y_pseudo
        if group_train_DA == df_experiment[
            df_experiment["Patient_Name"] == x.split("/")[-3]
        ]["Pathological_Group"].values[0]
    ]

    n_pseudo_non_GA = len(y_pseudo_non_GA)
    shuffle_idx = np.random.choice(range(max(n_pseudo_non_GA, 1)), max(n_pseudo_non_GA, 1), replace=False) if n_pseudo_non_GA > 0 else []
    if n_pseudo_non_GA > 0:
        x_all_pseudo_non_GA = [x_all_pseudo_non_GA[i] for i in shuffle_idx]
        y_pseudo_non_GA = [y_pseudo_non_GA[i] for i in shuffle_idx]

    added_val = int(0.2 * n_pseudo_non_GA)
    x_all_val += x_all_pseudo_non_GA[:added_val]
    x_all_train += x_all_pseudo_non_GA[added_val:] + x_all_pseudo_GA
    y_val += y_pseudo_non_GA[:added_val]
    y_train += y_pseudo_non_GA[added_val:] + y_pseudo_GA

    # Move equal number of GA from val to train
    x_all_val_to_move, x_all_val = x_all_val[:added_val], x_all_val[added_val:]
    y_val_to_move, y_val = y_val[:added_val], y_val[added_val:]
    x_all_train += x_all_val_to_move
    y_train += y_val_to_move

    print("Added", added_val, "non-GA to val set")

    # Final shuffle
    n_total = len(x_all_train)
    shuffle_idx = np.random.permutation(n_total)
    x_all_train = [x_all_train[i] for i in shuffle_idx]
    y_train = [y_train[i] for i in shuffle_idx]

    # SynthGMM appliqué uniquement sur le train (pas la validation)
    train_ds = SegmentationDataset(x_all_train, y_train, n_classes, augment=True,
                                   target_size=target_size, synth_gmm_cfg=synth_gmm_cfg)
    val_ds   = SegmentationDataset(x_all_val,   y_val,   n_classes, augment=False,
                                   target_size=target_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, n_gt_human, n_gt_pseudo
