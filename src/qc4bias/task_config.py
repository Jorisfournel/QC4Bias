"""
Task-agnostic configuration for QC4Bias.

A TaskConfig centralises every parameter that varies between tasks
(cardiac MRI, brain tumor segmentation, etc.):
  - image dimensions, number of classes, class names
  - label remapping rules (dataset-specific)
  - crop strategy for volume-to-slice conversion
  - 3D vs 2D QC mode
  - optional slice-level positional encoding

Presets
-------
    cfg = TaskConfig.cardiac_3class()   # BG / Myo / Cav+
    cfg = TaskConfig.cardiac_5class()   # BG / Myo / Tra / Cav / MP
    cfg = TaskConfig.brats()            # BG / NCR / ED / ET

From YAML
---------
    cfg = TaskConfig.from_yaml('configs/tasks/brats.yaml')

The configuration is propagated through ds_creation, GenerateQCDataset,
TrainQC, and evaluation so that nothing task-specific is hardcoded.
"""

from __future__ import annotations

import os
import copy
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class TaskConfig:
    """Central, task-agnostic configuration."""

    # -- geometry --------------------------------------------------------
    img_size: int = 128
    """Spatial resolution of 2D slices (images are resized to img_size x img_size)."""

    # -- classes ---------------------------------------------------------
    n_classes: int = 3
    """Number of segmentation classes (including background)."""

    class_names: list[str] = field(default_factory=lambda: ['BG', 'LVM', 'LVC+'])
    """Human-readable names for each class, length == n_classes."""

    tracked_classes: list[int] = field(default_factory=lambda: [1, 2])
    """Class indices to monitor for bias (foreground classes)."""

    primary_class: int = 1
    """Class index used for histogram balancing during QC dataset generation."""

    # -- label remapping -------------------------------------------------
    class_remap: Optional[dict[str, dict[int, int]]] = None
    """Per-dataset label remapping.  Keys are dataset names (e.g. 'ACDC'),
    values are {old_label: new_label} dicts applied in descending key order."""

    # -- crop / preprocessing -------------------------------------------
    crop_strategy: str = 'mask_center'
    """How to crop 3D volumes into 2D slices.
    'mask_center' : centre crop around mask centre-of-mass (cardiac default)
    'whole_slice' : resize entire slice to img_size x img_size
    'bbox'        : tight bounding box around non-zero mask + margin
    """

    crop_margin: int = 16
    """Margin (pixels) added around bbox when crop_strategy='bbox'."""

    # -- QC model -------------------------------------------------------
    qc_mode: str = '2d'
    """'2d' or '3d'.  Selects the QC model variant."""

    volume_depth: int = 64
    """Number of depth slices when qc_mode='3d' (volumes are resized to this depth)."""

    positional_encoding: bool = False
    """If True, supply normalised slice position (0-1) as additional input to 2D QC model."""

    # -- QC model architecture ------------------------------------------
    model_arch: str = 'legacy'
    """QC model architecture: 'legacy', 'nnunet', 'resnet'."""

    k_filters: int = 45
    """Base number of filters (legacy architecture)."""

    # -- convenience -----------------------------------------------------
    def col_dsc(self, i: int) -> str:
        """Column name for Dice of class *i*."""
        return f'dc_class{i}'

    def col_mvsf(self, i: int) -> str:
        """Column name for MVSF of class *i*."""
        return f'mvsf_class{i}'

    def col_dsc_named(self, i: int) -> str:
        """Human-readable column name for Dice (e.g. 'DSC Myo')."""
        return f'DSC {self.class_names[i]}'

    def col_mvsf_named(self, i: int) -> str:
        """Human-readable column name for MVSF (e.g. 'MVSF Myo')."""
        return f'MVSF {self.class_names[i]}'

    def all_dsc_cols(self) -> list[str]:
        return [self.col_dsc(i) for i in range(self.n_classes)]

    def all_mvsf_cols(self) -> list[str]:
        return [self.col_mvsf(i) for i in range(self.n_classes)]

    # -- remapping helper ------------------------------------------------
    def remap_mask(self, mask, ds_name: str | None = None):
        """Apply label remapping to a mask array (numpy).

        If *ds_name* is given and present in *class_remap*, the
        corresponding mapping is applied.  Otherwise the mask is
        returned unchanged.
        """
        if self.class_remap is None or ds_name is None:
            return mask
        remap = self.class_remap.get(ds_name)
        if remap is None:
            return mask
        import numpy as np
        out = mask.copy()
        for old, new in sorted(remap.items(), key=lambda kv: -kv[0]):
            out[mask == old] = new
        return out

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TaskConfig:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str) -> TaskConfig:
        """Load configuration from a YAML file."""
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d)

    def to_yaml(self, path: str) -> None:
        import yaml
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    # -- presets ---------------------------------------------------------
    @classmethod
    def cardiac_3class(cls) -> TaskConfig:
        """Cardiac MRI — 3 classes: BG, Myocardium, Cavity+."""
        return cls(
            img_size=128,
            n_classes=3,
            class_names=['BG', 'LVM', 'LVC+'],
            tracked_classes=[1, 2],
            primary_class=1,
            class_remap={
                # ACDC: RV=1 -> drop, LVM=2 -> 1, LVC=3 -> 2
                'ACDC':  {1: 0, 2: 1, 3: 2},
                # M&M:  LVC=1 -> 2, LVM=2 -> 1, RV=3 -> 0
                'M&M':   {1: 2, 2: 1, 3: 0},
                # UKBB: LVC=1 -> 2, LVM=2 -> 1, RV=3 -> 0
                'UKBB':  {1: 2, 2: 1, 3: 0},
                # APHM: labels 2,3,4 -> 2 (LVC+)
                'APHM':  {3: 2, 4: 2},
            },
            crop_strategy='mask_center',
        )

    @classmethod
    def cardiac_5class(cls) -> TaskConfig:
        """Cardiac MRI — 5 classes: BG, Myo, Tra, Cav, MP."""
        return cls(
            img_size=128,
            n_classes=5,
            class_names=['BG', 'Myo', 'Tra', 'Cav', 'MP'],
            tracked_classes=[1, 2, 3, 4],
            primary_class=1,
            crop_strategy='mask_center',
        )

    @classmethod
    def brats(cls) -> TaskConfig:
        """Brain tumor segmentation (BraTS) — 4 classes: BG, NCR, ED, ET."""
        return cls(
            img_size=128,
            n_classes=4,
            class_names=['BG', 'NCR', 'ED', 'ET'],
            tracked_classes=[1, 2, 3],
            primary_class=1,
            class_remap={
                # BraTS 2021 labels: 0=BG, 1=NCR, 2=ED, 4=ET -> remap 4->3
                'BraTS': {4: 3},
            },
            crop_strategy='bbox',
            crop_margin=16,
        )

    @classmethod
    def totalsegmentator(cls) -> TaskConfig:
        """TotalSegmentator MRI — 11 classes: BG + 10 abdominal/thoracic organs."""
        return cls(
            img_size=128,
            n_classes=11,
            class_names=[
                'BG', 'liver', 'kidney_left', 'kidney_right', 'spleen',
                'pancreas', 'stomach', 'aorta', 'heart', 'lung_left', 'lung_right',
            ],
            tracked_classes=list(range(1, 11)),  # all 10 organ classes
            primary_class=1,  # liver = largest, most reliable anchor
            class_remap=None,  # labels already in [0..10] from preprocessing
            crop_strategy='whole_slice',
        )
