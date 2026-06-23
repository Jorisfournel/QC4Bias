"""
PyTorch Dataset for loading images and GT from Test_Dataset_Final.

Expected structure per patient:
    {DATASET_ROOT}/{DS_Origin}/{Patient_Name}/
        images_3ch/      <- RGB images (128x128, uint8 [0,255])
        segmentations/   <- GT masks (128x128, uint8, indices {0,1,2,3,4})

Only patients that have a non-empty segmentations/ folder are kept,
because DSC computation requires a ground truth.
"""

import os
import random
import numpy as np
import cv2
import pandas as pd
from glob import glob
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader


# -- Class mapping for uniformity across datasets -----------------------------

# Default class remapping: APHM maps labels 2,3,4 -> 2 (LVC+) to get
# 3 uniform classes. ACDC, M&M: no change (already 3 classes: 0=BG, 1=LVM, 2=LVC).
_DEFAULT_CLASS_REMAP = {
    'APHM': {2: 2, 3: 2, 4: 2},
}


def _map_classes_for_dataset(
    mask: np.ndarray,
    ds_origin: str,
    class_remap: Optional[dict] = None,
) -> np.ndarray:
    """
    Remap mask labels for cross-dataset uniformity.

    By default, uses the cardiac-specific remapping (APHM: labels 2,3,4 -> 2).
    A custom ``class_remap`` dict can be provided to override this behavior.

    Parameters
    ----------
    mask : (H, W) uint8 with labels [0..n_classes-1]
    ds_origin : str, e.g. 'APHM' | 'ACDC' | 'M&M' | ...
    class_remap : dict | None
        Optional remapping dictionary. Two supported formats:
        - Nested per-origin: {'APHM': {2: 2, 3: 2, 4: 2}, ...}
          Only the sub-dict matching ds_origin is applied.
        - Flat: {3: 2, 4: 2}
          Applied regardless of ds_origin.
        If None, uses the default cardiac remapping (_DEFAULT_CLASS_REMAP).

    Returns
    -------
    Remapped mask
    """
    if class_remap is None:
        class_remap = _DEFAULT_CLASS_REMAP

    # Determine which label mapping to apply
    if ds_origin in class_remap and isinstance(class_remap[ds_origin], dict):
        # Nested format: per-origin sub-dict
        label_map = class_remap[ds_origin]
    elif all(isinstance(k, str) for k in class_remap.keys()):
        # All keys are strings (origin names) but ds_origin not found -> no remap
        label_map = {}
    else:
        # Flat format: {old_label: new_label, ...}
        label_map = class_remap

    if not label_map:
        return mask

    remapped = mask.copy()
    for old_label, new_label in label_map.items():
        remapped[mask == old_label] = new_label
    return remapped


# -- Augmentation (numpy/cv2, identical to the original TF version) -----------

def _augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Light random augmentation.

    Parameters
    ----------
    image : (H, W, 3) float32 [0,1]
    mask  : (H, W)    uint8   [0..n_classes-1]

    Returns
    -------
    image, mask augmented (same types/shapes)
    """
    H, W = image.shape[:2]

    # Horizontal flip
    if random.random() < 0.5:
        image = image[:, ::-1].copy()
        mask  = mask[:, ::-1].copy()

    # Vertical flip
    if random.random() < 0.5:
        image = image[::-1].copy()
        mask  = mask[::-1].copy()

    # Random rotation +/-15 degrees
    if random.random() < 0.3:
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # Random crop (20%) + resize to H x W
    if random.random() < 0.3:
        crop_frac = random.uniform(0.0, 0.2)
        d         = int(crop_frac * H)
        if d > 0:
            y0, x0 = random.randint(0, d), random.randint(0, d)
            y1, x1 = H - random.randint(0, d), W - random.randint(0, d)
            image = cv2.resize(image[y0:y1, x0:x1], (W, H),
                               interpolation=cv2.INTER_LINEAR)
            mask  = cv2.resize(mask[y0:y1, x0:x1], (W, H),
                               interpolation=cv2.INTER_NEAREST)

    return image, mask


# -- Loading the dataset from df_dataset.csv ----------------------------------

def build_file_list(
    dataset_root: str,
    df_dataset_path: str,
    filter_ds_origin: Optional[list] = None,
    filter_pathological_group: Optional[list] = None,
    TS: bool = False,
) -> list[dict]:
    """
    Build the list of (image_path, gt_path, metadata) pairs from
    df_dataset.csv and the actual file system.

    Only patients with a non-empty segmentations/ folder are retained.

    Returns
    -------
    list of dicts with keys:
        image_path, gt_path, Patient_Name, DS_Origin,
        Pathological_Group, ED_or_ES
    """
    df = pd.read_csv(df_dataset_path)

    # Optional filters
    if filter_ds_origin is not None:
        df = df[df['DS_Origin'].isin(filter_ds_origin)]
    if filter_pathological_group is not None:
        df = df[df['Pathological_Group'].isin(filter_pathological_group)]

    # Build the file list
    records = []
    missing_patients = 0

    for _, row in df.iterrows():
        patient_name = row['Patient_Name'] if not TS else row['image_id']
        ds_origin    = row['DS_Origin'] if not TS else row['institute']

        patient_dir = os.path.join(dataset_root, ds_origin, patient_name) if not TS else os.path.join(dataset_root, patient_name, 'PNG')
        img_dir     = os.path.join(patient_dir, 'images_3ch') if not TS else os.path.join(patient_dir, 'images')
        seg_dir     = os.path.join(patient_dir, 'segmentations')
       # print(img_dir)
        if not os.path.isdir(seg_dir) or not os.path.isdir(img_dir):
            missing_patients += 1
            continue

        img_paths = sorted(glob(os.path.join(img_dir, '*.png')))
        seg_paths = sorted(glob(os.path.join(seg_dir, '*.png')))

        if len(img_paths) == 0 or len(seg_paths) == 0:
            missing_patients += 1
            continue

        # Match images and segmentations by filename
        img_names = {os.path.basename(p): p for p in img_paths}
        seg_names = {os.path.basename(p): p for p in seg_paths}
        common    = sorted(set(img_names) & set(seg_names))

        if len(common) == 0:
            missing_patients += 1
            continue

        for fname in common:
            records.append({
                'image_path':        img_names[fname],
                'gt_path':           seg_names[fname],
                'Patient_Name':      patient_name,
                'DS_Origin':         ds_origin,
                'Pathological_Group': row.get('Pathological_Group', ''),
                'ED_or_ES':          row.get('ED_or_ES', ''),
                'img_type': 'uint8' if not TS else 'uint16'
            })

    if missing_patients > 0:
        print(f"[dataset] {missing_patients} patients skipped (missing folders)")
    print(f"[dataset] {len(records)} slices loaded")
    return records


# -- PyTorch Dataset -----------------------------------------------------------

class SegDataset(Dataset):
    """
    PyTorch Dataset loading (RGB image, GT mask) pairs.

    Parameters
    ----------
    records : list[dict]
        Output of build_file_list().
    augment : bool
        Apply augmentation (True for training, False for inference).
    n_classes : int
        Number of classes.
    class_remap : dict | None
        Optional class remapping dict passed to _map_classes_for_dataset().
        If None, uses the default cardiac remapping.
    """

    def __init__(
        self,
        records: list[dict],
        augment: bool = True,
        n_classes: int = 5,
        class_remap: Optional[dict] = None,
        
    ):
        self.records     = records
        self.augment     = augment
        self.n_classes   = n_classes
        self.class_remap = class_remap
        
    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        rec = self.records[idx]

        if rec['img_type'] == "uint8":
            # Load image (H,W,3) uint8
            image = cv2.imread(rec['image_path'], cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Image not found: {rec['image_path']}")
            image = image.astype(np.float32) / 255.0   # -> [0, 1]
        elif rec['img_type'] == "uint16":
            image = cv2.imread(rec['image_path'], -1)
            if image is None:
                raise FileNotFoundError(f"Image not found: {rec['image_path']}")
            image = image.astype(np.float32) / 65535   # -> [0, 1]
            img = np.zeros((image.shape[0], image.shape[1], 3))
            img[:,:,0], img[:,:,1], img[:,:,2] = image, image, image
            image = img.astype(np.float32)
        # Load GT mask (H,W) uint8
        mask = cv2.imread(rec['gt_path'], cv2.IMREAD_GRAYSCALE)

        if rec['img_type'] == "uint16":
            mask[mask != 0] = 1
            
        if mask is None:
            raise FileNotFoundError(f"GT mask not found: {rec['gt_path']}")
        # Clip to number of classes
        mask = np.clip(mask, 0, self.n_classes - 1)
        # Remap classes for uniformity
        mask = _map_classes_for_dataset(
            mask, rec.get('DS_Origin', 'ACDC'), class_remap=self.class_remap
        )

        # Augmentation
        if self.augment:
            image, mask = _augment(image, mask)
            #image = image.reshape((image.shape[0], image.shape[1], 1)) if rec['img_type'] == "uint16" else image
        # -> PyTorch Tensors
        # image: (3, H, W) float32
        #print(image.shape)
        img_tensor  = torch.from_numpy(image.transpose(2, 0, 1))
        # mask: (H, W) int64
        mask_tensor = torch.from_numpy(mask.astype(np.int64))

        return img_tensor, mask_tensor, rec


def _collate_fn(batch):
    imgs  = torch.stack([item[0] for item in batch])
    masks = torch.stack([item[1] for item in batch])
    metas = {key: [item[2][key] for item in batch] for key in batch[0][2]}
    return imgs, masks, metas


def build_dataloader(
    records: list[dict],
    batch_size: int = 16,
    augment: bool = True,
    n_classes: int = 5,
    num_workers: int = 4,
    shuffle: bool = True,
    class_remap: Optional[dict] = None,
) -> DataLoader:
    """
    Build a DataLoader from a list of records.

    Parameters
    ----------
    class_remap : dict | None
        Optional class remapping dict forwarded to SegDataset.
    """
    dataset = SegDataset(
        records, augment=augment, n_classes=n_classes, class_remap=class_remap,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_collate_fn,
    )
