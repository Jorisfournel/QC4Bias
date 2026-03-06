"""
Dataset PyTorch pour charger les images et GT du Test_Dataset_Final.

Structure attendue par patient :
    {DATASET_ROOT}/{DS_Origin}/{Patient_Name}/
        images_3ch/      ← images RGB (128×128, uint8 [0,255])
        segmentations/   ← masques GT (128×128, uint8, indices {0,1,2,3,4})

Seuls les patients qui possèdent UN dossier segmentations/ non vide sont conservés,
car le calcul du DSC exige une vérité terrain.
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


# ── Mapping des classes pour uniformité entre datasets ──────────────────────────

def _map_classes_for_dataset(mask: np.ndarray, ds_origin: str) -> np.ndarray:
    """
    APHM : mappe labels 2,3,4 → 2 (LVC+) pour avoir 3 classes uniformes
    ACDC, M&M : pas de changement (déjà 3 classes : 0=BG, 1=LVM, 2=LVC)

    Parameters
    ----------
    mask : (H, W) uint8 avec labels [0..n_classes-1]
    ds_origin : str, 'APHM' | 'ACDC' | 'M&M' | ...

    Returns
    -------
    mask transformé
    """
    if ds_origin == 'APHM':
        # APHM : labels 2,3,4 → 2 (LVC+)
        mask = np.where(mask > 1, 2, mask)
    return mask


# ── Augmentation (numpy/cv2, identique à l'original TF) ──────────────────────

def _augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Augmentation aléatoire légère.

    Parameters
    ----------
    image : (H, W, 3) float32 [0,1]
    mask  : (H, W)    uint8   [0..n_classes-1]

    Returns
    -------
    image, mask augmentés (mêmes types/shapes)
    """
    H, W = image.shape[:2]

    # Flip horizontal
    if random.random() < 0.5:
        image = image[:, ::-1].copy()
        mask  = mask[:, ::-1].copy()

    # Flip vertical
    if random.random() < 0.5:
        image = image[::-1].copy()
        mask  = mask[::-1].copy()

    # Rotation aléatoire ±15°
    if random.random() < 0.3:
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask  = cv2.warpAffine(mask, M, (W, H),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT_101)

    # Crop aléatoire (20 %) + resize vers H×W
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


# ── Chargement du dataset depuis df_dataset.csv ───────────────────────────────

def build_file_list(
    dataset_root: str,
    df_dataset_path: str,
    filter_ds_origin: Optional[list] = None,
    filter_pathological_group: Optional[list] = None,
) -> list[dict]:
    """
    Construit la liste des couples (image_path, gt_path, métadonnées) à partir
    du df_dataset.csv et du système de fichiers réel.

    Seuls les patients avec segmentations/ non vide sont retenus.

    Returns
    -------
    list de dicts avec clés :
        image_path, gt_path, Patient_Name, DS_Origin,
        Pathological_Group, ED_or_ES
    """
    df = pd.read_csv(df_dataset_path)

    # Filtres optionnels
    if filter_ds_origin is not None:
        df = df[df['DS_Origin'].isin(filter_ds_origin)]
    if filter_pathological_group is not None:
        df = df[df['Pathological_Group'].isin(filter_pathological_group)]

    # Construire la liste des fichiers
    records = []
    missing_patients = 0

    for _, row in df.iterrows():
        patient_name = row['Patient_Name']
        ds_origin    = row['DS_Origin']

        patient_dir = os.path.join(dataset_root, ds_origin, patient_name)
        img_dir     = os.path.join(patient_dir, 'images_3ch')
        seg_dir     = os.path.join(patient_dir, 'segmentations')

        if not os.path.isdir(seg_dir) or not os.path.isdir(img_dir):
            missing_patients += 1
            continue

        img_paths = sorted(glob(os.path.join(img_dir, '*.png')))
        seg_paths = sorted(glob(os.path.join(seg_dir, '*.png')))

        if len(img_paths) == 0 or len(seg_paths) == 0:
            missing_patients += 1
            continue

        # Apparier les images et les segmentations par nom de fichier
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
            })

    if missing_patients > 0:
        print(f"[dataset] {missing_patients} patients ignorés (dossiers manquants)")
    print(f"[dataset] {len(records)} slices chargées")
    return records


# ── Dataset PyTorch ───────────────────────────────────────────────────────────

class SegDataset(Dataset):
    """
    Dataset PyTorch chargant les paires (image RGB, masque GT).

    Parameters
    ----------
    records : list[dict]
        Sortie de build_file_list().
    augment : bool
        Appliquer l'augmentation (True pour training, False pour inférence).
    n_classes : int
        Nombre de classes.
    """

    def __init__(
        self,
        records: list[dict],
        augment: bool = True,
        n_classes: int = 5,
    ):
        self.records   = records
        self.augment   = augment
        self.n_classes = n_classes

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        rec = self.records[idx]

        # Charger image (H,W,3) uint8
        image = cv2.imread(rec['image_path'], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Image introuvable : {rec['image_path']}")
        image = image.astype(np.float32) / 255.0   # → [0, 1]

        # Charger masque GT (H,W) uint8
        mask = cv2.imread(rec['gt_path'], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Masque GT introuvable : {rec['gt_path']}")
        # Clipper au nombre de classes
        mask = np.clip(mask, 0, self.n_classes - 1)
        # Mapper les classes APHM (2,3,4 → 2) pour uniformité
        mask = _map_classes_for_dataset(mask, rec.get('DS_Origin', 'ACDC'))

        # Augmentation
        if self.augment:
            image, mask = _augment(image, mask)

        # → Tenseurs PyTorch
        # image : (3, H, W) float32
        img_tensor  = torch.from_numpy(image.transpose(2, 0, 1))
        # mask  : (H, W) int64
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
) -> DataLoader:
    """
    Construit un DataLoader à partir d'une liste de records.
    """
    dataset = SegDataset(records, augment=augment, n_classes=n_classes)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_collate_fn,
    )
