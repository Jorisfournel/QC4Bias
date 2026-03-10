"""
Calcul du DSC et du MVSF (Mean Volume Similarity Factor) entre prédictions et GT.

Deux niveaux :
  - 2D : par slice (une ligne dans le dataframe par image)
  - 3D : par patient (agrégation des slices d'un même patient)

Métriques alignées sur celles de QC/GenerateDataframe/utils_generateQC_MC.py.

DSC  : Dice Similarity Coefficient  ∈ [0, 1]
MVSF : dérivé du RAVD, normalisé ∈ [0, 1]
         MVSF = ( (|pred| - |gt|) / (|pred| + |gt|) + 1 ) / 2
         → 0.5 signifie volumes égaux, < 0.5 sous-estimation, > 0.5 sur-estimation
"""

import numpy as np
import pandas as pd
import cv2
from typing import Sequence


# ── Utilitaires de base ───────────────────────────────────────────────────────

def _dsc(pred_bin: np.ndarray, gt_bin: np.ndarray, smooth: float = 1.0) -> float:
    """DSC entre deux tableaux binaires."""
    intersection = (pred_bin & gt_bin).sum()
    denominator  = pred_bin.sum() + gt_bin.sum()
    if denominator == 0:
        return 1.0  # Les deux sont vides → parfait accord
    return float((2.0 * intersection + smooth) / (denominator + smooth))


def _mvsf(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """
    Mean Volume Similarity Factor.
    Identique au calcul de vol_class* dans utils_generateQC_MC.py.
    Retourne 0.0 si pred ET gt sont vides.
    """
    p_count = pred_bin.sum()
    g_count = gt_bin.sum()
    total = p_count + g_count
    if total == 0:
        return 0.0
    return float(((p_count - g_count) / total + 1.0) / 2.0)


# ── Métriques 2D (par slice) ──────────────────────────────────────────────────

def compute_metrics_2d(
    pred: np.ndarray,
    gt: np.ndarray,
    n_classes: int = 5,
) -> dict:
    """
    Calcule le DSC et le MVSF par classe pour une seule slice.

    Parameters
    ----------
    pred : (H, W) int/uint8 — indices de classe prédits
    gt   : (H, W) int/uint8 — indices de classe GT
    n_classes : int

    Returns
    -------
    dict avec :
        'dc_class{i}'   float ∈ [0,1]
        'mvsf_class{i}' float ∈ [0,1]
        'mean_dc'       float — moyenne sur les classes non-BG (1..n_classes-1)
    """
    result = {}
    dcs = []

    for c in range(n_classes):
        pred_c = (pred == c)
        gt_c   = (gt   == c)

        dc   = _dsc(pred_c, gt_c)
        mvsf = _mvsf(pred_c, gt_c)

        result[f'dc_class{c}']   = dc
        result[f'mvsf_class{c}'] = mvsf

        if c > 0:          # ignorer BG pour la moyenne
            dcs.append(dc)

    result['mean_dc'] = float(np.mean(dcs)) if dcs else 0.0
    return result


# ── Métriques 3D (par patient) ────────────────────────────────────────────────

def compute_metrics_3d(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    n_classes: int = 5,
) -> dict:
    """
    Agrège les métriques sur toutes les slices d'un patient.

    Le calcul 3D empile les slices et calcule le DSC volumique global,
    identique à la métrique de medpy dc() sur le volume 3D.

    Parameters
    ----------
    preds : liste de (H, W) — prédictions pour chaque slice
    gts   : liste de (H, W) — GT pour chaque slice

    Returns
    -------
    dict avec :
        'dc_class{i}'   float — DSC volumique 3D
        'mvsf_class{i}' float — MVSF volumique 3D
        'mean_dc'       float
    """
    preds_vol = np.stack(preds, axis=0)   # (Z, H, W)
    gts_vol   = np.stack(gts,   axis=0)

    result = {}
    dcs = []

    for c in range(n_classes):
        pred_c = (preds_vol == c)
        gt_c   = (gts_vol   == c)

        dc   = _dsc(pred_c, gt_c)
        mvsf = _mvsf(pred_c, gt_c)

        result[f'dc_class{c}']   = dc
        result[f'mvsf_class{c}'] = mvsf

        if c > 0:
            dcs.append(dc)

    result['mean_dc'] = float(np.mean(dcs)) if dcs else 0.0
    return result


# ── Inférence + métriques batch ───────────────────────────────────────────────

def infer_and_compute_metrics(
    model,
    records: list[dict],
    device,
    n_classes: int = 5,
    batch_size: int = 32,
) -> list[dict]:
    """
    Effectue l'inférence sur tous les records et calcule les métriques 2D.

    Le modèle est mis en mode eval; aucun gradient n'est calculé.

    Parameters
    ----------
    model   : nn.Module — modèle de segmentation PyTorch
    records : list[dict] — sortie de build_file_list()
    device  : torch.device ou str
    n_classes, batch_size : int

    Returns
    -------
    list[dict] : chaque record enrichi de 'pred' (np.uint8 H×W)
                 et de toutes les métriques 2D.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    results = []

    for i in range(0, len(records), batch_size):
        batch_records = records[i : i + batch_size]

        imgs  = []
        masks = []
        for rec in batch_records:

            img  = cv2.imread(rec['image_path'], cv2.IMREAD_COLOR)
            mask = cv2.imread(rec['gt_path'],    cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                continue

            img  = img.astype(np.float32) / 255.0
            mask = np.clip(mask, 0, n_classes - 1)

            imgs.append(img.transpose(2, 0, 1))   # (3, H, W)
            masks.append(mask)

        if not imgs:
            continue

        imgs_t = torch.tensor(np.stack(imgs, axis=0), dtype=torch.float32).to(device)

        with torch.no_grad():
            logits = model(imgs_t)                        # (B, C, H, W)
            preds  = logits.argmax(dim=1).cpu().numpy()  # (B, H, W)

        for j, (pred, gt, rec) in enumerate(zip(preds, masks, batch_records)):
            pred = pred.astype(np.uint8)
            gt   = gt.astype(np.uint8)

            metrics = compute_metrics_2d(pred, gt, n_classes)
            row = {**rec, **metrics, 'pred_array': pred}
            results.append(row)

    model.train()
    return results

# ── Recalculer DSC ───────────────────────────────────────────────

def recompute_metrics(
    dataframe: pd.DataFrame,
    n_classes: int = 3,
) -> list[dict]:
    """
    Effectue l'inférence sur tous les records et calcule les métriques 2D.

    Le modèle est mis en mode eval; aucun gradient n'est calculé.

    Parameters
    ----------
    model   : nn.Module — modèle de segmentation PyTorch
    records : list[dict] — sortie de build_file_list()
    device  : torch.device ou str
    n_classes, batch_size : int

    Returns
    -------
    list[dict] : chaque record enrichi de 'pred' (np.uint8 H×W)
                 et de toutes les métriques 2D.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    results = []

    for i in range(0, len(records), batch_size):
        batch_records = records[i : i + batch_size]

        imgs  = []
        masks = []
        for rec in batch_records:
            
            img  = cv2.imread(rec['image_path'], cv2.IMREAD_COLOR)
            mask = cv2.imread(rec['gt_path'],    cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                continue

            img  = img.astype(np.float32) / 255.0
            mask = np.clip(mask, 0, n_classes - 1)

            imgs.append(img.transpose(2, 0, 1))   # (3, H, W)
            masks.append(mask)

        if not imgs:
            continue

        imgs_t = torch.tensor(np.stack(imgs, axis=0), dtype=torch.float32).to(device)

        with torch.no_grad():
            logits = model(imgs_t)                        # (B, C, H, W)
            preds  = logits.argmax(dim=1).cpu().numpy()  # (B, H, W)

        for j, (pred, gt, rec) in enumerate(zip(preds, masks, batch_records)):
            pred = pred.astype(np.uint8)
            gt   = gt.astype(np.uint8)

            metrics = compute_metrics_2d(pred, gt, n_classes)
            row = {**rec, **metrics, 'pred_array': pred}
            results.append(row)

    model.train()
    return results

