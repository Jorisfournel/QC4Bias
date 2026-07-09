"""
Computation of DSC and MVSF (Mean Volume Similarity Factor) between predictions and GT.

Two levels:
  - 2D: per slice (one row per image in the dataframe)
  - 3D: per patient (aggregation of slices from the same patient)

Metrics aligned with those from QC/GenerateDataframe/utils_generateQC_MC.py.

DSC  : Dice Similarity Coefficient  in [0, 1]
MVSF : derived from RAVD, normalized in [0, 1]
         MVSF = ( (|pred| - |gt|) / (|pred| + |gt|) + 1 ) / 2
         -> 0.5 means equal volumes, < 0.5 underestimation, > 0.5 overestimation
"""

import numpy as np
import pandas as pd
import cv2
from typing import Sequence


# -- Basic utilities -----------------------------------------------------------

def _dsc(pred_bin: np.ndarray, gt_bin: np.ndarray, smooth: float = 1.0) -> float:
    """DSC between two binary arrays."""
    intersection = (pred_bin & gt_bin).sum()
    denominator  = pred_bin.sum() + gt_bin.sum()
    if denominator == 0:
        return 1.0  # Both are empty -> perfect agreement
    return float((2.0 * intersection + smooth) / (denominator + smooth))


def _mvsf(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """
    Mean Volume Similarity Factor.
    Identical to the vol_class* computation in utils_generateQC_MC.py.
    Returns 0.0 if both pred and gt are empty.
    """
    p_count = pred_bin.sum()
    g_count = gt_bin.sum()
    total = p_count + g_count
    if total == 0:
        return 0.0
    return float(((p_count - g_count) / total + 1.0) / 2.0)


# -- 2D metrics (per slice) ---------------------------------------------------

def compute_metrics_2d(
    pred: np.ndarray,
    gt: np.ndarray,
    n_classes: int = 5,
) -> dict:
    """
    Compute DSC and MVSF per class for a single slice.

    Parameters
    ----------
    pred : (H, W) int/uint8 -- predicted class indices
    gt   : (H, W) int/uint8 -- GT class indices
    n_classes : int

    Returns
    -------
    dict with:
        'dc_class{i}'   float in [0,1]
        'mvsf_class{i}' float in [0,1]
        'mean_dc'       float -- mean over non-BG classes (1..n_classes-1)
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

        if c > 0:          # ignore BG for the mean
            dcs.append(dc)

    result['mean_dc'] = float(np.mean(dcs)) if dcs else 0.0
    return result


# -- 3D metrics (per patient) -------------------------------------------------

def compute_metrics_3d(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    n_classes: int = 5,
) -> dict:
    """
    Aggregate metrics over all slices of a patient.

    The 3D computation stacks the slices and computes the volumetric DSC,
    identical to the medpy dc() metric on the 3D volume.

    Parameters
    ----------
    preds : list of (H, W) -- predictions for each slice
    gts   : list of (H, W) -- GT for each slice

    Returns
    -------
    dict with:
        'dc_class{i}'   float -- volumetric 3D DSC
        'mvsf_class{i}' float -- volumetric 3D MVSF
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


# -- Batch inference + metrics -------------------------------------------------

def infer_and_compute_metrics(
    model,
    records: list[dict],
    device,
    n_classes: int = 5,
    batch_size: int = 32,
) -> list[dict]:
    """
    Run inference on all records and compute 2D metrics.

    The model is set to eval mode; no gradients are computed.

    Parameters
    ----------
    model   : nn.Module -- PyTorch segmentation model
    records : list[dict] -- output of build_file_list()
    device  : torch.device or str
    n_classes, batch_size : int

    Returns
    -------
    list[dict] : each record enriched with 'pred' (np.uint8 H x W)
                 and all 2D metrics.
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

# -- Recompute DSC from saved predictions -------------------------------------

def recompute_metrics(
    dataframe: pd.DataFrame,
    n_classes: int = 3,
    save_path: str = None,
) -> pd.DataFrame:
    """
    Recompute 2D metrics from saved prediction and GT PNG paths in a dataframe.

    Parameters
    ----------
    dataframe : pd.DataFrame
        DataFrame with 'pred_path' and 'gt_path' columns.
    n_classes : int

    Returns
    -------
    pd.DataFrame with 2D metric columns added/updated.
    """
    rows = []

    # Point de départ: dataframe avec des lignes en double.

    # 1. Dédupliquer sur les chemins de prédiction.
    dataframe = dataframe.drop_duplicates(subset=['pred_path']).reset_index(drop=True)

    # 2. Recalculer métriques 2D et 3D par patient.
    g = dataframe.groupby(['model_id', 'epoch', 'target_dsc', 'Patient_Name'])

    for n, [key, df_sujet] in enumerate(g):

        if n %10 == 0:
            print(key)
        if len(df_sujet) > 150:
            print(f"Warning: {len(df_sujet)} slices for {key}. Skipping.")
            continue    
        idx = df_sujet.index
        rows_sujet = []
        preds, gts = [], []
        
        for _, row in df_sujet.iterrows():
            pred = cv2.imread(row['pred_path'], cv2.IMREAD_GRAYSCALE)
            gt   = cv2.imread(row['gt_path'],   cv2.IMREAD_GRAYSCALE)
            if pred is None or gt is None:
                rows_sujet.append(row.to_dict())
                continue
            pred = np.clip(pred, 0, n_classes - 1).astype(np.uint8)
            gt   = np.clip(gt,   0, n_classes - 1).astype(np.uint8)
            metrics = compute_metrics_2d(pred, gt, n_classes)
            preds.append(pred)
            gts.append(gt)
            r = row.to_dict()
            r.update(metrics)
            rows_sujet.append(r)

        preds_vol = np.stack(preds, axis=0)   # (Z, H, W)
        gts_vol   = np.stack(gts,   axis=0)

        for c in range(n_classes):

            pred_c = (preds_vol == c)
            gt_c   = (gts_vol   == c)

            dc   = _dsc(pred_c, gt_c)
            mvsf = _mvsf(pred_c, gt_c)

            for r in rows_sujet:
                r[f'dc_class{c}']   = dc
                r[f'mvsf_class{c}'] = mvsf

        rows = rows + rows_sujet

    return pd.DataFrame(rows)
