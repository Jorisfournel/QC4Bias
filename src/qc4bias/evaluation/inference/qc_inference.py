"""
QC inference: run a trained QC model on experiment predictions.

Provides:
  - PerformQC: multi-model inference with optional combination
  - ControlQuality: per-patient loop, 2D + 3D score aggregation
  - ControlQualityv2: batched version with optional TTA and SynthGMM
  - AddSlicePosition: compute slice position categories
"""

import os
import pandas as pd
import cv2
from natsort import natsorted
from glob import glob
import numpy as np
from skimage import filters
from scipy.ndimage import median_filter, grey_closing, zoom
from tqdm import tqdm
from medpy.metric import dc

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

from qc4bias.evaluation.generator.generator import create_x_qc, one_hot

try:
    from qc4bias.synth_gmm import SynthGMMAugment
except ImportError:
    SynthGMMAugment = None


# -- Column name helpers -----------------------------------------------------

def _col_names(n_classes, class_names=None):
    """
    Build column names for QC output DataFrames.

    Parameters
    ----------
    n_classes : int
    class_names : list[str] or None
        Human-readable names for each class (e.g. ['BG', 'Myo', 'Cav+']).
        If None, uses 'class0', 'class1', etc.

    Returns
    -------
    list[str] — column names: [DSC_0, MVSF_0, DSC_1, MVSF_1, ...]
    """
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]
    cols = []
    for name in class_names:
        cols.append(f'DSC {name}')
        cols.append(f'MVSF {name}')
    return cols


def _build_2d_row(name, path_id, dsc, mvsf, n_classes, class_names=None):
    """Build a 2D result row dict from DSC/MVSF arrays."""
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]
    row = {'Patient_Name': name, 'Path': path_id}
    for i, cn in enumerate(class_names):
        row[f'DSC {cn}'] = dsc[i] if i < len(dsc) else None
        row[f'MVSF {cn}'] = mvsf[i] if i < len(mvsf) else None
    return row


def _build_3d_row(name, dsc_3d, mvsf_3d, n_classes, class_names=None):
    """Build a 3D result row dict from DSC/MVSF arrays."""
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]
    row = {'Patient_Name': name}
    for i, cn in enumerate(class_names):
        row[f'DSC {cn}'] = dsc_3d[i] if i < len(dsc_3d) else None
        row[f'MVSF {cn}'] = mvsf_3d[i] if i < len(mvsf_3d) else None
    return row


# -- Slice position ----------------------------------------------------------

def AddSlicePosition(metrics, column='names', n_categories=9):
    """Compute slice position categories (1-9) from slice index."""
    metrics['ID_Slice'] = metrics[column].apply(
        lambda el: int(el.split('_')[-1].split('.')[0]))

    def assign_category(row):
        total_slices = row['Number_Slices']
        current_index = row['ID_Slice']
        return int(((current_index - 1) / (total_slices - 1)) * (n_categories-1)) + 1

    metrics['Slice_Position'] = metrics.apply(assign_category, axis=1)
    return metrics


def AddSlicePositionTS(metrics):
    """Compute slice position categories (1-9) from slice index."""
    
    def assign_category(row):

        total_slices = len(glob(os.path.join(os.path.dirname(row.image_path), '*')))
        current_index = int(os.path.basename(row.image_path).split('_')[-1].split('.')[0])
        
        return int(((current_index - 1) / (total_slices - 1)) * 15) + 1

    metrics['Slice_Position'] = metrics.apply(assign_category, axis=1)

    return metrics

def AddSlicePositionv2(metrics, cfg, n_categories=9, column='names'):
    """Compute slice position categories (1-N) from slice index."""
    
    def assign_category(row):
        root_gt = row['Path_Patient_DS']
        total_slices = len(glob(os.path.join(root_gt, cfg['folder_seg'], '*')))
        #total_slices = len(glob(os.path.join(os.path.dirname(row.image_path), '*')))
        current_index = int(row[column].split('_')[-1].split('.')[0])
        
        return int(((current_index - 1) / (total_slices - 1)) * (n_categories-1)) + 1

    metrics['Slice_Position'] = metrics.apply(assign_category, axis=1)

    return metrics

def add_sums(df: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    
    sums = {}
    
    for classe in range(n_classes):
        sums[classe] = []

    for pred_path in df['pred_path']:
            
        if not os.path.exists(pred_path):
            print(f"Warning: pred_path does not exist: {pred_path}")
        
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        
        for classe in range(n_classes):
        
            pred_classe = (pred == classe).astype(np.uint8)
            sums[classe].append(pred_classe.sum())

    for classe in range(n_classes):
        df[f'somme_pixels_class{classe}'] = sums[classe]
    
    return df

# -- Model loading -----------------------------------------------------------

def load_qc_model(weights_path, n_classes=3, k=40, img_size=128, arch='unet'):
    """
    Load a QC model with weights.

    Parameters
    ----------
    weights_path : str — path to .h5 or .keras weights
    n_classes : int
    k : int — base filter count
    img_size : int
    arch : str — 'unet', 'resnet', or 'nnunet'
    """
    if arch == 'resnet':
        from qc4bias.evaluation.models.qc_resnet import get_QC_resnet
        return get_QC_resnet(n_classes=n_classes, k=k, img_size=img_size,
                             weights_path=weights_path)
    elif arch == 'unet':
        from qc4bias.evaluation.models.qc_unet import get_QC_unet
        return get_QC_unet(n_classes=n_classes, k=k, img_size=img_size,
                           weights_path=weights_path)
    else:
        raise ValueError(f"Unknown QC architecture: {arch}")


# -- Image loading helpers ---------------------------------------------------

def _load_3ch(path: str) -> np.ndarray:
    """
    Load a 3-channel image and convert to grayscale float32 [0, 1].
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return img


# -- Zoom utility ------------------------------------------------------------

def clipped_zoom(img, zoom_factor, sharpen=False, **kwargs):
    """Zoom in/out on an image, cropping or padding to keep original size."""
    h, w = img.shape[:2]
    zoom_tuple = (zoom_factor,) * 2 + (1,) * (img.ndim - 2)

    if zoom_factor < 1:
        zh = int(np.round(h * zoom_factor))
        zw = int(np.round(w * zoom_factor))
        top = (h - zh) // 2
        left = (w - zw) // 2
        out = np.zeros_like(img)
        out[top:top+zh, left:left+zw] = zoom(img, zoom_tuple, **kwargs)
    elif zoom_factor > 1:
        zh = max(1, int(np.floor(h / zoom_factor)))
        zw = max(1, int(np.floor(w / zoom_factor)))
        top = max(0, (h - zh) // 2)
        left = max(0, (w - zw) // 2)
        cropped = img[top:top+zh, left:left+zw]
        out = zoom(cropped, zoom_tuple, **kwargs)
        trim_top = max(0, (out.shape[0] - h) // 2)
        trim_left = max(0, (out.shape[1] - w) // 2)
        out = out[trim_top:trim_top+h, trim_left:trim_left+w]
    else:
        out = img

    if sharpen:
        kernel = np.array([[0, -1,  0],
                           [-1,  5, -1],
                           [0, -1,  0]])
        out = cv2.filter2D(src=out, ddepth=-1, kernel=kernel)
    return out


# -- Otsu multi-level mask ---------------------------------------------------

DENOISE_SIGMA = 3
CLOSING_RADIUS = 2
MEDIAN_SIZE = 1

def _otsu_mask(img_gray: np.ndarray, n_regions: int) -> np.ndarray:
    """
    Denoise, threshold by quantiles, grey_closing + median.
    Returns 1-indexed labels (1..n_regions).
    """
    g = filters.gaussian(img_gray, sigma=DENOISE_SIGMA)
    percs = np.linspace(0, 100, n_regions + 1)[1:-1]
    thr = np.percentile(g, percs)
    labels = np.digitize(g, thr)
    labels = grey_closing(labels, size=2 * CLOSING_RADIUS + 1)
    labels = median_filter(labels, size=MEDIAN_SIZE) + 1
    return labels.astype(np.uint8)


# -- TTA augmentations -------------------------------------------------------

def _tta_augmentations(input_2d: np.ndarray, img_size: int = 128) -> list:
    """
    Generate TTA augmentations: flips H/V, rotations, crops.

    Parameters
    ----------
    input_2d : (img_size, img_size, C) — single slice input
    img_size : int

    Returns
    -------
    list[(str, np.ndarray)] — each ndarray is (img_size, img_size, C)
    """
    augmentations = [("original", input_2d)]

    # Flips
    augmentations.append(("flip_h", np.fliplr(input_2d)))
    augmentations.append(("flip_v", np.flipud(input_2d)))

    # Rotations (90, 180, 270)
    for k in [1, 2, 3]:
        augmentations.append((f"rot_{k*90}", np.rot90(input_2d, k)))

    # Crops: top and bottom, 10% reduction then resize back
    crop_size = int(img_size * 0.9)
    pad_size = (img_size - crop_size) // 2

    # Crop top
    cropped_top = input_2d[pad_size:pad_size+crop_size, :, :]
    cropped_top_resized = np.stack([
        cv2.resize(cropped_top[:, :, c], (img_size, img_size),
                   interpolation=cv2.INTER_LINEAR)
        for c in range(input_2d.shape[2])
    ], axis=2)
    augmentations.append(("crop_top", cropped_top_resized))

    # Crop bottom
    cropped_bottom = input_2d[img_size-pad_size-crop_size:img_size-pad_size, :, :]
    cropped_bottom_resized = np.stack([
        cv2.resize(cropped_bottom[:, :, c], (img_size, img_size),
                   interpolation=cv2.INTER_LINEAR)
        for c in range(input_2d.shape[2])
    ], axis=2)
    augmentations.append(("crop_bottom", cropped_bottom_resized))

    return augmentations


def _reverse_tta_transform(pred: np.ndarray, aug_type: str, n_classes: int) -> np.ndarray:
    """
    Reverse TTA transform on predictions.
    For scalar metrics (DSC, MVSF), no inversion needed.
    """
    return pred


# -- Multi-model inference ---------------------------------------------------
def PerformQC(list_model_names, df_experiment, experiment_folder,
              n_classes=3, img_size=128, class_names=None,
              sharpen=False, model_configs=None):
    """
    Run QC inference for multiple models and optionally combine results.

    Parameters
    ----------
    list_model_names : list[str]
    df_experiment : pd.DataFrame
    experiment_folder : str
    n_classes : int
    img_size : int
    class_names : list[str] or None
    model_configs : dict[str, dict] — per-model config with keys:
        'weights_path', 'arch', 'k', 'drop_image', etc.
    """
    dfs_3D, dfs_2D = {}, {}

    if model_configs is None:
        raise ValueError("model_configs is required — provide a dict mapping "
                         "model_name -> {weights_path, arch, k, drop_image}")

    for model_name in list_model_names:
        cfg = model_configs[model_name]
        model_qc = load_qc_model(
            weights_path=cfg['weights_path'],
            n_classes=n_classes,
            k=cfg.get('k', 40),
            img_size=img_size,
            arch=cfg.get('arch', 'unet'),
        )
        drop_image = cfg.get('drop_image', False)

        qc_2D, qc_3D = ControlQuality(
            df_experiment, experiment_folder, model_name, model_qc,
            n_classes=n_classes, img_size=img_size, class_names=class_names,
            sharpen=sharpen, drop_image=drop_image,
        )
        dfs_3D[model_name] = qc_3D
        dfs_2D[model_name] = qc_2D

    if len(list_model_names) == 2:
        qc_2D = CombineTwoQCDicts(dfs_2D, list_model_names, '2D',
                                   n_classes=n_classes, class_names=class_names)
        qc_3D = CombineTwoQCDicts(dfs_3D, list_model_names, '3D',
                                   n_classes=n_classes, class_names=class_names)

        qc_3D.to_csv(os.path.join(experiment_folder, 'Quality/QC_3D_Mix.csv'))
        qc_2D.to_csv(os.path.join(experiment_folder, 'Quality/QC_2D_Mix.csv'))

    return qc_2D, qc_3D


def CombineTwoQCDicts(qc_dict, list_model_names, level,
                       n_classes=3, class_names=None):
    """Combine QC predictions from two models (take v2's DSC/MVSF)."""
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]

    qc_v1 = qc_dict[list_model_names[0]].copy()
    qc_v2 = qc_dict[list_model_names[1]]

    sort_col = 'Path' if level == '2D' else 'Patient_Name'
    qc_v1 = qc_v1.sort_values(sort_col)
    qc_v2 = qc_v2.sort_values(sort_col)

    for cn in class_names:
        qc_v1[f'DSC {cn}'] = qc_v2[f'DSC {cn}'].values
        qc_v1[f'MVSF {cn}'] = qc_v2[f'MVSF {cn}'].values

    return qc_v1


# -- Per-patient loop inference ----------------------------------------------

def ControlQuality(df_experiment, path_folder_results, suffix_save, model_qc,
                   n_classes=3, img_size=128, class_names=None,
                   ratio=0, sharpen=True, drop_image=False, img_3ch=False):
    """
    Run QC inference per patient, computing 2D and 3D scores.

    Parameters
    ----------
    n_classes : int
    img_size : int
    class_names : list[str] or None
    """
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]

    col_list_2D = ['Patient_Name', 'Path'] + _col_names(n_classes, class_names)
    col_list_3D = ['Patient_Name'] + _col_names(n_classes, class_names)

    folder_save = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions = os.path.join(path_folder_results, 'Predictions_DB_DC')

    df_experiment = df_experiment.reset_index(drop=True)
    rows_2D, rows_3D = [], []

    for n, row in df_experiment.iterrows():
        name = row['Patient_Name']
        root_gt = row['Path_Patient_DS']
        prediction_patient_folder = os.path.join(
            path_folder_predictions, row['DS_Origin'], name)

        if not os.path.exists(prediction_patient_folder):
            continue

        if img_3ch:
            paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_3ch', '*')))
        else:
            paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_ada', '*')))

        paths_preds = natsorted(glob(os.path.join(
            prediction_patient_folder, 'segmentations', '*')))

        if n % 40 == 0:
            print(f"Patients processed: {n}  Current: {name}")

        XuY = 0
        X = 0
        Y = 0

        for path_adapt, path_pred in zip(paths_adapt, paths_preds):
            path_id = os.path.basename(path_adapt)

            if drop_image:
                img_ada = np.zeros((img_size, img_size))
            elif img_3ch:
                img_ada = _load_3ch(path_adapt)
            else:
                img_ada = cv2.imread(path_adapt, -1)

            res = cv2.imread(path_pred, 0)
            if res is None:
                continue

            # Resize if needed
            if res.shape[0] != img_size or res.shape[1] != img_size:
                res = cv2.resize(res, (img_size, img_size),
                                 interpolation=cv2.INTER_NEAREST)
            if hasattr(img_ada, 'shape') and (
                img_ada.shape[0] != img_size or img_ada.shape[1] != img_size):
                img_ada = cv2.resize(img_ada, (img_size, img_size),
                                     interpolation=cv2.INTER_LINEAR)

            input_dc = create_x_qc(img_ada, res, n_classes, img_size=img_size)
            qc_output = model_qc.predict(input_dc, verbose=0)

            
            # Normalize output shape
            if qc_output.ndim == 4:
                qc_output = qc_output[0, 0, 0, :]
            elif qc_output.ndim == 2:
                qc_output = qc_output[0]
            else:
                qc_output = qc_output.flatten()

            dsc_2D = qc_output[:n_classes]
            mvsf_2D = ((qc_output[n_classes:] * 2) - 1) * 2

            rows_2D.append(_build_2d_row(name, path_id, dsc_2D, mvsf_2D,
                                          n_classes, class_names))

            x = input_dc[0, :, :, 1:].sum(axis=0).sum(axis=0)
            y = x * ((2 - mvsf_2D) / (2 + mvsf_2D))
            X += x
            Y += y
            XuY += dsc_2D * (x + y)

        if isinstance(X, np.ndarray) and X.sum() > 0:
            DSC_3D = XuY / (X + Y)
            MVSF_3D = 2 * (X - Y) / (X + Y)
            rows_3D.append(_build_3d_row(name, DSC_3D, MVSF_3D,
                                          n_classes, class_names))

    df_2DDSC = pd.DataFrame(rows_2D)
    df_3DDSC = pd.DataFrame(rows_3D)

    if not df_2DDSC.empty:
        df_2DDSC = pd.merge(df_experiment, df_2DDSC, on='Patient_Name')
    if not df_3DDSC.empty:
        df_3DDSC = pd.merge(df_experiment, df_3DDSC, on='Patient_Name')

    os.makedirs(folder_save, exist_ok=True)
    df_3DDSC.to_csv(os.path.join(folder_save, f'QC_3D_{suffix_save}.csv'))
    df_2DDSC.to_csv(os.path.join(folder_save, f'QC_2D_{suffix_save}.csv'))

    print("Quality Control done")
    return df_2DDSC, df_3DDSC


# -- Batched inference -------------------------------------------------------

def ControlQualityv2(df_experiment, path_folder_results, suffix_save, model_qc,
                     n_classes=3, img_size=128, class_names=None, seg_proxy=0,
                     sharpen=True, drop_image=False, img_3ch=False,
                     batch_size=64, use_otsu_gmm=False, n_gmm_regions=8,
                     synth_gmm_cfg: dict | None = None, ratio=0,
                     use_tta=False, tta_config: dict | None = None):
    """
    Batched QC inference with optional TTA and SynthGMM.

    Differences from ControlQuality:
      - Pass 1: collect all inputs (images + masks) without calling the model
      - Single batched prediction over all slices
      - Pass 2: reconstruct 2D/3D scores from batch outputs
      - List accumulation instead of _append()

    Parameters
    ----------
    n_classes : int
    img_size : int
    class_names : list[str] or None
    use_tta : bool — enable test-time augmentation
    """
    if class_names is None:
        class_names = [f'class{i}' for i in range(n_classes)]

    df_experiment = df_experiment.reset_index(drop=True)
    folder_save = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions = os.path.join(path_folder_results, 'Predictions_DB_DC')

    # -- SynthGMM setup (optional) -------------------------------------------
    if use_otsu_gmm:
        if SynthGMMAugment is None:
            raise ImportError("qc4bias.synth_gmm not found — cannot use use_otsu_gmm=True")
        cfg = synth_gmm_cfg or {}
        _gmm = SynthGMMAugment(
            mu_range=cfg.get('mu_range', (0.0, 1.0)),
            sigma_range=cfg.get('sigma_range', (0.0, 35.0 / 255.0)),
            apply_bias=cfg.get('apply_bias', False),
        )
    else:
        _gmm = None

    # -- Pass 1: collect inputs + metadata -----------------------------------
    all_inputs = []
    all_x = []
    all_res = []
    slice_meta = []
    patient_spans = []

    for _, row in df_experiment.iterrows():
        name = row['Patient_Name']
        root_gt = row['Path_Patient_DS']
        pred_dir = os.path.join(path_folder_predictions, row['DS_Origin'], name)

        if not os.path.exists(pred_dir):
            continue

        paths_adapt = natsorted(glob(os.path.join(
            root_gt, 'images_3ch' if img_3ch else 'images_ada', '*')))
        paths_preds = natsorted(glob(os.path.join(pred_dir, 'segmentations', '*')))

        start = len(all_inputs)

        # Per-patient zoom (only if ratio > 0)
        if ratio > 0 and paths_preds:
            middle_slice = len(paths_preds) // 2
            y_mid = cv2.imread(paths_preds[middle_slice - 1], 0)
            current_ratio = (y_mid > 0).sum() / img_size / img_size
            if 0.025 < current_ratio < 0.08:
                zoom_factor = float(np.sqrt(ratio / current_ratio))
            else:
                zoom_factor = 0
        else:
            zoom_factor = 0

        for path_adapt, path_pred in zip(paths_adapt, paths_preds):
            path_id = os.path.basename(path_adapt)

            if use_otsu_gmm and img_3ch:
                img_gray = _load_3ch(path_adapt)
                otsu_mask = _otsu_mask(img_gray, n_gmm_regions)
                img_ada = _gmm(otsu_mask).astype(np.float32) * 65535
            elif img_3ch:
                img_ada = _load_3ch(path_adapt) * 65535
            else:
                img_ada = cv2.imread(path_adapt, -1)
            if drop_image:
                img_ada = np.zeros((img_size, img_size), dtype=np.float32)

            res = cv2.imread(path_pred, 0)
            if res is None:
                continue

            # Resize if needed
            if res.shape[0] != img_size or res.shape[1] != img_size:
                res = cv2.resize(res, (img_size, img_size),
                                 interpolation=cv2.INTER_NEAREST)
            if hasattr(img_ada, 'shape') and (
                img_ada.shape[0] != img_size or img_ada.shape[1] != img_size):
                img_ada = cv2.resize(img_ada, (img_size, img_size),
                                     interpolation=cv2.INTER_LINEAR)

            if zoom_factor > 0:
                img_ada = clipped_zoom(img_ada, zoom_factor, order=1, sharpen=sharpen)
                res = clipped_zoom(res, zoom_factor, order=0)
                if img_ada.shape[0] != img_size:
                    img_ada = cv2.resize(img_ada, (img_size, img_size),
                                         interpolation=cv2.INTER_LINEAR)
                    res = cv2.resize(res, (img_size, img_size),
                                     interpolation=cv2.INTER_NEAREST)

            inp = create_x_qc(img_ada, res, n_classes, img_size=img_size)
            x = inp[0, :, :, 1:].sum(axis=0).sum(axis=0)

            all_res.append(res)
            all_inputs.append(inp[0])
            all_x.append(x)
            slice_meta.append({'Patient_Name': name, 'Path': path_id})

        end = len(all_inputs)
        if end > start:
            patient_spans.append({'row': row, 'start': start, 'end': end})

    if not all_inputs:
        return pd.DataFrame(), pd.DataFrame()

    # -- Batched prediction (with optional TTA) ------------------------------
    X_all = np.stack(all_inputs, axis=0)
    x_all = np.stack(all_x, axis=0)

    if use_tta:
        print(f"Test-Time Augmentation: {len(X_all)} slices x 8 augmentations")
        dsc_all_tta = []
        mvsf_all_tta = []
        tta_slice_batch = 10

        for batch_start in tqdm(range(0, len(X_all), tta_slice_batch), desc="TTA Inference"):
            batch_end = min(batch_start + tta_slice_batch, len(X_all))

            all_aug_inputs = []
            aug_metadata = []

            for i in range(batch_start, batch_end):
                augs = _tta_augmentations(X_all[i], img_size=img_size)
                for aug_type, aug_input in augs:
                    all_aug_inputs.append(aug_input)
                    aug_metadata.append((i - batch_start, aug_type))

            aug_batch_large = np.stack(all_aug_inputs, axis=0)
            raw_batch_large = model_qc.predict(aug_batch_large,
                                                batch_size=batch_size, verbose=0)
            if seg_proxy!=0:
                raw_batch_large, suggested_masks = raw_batch_large

            if raw_batch_large.ndim == 4:
                raw_batch_large = raw_batch_large[:, 0, 0, :]
            elif raw_batch_large.ndim != 2:
                raw_batch_large = raw_batch_large.reshape(
                    raw_batch_large.shape[0], -1)

            for local_i in range(batch_end - batch_start):
                raw_preds = []
                for j, (meta_i, aug_type) in enumerate(aug_metadata):
                    if meta_i == local_i:
                        raw_pred = raw_batch_large[j]
                        raw_pred = _reverse_tta_transform(
                            raw_pred, aug_type, n_classes)
                        raw_preds.append(raw_pred)

                raw_mean = np.mean(raw_preds, axis=0)
                dsc_all_tta.append(raw_mean[:n_classes])
                mvsf_all_tta.append(raw_mean[n_classes:])

        dsc_all = np.stack(dsc_all_tta, axis=0)
        mvsf_all = np.stack(mvsf_all_tta, axis=0)
        mvsf_all = ((mvsf_all * 2) - 1) * 2
        print("TTA completed")

    else:
        raw = model_qc.predict(X_all, batch_size=batch_size, verbose=1)
        if seg_proxy!=0:
                raw, suggested_masks = raw
        if raw.ndim == 4:
            raw = raw[:, 0, 0, :]
        dsc_all = raw[:, :n_classes]
        mvsf_all = ((raw[:, n_classes:] * 2) - 1) * 2

    # -- Pass 2: reconstruct 2D and 3D scores --------------------------------
    rows_2D, rows_3D = [], []

    for ps in patient_spans:
        row = ps['row']
        name = row['Patient_Name']
        s, e = ps['start'], ps['end']

        dsc_pat = dsc_all[s:e]
        mvsf_pat = mvsf_all[s:e]
        x_pat = x_all[s:e]
        res_pat = all_res[s:e]
        suggested_masks_pat = suggested_masks[s:e] if seg_proxy==2 else [None] * (e - s)
        suggested_masks_pat = np.argmax(suggested_masks_pat, axis=-1) if seg_proxy==2 else None

        # 2D scores
        for i in range(e - s):
            d, m = dsc_pat[i], mvsf_pat[i]
            path_id = slice_meta[s + i]['Path']
            rows_2D.append(_build_2d_row(name, path_id, d, m,
                                          n_classes, class_names))

        # 2D scores with corrected masks (if seg_proxy)
        if seg_proxy==2:
            for i in range(e - s):
                dscs = []
                for c in range(n_classes):
                    dscs.append(dc(res_pat[i] == c, suggested_masks_pat[i] == c))
                dsc_pat[i] += np.array(dscs)
                dsc_pat[i] /= 2  # simple average of original and proxy DSC

        for i in range(e - s):
            d, m = dsc_pat[i], mvsf_pat[i]
            path_id = slice_meta[s + i]['Path']
            rows_2D.append(_build_2d_row(name, path_id, d, m,
                                          n_classes, class_names))
            
        # 3D score: volume-weighted aggregation
        y_pat = x_pat * ((2 - mvsf_pat) / (2 + mvsf_pat))
        if seg_proxy==2:
            y_pat_proxy = one_hot(suggested_masks_pat, n_classes) # dim: [batch_pat, size, size, n_classes]
            y_pat_proxy = y_pat_proxy[:,:,:,1:].sum(axis=1).sum(axis=1)
            y_pat = (y_pat + y_pat_proxy) / 2  # simple average of original and proxy volumes

        X_sum = x_pat.sum(axis=0)
        Y_sum = y_pat.sum(axis=0)
        XuY_sum = (dsc_pat * (x_pat + y_pat)).sum(axis=0)

        DSC_3D = XuY_sum / (X_sum + Y_sum + 1e-12)
        MVSF_3D = 2 * (X_sum - Y_sum) / (X_sum + Y_sum + 1e-12)

        rows_3D.append(_build_3d_row(name, DSC_3D, MVSF_3D,
                                      n_classes, class_names))

    df_2DDSC = pd.merge(df_experiment, pd.DataFrame(rows_2D), on='Patient_Name')
    df_3DDSC = pd.merge(df_experiment, pd.DataFrame(rows_3D), on='Patient_Name')

    os.makedirs(folder_save, exist_ok=True)
    df_3DDSC.to_csv(os.path.join(folder_save, f'QC_3D_{suffix_save}.csv'))
    df_2DDSC.to_csv(os.path.join(folder_save, f'QC_2D_{suffix_save}.csv'))

    print("Quality Control done (batched inference)")
    return df_2DDSC, df_3DDSC

def ControlQualityv2(df_experiment, path_folder_results, suffix_save, model_qc, seg_proxy=0,
                     MC=True, sharpen=True, drop_image=False, img_3ch=False,
                     batch_size=64, use_otsu_gmm=False, n_gmm_regions=8,
                     synth_gmm_cfg: dict | None = None, ratio=0, use_tta=False,
                     tta_config: dict | None = None):
    """
    Version batched de ControlQuality avec TTA optionnel.

    Différences vs ControlQuality :
      - Passe 1 : collecte tous les inputs (images + masques) sans appeler le réseau
      - Prédiction unique en batch sur l'ensemble des slices
      - Passe 2 : reconstruction des scores 2D/3D depuis le batch de sorties
      - Remplacement de _append() par accumulation en liste → DataFrame en fin de boucle

    Args:
      use_tta (bool): Activer Test-Time Augmentation (flips, rotations, crops)
      tta_config (dict): Configuration TTA (réservé pour futures options)

    TTA applique :
      - Original + flips (H/V)
      - Rotations (90°, 180°, 270°)
      - Crops (10% réduction haut/bas)
      Moyenne des prédictions sur tous les variants.
    """
    n_classes = 3 if MC else 5

    df_experiment = df_experiment.reset_index(drop=True)
    folder_save              = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions  = os.path.join(path_folder_results, 'Predictions_DB_DC')

    # ── Instanciation SynthGMM (optionnel) ───────────────────────────────────
    if use_otsu_gmm:
        if SynthGMMAugment is None:
            raise ImportError("qc4bias.synth_gmm introuvable — impossible d'utiliser use_otsu_gmm=True")
        cfg = synth_gmm_cfg or {}
        _gmm = SynthGMMAugment(
            mu_range    = cfg.get('mu_range',    (0.0, 1.0)),
            sigma_range = cfg.get('sigma_range', (0.0, 35.0 / 255.0)),
            apply_bias  = cfg.get('apply_bias',  False),
        )
    else:
        _gmm = None

    # ── Passe 1 : collecter inputs + métadonnées ─────────────────────────────
    all_inputs = []   # chaque élément : (128, 128, n_classes+1)
    all_x      = []   # poids 3D par slice : (n_classes,)
    slice_meta = []   # [{'Patient_Name': ..., 'Path': ...}, ...]
    all_res    = []   # masques de segmentation bruts (pour proxy seg si besoin)
    # Bornes dans all_inputs pour chaque patient valide
    patient_spans = []  # [{'row': ..., 'start': int, 'end': int}, ...]

    for _, row in df_experiment.iterrows():
        name     = row['Patient_Name']
        root_gt  = row['Path_Patient_DS']
        pred_dir = os.path.join(path_folder_predictions, row['DS_Origin'], name)

        if not os.path.exists(pred_dir):
            continue

        paths_adapt = natsorted(glob(os.path.join(
            root_gt, 'images_3ch' if img_3ch else 'images_ada', '*')))
        paths_preds = natsorted(glob(os.path.join(pred_dir, 'segmentations', '*')))

        start = len(all_inputs)

        # ── Zoom par patient (ratio > 0 uniquement) ───────────────────────
        if ratio > 0 and paths_preds:
            middle_slice = len(paths_preds) // 2
            y_mid = cv2.imread(paths_preds[middle_slice - 1], 0)
            current_ratio = (y_mid > 0).sum() / 128 / 128
            if 0.025 < current_ratio < 0.08:
                zoom_factor = float(np.sqrt(ratio / current_ratio))
            else:
                zoom_factor = 0
        else:
            zoom_factor = 0

        for path_adapt, path_pred in zip(paths_adapt, paths_preds):
            path_id = os.path.basename(path_adapt)

            if use_otsu_gmm and img_3ch:
                img_gray = _load_3ch(path_adapt)           # [0, 1]
                otsu_mask = _otsu_mask(img_gray, n_gmm_regions)
                img_ada = _gmm(otsu_mask).astype(np.float32) * 65535  # SynthGMM → [0,1] → scale
            elif img_3ch:
                img_ada = _load_3ch(path_adapt) * 65535
            else:
                img_ada = cv2.imread(path_adapt, -1)
            if drop_image:
                img_ada = np.zeros((128, 128), dtype=np.float32)
                
            res = cv2.imread(path_pred, 0)
            if MC:
                res[res > 1] = 2

            if zoom_factor > 0:
                img_ada = clipped_zoom(img_ada, zoom_factor, order=1, sharpen=sharpen)
                res     = clipped_zoom(res,     zoom_factor, order=0)
                if img_ada.shape[0] != 128:
                    img_ada = cv2.resize(img_ada, (128, 128), interpolation=cv2.INTER_LINEAR)
                    res     = cv2.resize(res,     (128, 128), interpolation=cv2.INTER_NEAREST)

            inp = create_x_qc(img_ada, res, n_classes)   # (1, 128, 128, n_classes+1)
            x   = inp[0, :, :, 1:].sum(axis=0).sum(axis=0)  # (n_classes,)

            all_res.append(res)
            all_inputs.append(inp[0])
            all_x.append(x)
            slice_meta.append({'Patient_Name': name, 'Path': path_id})

        end = len(all_inputs)
        if end > start:
            patient_spans.append({'row': row, 'start': start, 'end': end})

    if not all_inputs:
        return pd.DataFrame(), pd.DataFrame()

    # ── Prédiction en batch (avec TTA optionnel) ──────────────────────────────
    X_all = np.stack(all_inputs, axis=0)   # (N, 128, 128, n_classes+1)
    x_all = np.stack(all_x,     axis=0)   # (N, n_classes)

    if use_tta:
        # TTA : batcher PLUSIEURS slices avec leurs augmentations
        print(f"Test-Time Augmentation activé — {len(X_all)} slices × 8 augmentations")
        dsc_all_tta = []
        mvsf_all_tta = []

        # Grouper les slices par batch TTA (ex: 10 slices → 80 augmentations/prédiction)
        tta_slice_batch = 10  # slices par batch TTA

        for batch_start in tqdm(range(0, len(X_all), tta_slice_batch), desc="TTA Inference"):
            batch_end = min(batch_start + tta_slice_batch, len(X_all))

            # Accumuler toutes les augmentations de ce batch
            all_aug_inputs = []   # liste des inputs augmentés
            aug_metadata = []     # [(slice_idx, aug_type), ...]

            for i in range(batch_start, batch_end):
                augs = _tta_augmentations(X_all[i])
                for aug_type, aug_input in augs:
                    all_aug_inputs.append(aug_input)
                    aug_metadata.append((i - batch_start, aug_type))

            # Prédire TOUTES les augmentations en un seul batch
            aug_batch_large = np.stack(all_aug_inputs, axis=0)
            raw_batch_large = model_qc.predict(aug_batch_large, batch_size=batch_size, verbose=0)
            if seg_proxy!=0:
                raw_batch_large, suggested_masks = raw_batch_large
            # Normaliser
            if raw_batch_large.ndim == 4:
                raw_batch_large = raw_batch_large[:, 0, 0, :]
            elif raw_batch_large.ndim != 2:
                raw_batch_large = raw_batch_large.reshape(raw_batch_large.shape[0], -1)

            # Traiter par slice : moyenner les 8 augmentations
            for local_i in range(batch_end - batch_start):
                raw_preds = []
                # Extraire les 8 prédictions de cette slice
                for j, (meta_i, aug_type) in enumerate(aug_metadata):
                    if meta_i == local_i:
                        raw_pred = raw_batch_large[j]
                        raw_pred = _reverse_tta_transform(raw_pred, aug_type, n_classes)
                        raw_preds.append(raw_pred)

                # Moyenner sur les 8 augmentations
                raw_mean = np.mean(raw_preds, axis=0)
                dsc_all_tta.append(raw_mean[:n_classes])
                mvsf_all_tta.append(raw_mean[n_classes:])

        dsc_all = np.stack(dsc_all_tta, axis=0)              # (N, n_classes)
        mvsf_all = np.stack(mvsf_all_tta, axis=0)            # (N, n_classes)
        mvsf_all = ((mvsf_all * 2) - 1) * 2
        print(f"TTA complété")

    

    else:
        chunk_size = 1024  # ajustable selon VRAM
        raws, masks = [], []

        for i in range(0, len(X_all), chunk_size):
            chunk = X_all[i:i + chunk_size]
            out = model_qc.predict(chunk, batch_size=batch_size, verbose=1)
            if seg_proxy != 0:
                raw_chunk, mask_chunk = out
                masks.append(mask_chunk)
            else:
                raw_chunk = out
            raws.append(raw_chunk)

        raw = np.concatenate(raws, axis=0)
        
        if seg_proxy != 0:
            suggested_masks = np.concatenate(masks, axis=0)

        # Normaliser la sortie : (N, 1, 1, 2*n_classes) → (N, 2*n_classes)
        if raw.ndim == 4:
            raw = raw[:, 0, 0, :]
        elif raw.ndim == 2:
            pass

        dsc_all  = raw[:, :n_classes]
        mvsf_all = ((raw[:, n_classes:] * 2) - 1) * 2
    #     raw = model_qc.predict(X_all, batch_size=batch_size, verbose=1)
    #     if seg_proxy!=0:
    #         raw, suggested_masks = raw
    #     # Normaliser la sortie : (N, 1, 1, 2*n_classes) → (N, 2*n_classes)
    #     if raw.ndim == 4:
    #         raw = raw[:, 0, 0, :]
    #     elif raw.ndim == 2:
    #         pass  # resnet : déjà (N, 2*n_classes)

    #     dsc_all  = raw[:, :n_classes]                    # (N, n_classes)
    #     mvsf_all = ((raw[:, n_classes:] * 2) - 1) * 2   # (N, n_classes)

    # ── Passe 2 : reconstruction 2D et 3D ────────────────────────────────────
    rows_2D, rows_3D = [], []

    for ps in patient_spans:
        row  = ps['row']
        name = row['Patient_Name']
        s, e = ps['start'], ps['end']

        dsc_pat  = dsc_all[s:e]    # (n_slices, n_classes)
        mvsf_pat = mvsf_all[s:e]
        x_pat    = x_all[s:e]
        res_pat = all_res[s:e]
        suggested_masks_pat = suggested_masks[s:e] if seg_proxy>1 else [None] * (e - s)
        suggested_masks_pat = np.argmax(suggested_masks_pat, axis=-1) if seg_proxy>1 else None
        # ── Scores 2D ────────────────────────────────────────────────────────
        for i in range(e - s):
            
            d, m   = dsc_pat[i], mvsf_pat[i]

            if seg_proxy>1:
                dscs = []
                for c in range(n_classes):
                    dscs.append(dc(res_pat[i] == c, suggested_masks_pat[i] == c))
                
                if seg_proxy==2:
                    d += np.array(dscs)
                    d /= 2  # simple average of original and proxy DSC
                
                if seg_proxy ==3:
                    d = dscs
            
            path_id = slice_meta[s + i]['Path']
            if MC:
                rows_2D.append({
                    'Patient_Name': name, 'Path': path_id,
                    'DSC Myo': d[1], 'MVSF Myo': m[1],
                    'DSC Tra': None,  'MVSF Tra': None,
                    'DSC Cav': None,  'MVSF Cav': None,
                    'DSC MP':  None,  'MVSF MP':  None,
                    'DSC Cav+': d[2], 'MVSF Cav+': m[2],
                })
            else:
                rows_2D.append({
                    'Patient_Name': name, 'Path': path_id,
                    'DSC Myo': d[1], 'MVSF Myo': m[1],
                    'DSC Tra': d[2], 'MVSF Tra': m[2],
                    'DSC Cav': d[3], 'MVSF Cav': m[3],
                    'DSC MP':  d[4], 'MVSF MP':  m[4],
                    'DSC Cav+': None, 'MVSF Cav+': None,
                })

        # ── Score 3D : agrégation pondérée par volume ─────────────────────────
        y_pat   = x_pat * ((2 - mvsf_pat) / (2 + mvsf_pat))
        if seg_proxy>1:
            y_pat_proxy = one_hot(suggested_masks_pat, n_classes).reshape(len(suggested_masks_pat),128, 128, n_classes) # dim: [batch_pat, size, size, n_classes]
            y_pat_proxy = y_pat_proxy[:,:,:,:].sum(axis=1).sum(axis=1)
        if seg_proxy == 2:
                y_pat = (y_pat + y_pat_proxy) / 2  
        if seg_proxy == 3:
                y_pat = y_pat_proxy# simple average of original and proxy volumes

        X_sum   = x_pat.sum(axis=0)
        Y_sum   = y_pat.sum(axis=0)
        XuY_sum = (dsc_pat * (x_pat + y_pat)).sum(axis=0)

        DSC_3D  = XuY_sum / (X_sum + Y_sum)
        MVSF_3D = 2 * (X_sum - Y_sum) / (X_sum + Y_sum)

        if MC:
            rows_3D.append({
                'Patient_Name': name,
                'DSC Myo': DSC_3D[1], 'MVSF Myo': MVSF_3D[1],
                'DSC Tra': None,       'MVSF Tra': None,
                'DSC Cav': None,       'MVSF Cav': None,
                'DSC MP':  None,       'MVSF MP':  None,
                'DSC Cav+': DSC_3D[2], 'MVSF Cav+': MVSF_3D[2],
            })
        else:
            rows_3D.append({
                'Patient_Name': name,
                'DSC Myo': DSC_3D[1], 'MVSF Myo': MVSF_3D[1],
                'DSC Tra': DSC_3D[2], 'MVSF Tra': MVSF_3D[2],
                'DSC Cav': DSC_3D[3], 'MVSF Cav': MVSF_3D[3],
                'DSC MP':  DSC_3D[4], 'MVSF MP':  MVSF_3D[4],
                'DSC Cav+': None,     'MVSF Cav+': None,
            })

    df_2DDSC = pd.merge(df_experiment, pd.DataFrame(rows_2D), on='Patient_Name')
    df_3DDSC = pd.merge(df_experiment, pd.DataFrame(rows_3D), on='Patient_Name')

    os.makedirs(folder_save, exist_ok=True)
    df_3DDSC.to_csv(os.path.join(folder_save, 'QC_3D_' + suffix_save + '.csv'))
    df_2DDSC.to_csv(os.path.join(folder_save, 'QC_2D_' + suffix_save + '.csv'))

    print("Quality Control done (batched inference)")
    return df_2DDSC, df_3DDSC


from qc4bias.QC.TrainQC.qc_generator_2D import QCGeneratorXP

def qc_inference(metrics_2D, metrics_3D, cfg, segmentation_parameters, mask_only=False):

    # 1. Définir générateur 
    metrics_2D['image_path'] = metrics_2D['Path_Patient_DS'] + '/' + cfg['folder_img'] + '/'+  metrics_2D["suffix"]

    if mask_only:
        p_zero_image = 1
    else:
        p_zero_image = 0

    gen_test = QCGeneratorXP(
            df=metrics_2D,
            n_classes=segmentation_parameters['n_classes'],
            img_size=segmentation_parameters['img_size'],
            batch_size=segmentation_parameters['batch_size'],
            augment=False,
            p_zero_image=p_zero_image,
            steps_per_epoch= (len(metrics_2D) // segmentation_parameters['batch_size']) + 1,
            slice_position=cfg['positional_encoding'],
            idx_random=False,
        )
    
    if cfg['direct_qc_load']:
        for qc_model in cfg['list_model_names']:
            name_qc, path_model = qc_model

            # QC: 2. Charger modèle directement
            model_qc = tf.keras.models.load_model(path_model)

            #     3. Effectuer l'inférence.
            preds_test = model_qc.predict(gen_test, verbose=1) 

            preds_test = preds_test[:len(metrics_2D), 0,0,:]
             

            qc_2D = metrics_2D.copy()
            qc_3D = metrics_3D.copy()
            
            for n, classe in enumerate(cfg['segmentation_parameters']['class_names']):
                qc_2D['DSC ' + classe] = preds_test[:,n]
                qc_2D['MVSF ' + classe] = preds_test[:,cfg['segmentation_parameters']['n_classes'] + n]

            g = qc_2D.groupby([cfg['id_col']])
  
            for n, classe in enumerate(cfg['segmentation_parameters']['class_names']):
                # if classe == 0:
                #     continue
                
                print(f"Calculating 3D DSC for class {classe}...")

                for k, [key, df_sujet] in enumerate(g):

                    idx = df_sujet.index
                    preds_sujet = qc_2D.iloc[idx]
                    
                 
                    pred_mvsf = preds_sujet['MVSF '+str(classe)].values
                    pred_dc   = preds_sujet['DSC '+str(classe)].values

                    mvsf = ((pred_mvsf * 2) - 1) * 2
                    x = df_sujet[f'somme_pixels_class{str(n)}'].values
                    y = x * ((2 - mvsf) / (2 + mvsf))
                    X = x.sum()
                    Y = y.sum()
                    XuY = (pred_dc * (x + y)).sum()

                    DSC_3D = XuY / (X + Y)
                    MVSF_3D = 2*(X-Y) / (X + Y)

                    qc_3D.loc[qc_3D[cfg['id_col']]== preds_sujet[cfg['id_col']].values[0], 'DSC ' + classe] = DSC_3D
                    qc_3D.loc[qc_3D[cfg['id_col']]== preds_sujet[cfg['id_col']].values[0], 'MVSF ' + classe] = MVSF_3D

                    qc_2D.loc[idx, 'MVSF ' + classe] = mvsf
                    
    return qc_2D, qc_3D