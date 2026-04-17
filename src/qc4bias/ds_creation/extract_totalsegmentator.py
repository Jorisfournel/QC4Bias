"""
Dataset extractor and preprocessor for TotalSegmentator MRI dataset.

Outputs two formats:
  1. 2D PNG slices (img_size × img_size) — for 2D QC training.
     Only slices with at least min_organ_pixels foreground pixels are kept.
  2. 3D NIfTI volumes (nifti_size × nifti_size × depth_z) — for 3D QC training.
     ALL slices along the acquisition axis are included (full volume context).
     Subjects with more than depth_z slices are split into non-overlapping parts.
     Subjects with fewer slices are zero-padded to depth_z.
     depth_z is identical for every saved volume.

Intensity normalization is performed at the VOLUME level (1–99 percentile of the
full 3-D volume) so that all slices of a given subject share a consistent scale.
The same percentile-clipping approach is applied to every subject, making
inter-subject intensity ranges as comparable as possible.

All 50 organs available in TotalSegmentator MRI v2.0 are used by default.
Class indices: 0 = background, 1…50 = organs in ALL_ORGANS order.
"""

import os
import cv2
import numpy as np
import pandas as pd
import nibabel as nib
from natsort import natsorted


# ---------------------------------------------------------------------------
# Full organ list — all 50 organs present in TotalSegmentator MRI v2.0
# Class 0 = background; class i+1 = ALL_ORGANS[i]
# ---------------------------------------------------------------------------
ALL_ORGANS = [
    'adrenal_gland_left',
    'adrenal_gland_right',
    'aorta',
    'autochthon_left',
    'autochthon_right',
    'brain',
    'clavicula_left',
    'clavicula_right',
    'colon',
    'duodenum',
    'esophagus',
    'femur_left',
    'femur_right',
    'gallbladder',
    'gluteus_maximus_left',
    'gluteus_maximus_right',
    'gluteus_medius_left',
    'gluteus_medius_right',
    'gluteus_minimus_left',
    'gluteus_minimus_right',
    'heart',
    'hip_left',
    'hip_right',
    'humerus_left',
    'humerus_right',
    'iliac_artery_left',
    'iliac_artery_right',
    'iliac_vena_left',
    'iliac_vena_right',
    'iliopsoas_left',
    'iliopsoas_right',
    'inferior_vena_cava',
    'intervertebral_discs',
    'kidney_left',
    'kidney_right',
    'liver',
    'lung_left',
    'lung_right',
    'pancreas',
    'portal_vein_and_splenic_vein',
    'prostate',
    'sacrum',
    'scapula_left',
    'scapula_right',
    'small_bowel',
    'spinal_cord',
    'spleen',
    'stomach',
    'urinary_bladder',
    'vertebrae',
]

DEFAULT_ORGANS    = ALL_ORGANS        # use all organs by default
DEFAULT_DEPTH_Z   = 32               # fixed number of slices per 3D NIfTI volume
DEFAULT_NIFTI_SIZE = 256             # in-plane resolution for NIfTI (finer than PNG)


# ---------------------------------------------------------------------------
# Intensity normalization (volume-level)
# ---------------------------------------------------------------------------

def _volume_norm_params(vol: np.ndarray) -> tuple[float, float]:
    """Return (vmin, vmax) from 1–99 percentile of the full 3-D volume."""
    vmin, vmax = np.percentile(vol.astype(np.float32), [1, 99])
    return float(vmin), float(vmax)


def _normalize(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Apply volume-level min/max normalization, return float32 in [0, 1]."""
    a = arr.astype(np.float32)
    span = vmax - vmin
    if span < 1e-6:
        return np.zeros_like(a)
    return np.clip((a - vmin) / span, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Organ family analysis
# ---------------------------------------------------------------------------

def analyze_organ_families(
    root_ts: str,
    organs: list[str],
    subjects: list[str] | None = None,
) -> dict[frozenset, list[str]]:
    """
    Group subjects by the exact set of organ mask FILES that are present
    (file-size check only — fast, no loading).

    Returns dict:  frozenset(present_organs) -> [subject_ids]
    """
    if subjects is None:
        meta = pd.read_csv(os.path.join(root_ts, 'meta.csv'), sep=';')
        subjects = meta['image_id'].tolist()

    families: dict[frozenset, list[str]] = {}
    for sid in subjects:
        seg_dir = os.path.join(root_ts, sid, 'segmentations')
        if not os.path.exists(seg_dir):
            continue
        present = frozenset(
            o for o in organs
            if os.path.exists(os.path.join(seg_dir, f'{o}.nii.gz'))
               and os.path.getsize(os.path.join(seg_dir, f'{o}.nii.gz')) > 6_000
        )
        families.setdefault(present, []).append(sid)

    return families


# ---------------------------------------------------------------------------
# Mask combination
# ---------------------------------------------------------------------------

def combine_organ_masks(
    seg_dir: str,
    organs: list[str],
    reference_shape: tuple | None = None,
) -> np.ndarray:
    """
    Combine individual binary organ masks into one multi-class volume.
    Returns (H, W, D) uint8, values in [0, n_organs].
    Later organs overwrite earlier ones where they overlap.
    """
    combined = None
    for class_idx, organ in enumerate(organs, start=1):
        mask_path = os.path.join(seg_dir, f'{organ}.nii.gz')
        if not os.path.exists(mask_path):
            continue
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        if combined is None:
            combined = np.zeros(mask.shape, dtype=np.uint8)
        combined[mask > 0] = class_idx

    if combined is None:
        shape = reference_shape if reference_shape is not None else (1, 1, 1)
        return np.zeros(shape, dtype=np.uint8)

    return combined


# ---------------------------------------------------------------------------
# NIfTI part saving
# ---------------------------------------------------------------------------

def _save_nifti_parts(
    img_slices: list[np.ndarray],   # each (nifti_size, nifti_size) float32 [0,1]
    mask_slices: list[np.ndarray],  # each (nifti_size, nifti_size) uint8
    nifti_dir: str,
    sid: str,
    depth_z: int,
    voxel_size_z: float = 1.0,
    nifti_size: int = DEFAULT_NIFTI_SIZE,
) -> list[dict]:
    """
    Split slices into non-overlapping chunks of exactly *depth_z* slices.
    The last (or only) chunk is zero-padded if shorter than depth_z.
    Each chunk is saved as a pair of .nii.gz files (image + segmentation).

    Returns a list of dicts with keys:
        nifti_img_path, nifti_seg_path, part_idx, n_slices_raw
    """
    os.makedirs(nifti_dir, exist_ok=True)
    n_slices = len(img_slices)
    if n_slices == 0:
        return []

    n_parts = max(1, n_slices // depth_z)
    zero_img  = np.zeros((nifti_size, nifti_size), dtype=np.float32)
    zero_mask = np.zeros((nifti_size, nifti_size), dtype=np.uint8)
    parts_info = []

    for part_idx in range(n_parts):
        start = part_idx * depth_z
        end   = start + depth_z

        part_imgs  = list(img_slices [start:end])
        part_masks = list(mask_slices[start:end])
        n_raw = len(part_imgs)

        if n_raw < depth_z:
            pad = depth_z - n_raw
            part_imgs  += [zero_img]  * pad
            part_masks += [zero_mask] * pad

        # Stack → (nifti_size, nifti_size, depth_z)
        img_vol  = np.stack(part_imgs,  axis=-1).astype(np.float32)
        mask_vol = np.stack(part_masks, axis=-1).astype(np.uint8)

        # Diagonal affine: 1×1 mm in-plane, voxel_size_z mm through-plane
        affine = np.diag([1.0, 1.0, float(voxel_size_z), 1.0])

        img_path  = os.path.join(nifti_dir, f'{sid}_part{part_idx:02d}_img.nii.gz')
        seg_path  = os.path.join(nifti_dir, f'{sid}_part{part_idx:02d}_seg.nii.gz')
        nib.save(nib.Nifti1Image(img_vol,  affine), img_path)
        nib.save(nib.Nifti1Image(mask_vol, affine), seg_path)

        parts_info.append({
            'nifti_img_path': img_path,
            'nifti_seg_path': seg_path,
            'part_idx':       part_idx,
            'n_slices_raw':   n_raw,
        })

    return parts_info


# ---------------------------------------------------------------------------
# Subject metadata extractor (experiment DataFrame)
# ---------------------------------------------------------------------------

def ExtractInfosTotalSegmentator(
    root_ts: str,
    organs: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build a QC4Bias-compatible experiment DataFrame from the TotalSegmentator
    MRI dataset metadata.

    Returns one row per subject with columns:
        Patient_Name, DS_Origin, Path_Image_Origin, Path_Mask_Origin,
        Data_Format_Origin, ED_or_ES, Has_Mask, Machine, Age, Sex,
        Manufacturer, Scanner_Model, Magnetic_Field_Strength, Split.
    """
    if organs is None:
        organs = DEFAULT_ORGANS

    df_meta = pd.read_csv(os.path.join(root_ts, 'meta.csv'), sep=';')
    rows = []
    for _, row in df_meta.iterrows():
        sid         = row['image_id']
        subject_dir = os.path.join(root_ts, sid)
        mri_path    = os.path.join(subject_dir, 'mri.nii.gz')
        seg_dir     = os.path.join(subject_dir, 'segmentations')

        if not os.path.exists(mri_path):
            continue

        has_any = any(
            os.path.exists(os.path.join(seg_dir, f'{o}.nii.gz'))
            for o in organs
        )
        rows.append({
            'Patient_Name':            sid,
            'DS_Origin':               'TotalSegmentator',
            'Path_Image_Origin':       mri_path,
            'Path_Mask_Origin':        seg_dir,
            'Data_Format_Origin':      '3DNifti_BinaryMasks',
            'ED_or_ES':                '',
            'Has_Mask':                'GT' if has_any else None,
            'Machine':                 str(row.get('manufacturer', '')),
            'Pathological_Group':      '',
            'Age':                     row.get('age', None),
            'Sex':                     str(row.get('gender', '')).upper(),
            'Manufacturer':            str(row.get('manufacturer', '')),
            'Scanner_Model':           str(row.get('scanner_model', '')),
            'Magnetic_Field_Strength': row.get('magnetic_field_strength', None),
            'Split':                   row.get('split', 'train'),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Row-building helpers
# ---------------------------------------------------------------------------

def _make_2d_record(
    img_out_dir: str,
    seg_out_dir: str,
    fname: str,
    sid: str,
    row,
    slice_axis: int = 2,
) -> dict:
    return {
        'image_path':   os.path.join(img_out_dir, fname),
        'gt_path':      os.path.join(seg_out_dir, fname),
        'Patient_Name': sid,
        'DS_Origin':    'TotalSegmentator',
        'Split':        row.get('Split', 'train'),
        'Manufacturer': row.get('Manufacturer', ''),
        'Sex':          row.get('Sex', ''),
        'Age':          row.get('Age', None),
        'slice_axis':   slice_axis,
    }


def _make_3d_record(
    nifti_img_path: str,
    nifti_seg_path: str,
    part_idx: int,
    n_slices_raw: int,
    sid: str,
    row,
    slice_axis: int = 2,
) -> dict:
    return {
        'nifti_img_path': nifti_img_path,
        'nifti_seg_path': nifti_seg_path,
        'Patient_Name':   sid,
        'part_idx':       part_idx,
        'n_slices_raw':   n_slices_raw,
        'DS_Origin':      'TotalSegmentator',
        'Split':          row.get('Split', 'train'),
        'Manufacturer':   row.get('Manufacturer', ''),
        'Sex':            row.get('Sex', ''),
        'Age':            row.get('Age', None),
        'slice_axis':     slice_axis,
    }


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def preprocess_totalsegmentator(
    root_ts: str,
    output_dir: str,
    organs: list[str] | None = None,
    img_size: int = 128,
    min_organ_pixels: int = 50,
    skip_existing: bool = True,
    depth_z: int = DEFAULT_DEPTH_Z,
    nifti_size: int = DEFAULT_NIFTI_SIZE,
    family_filter: str = 'dominant',
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert TotalSegmentator NIfTI volumes to:
      - 2D PNG slices (img_size × img_size, 3-channel uint8)
      - 3D NIfTI chunks (nifti_size × nifti_size × depth_z, float32 + uint8 seg)

    Intensity normalization is performed at the volume level (1–99 percentile
    of the full 3-D volume) to ensure a consistent scale within each subject
    and comparable ranges across subjects.

    Parameters
    ----------
    root_ts           : TotalSegmentator dataset root directory.
    output_dir        : Where to write the processed dataset.
    organs            : Organ list (default = ALL_ORGANS, all 50).
    img_size          : PNG in-plane resolution (default 128).
    min_organ_pixels  : Min foreground pixels required to save a PNG slice.
    skip_existing     : Skip subjects whose NIfTI output folder already exists.
    depth_z           : Fixed z-dimension for every 3D NIfTI volume (default 32).
    nifti_size        : NIfTI in-plane resolution (default 256).
    family_filter     : 'dominant' = only subjects in the most common organ
                        family; 'all' = all subjects regardless of family.

    Returns
    -------
    (df_2d, df_3d)  — also saved as CSV in output_dir:
        df_totalsegmentator.csv      (2D, per-slice)
        df_totalsegmentator_3d.csv   (3D, per-NIfTI-part)
    """
    if organs is None:
        organs = DEFAULT_ORGANS

    n_classes = len(organs) + 1  # background + organs

    # -- Select subjects by organ family ----------------------------------------
    print(f"[preprocess] Scanning organ families over {len(organs)} organs …")
    families = analyze_organ_families(root_ts, organs)
    print(f"  {len(families)} distinct famil{'y' if len(families) == 1 else 'ies'} found.")
    for fam, sids_fam in sorted(families.items(), key=lambda x: -len(x[1]))[:5]:
        print(f"    {len(sids_fam):4d} subjects | {len(fam)} organs present")

    if family_filter == 'dominant':
        dominant = max(families, key=lambda k: len(families[k]))
        subjects_to_process = families[dominant]
        organs = [o for o in organs if o in dominant]
        n_classes = len(organs) + 1
        print(f"\n  → Dominant family: {len(subjects_to_process)} subjects, "
              f"{len(organs)} organs.")
    else:
        subjects_to_process = [s for slist in families.values() for s in slist]
        print(f"\n  → Processing all {len(subjects_to_process)} subjects.")

    # -- Subject metadata -------------------------------------------------------
    df_info     = ExtractInfosTotalSegmentator(root_ts, organs=organs)
    df_info_map = {r['Patient_Name']: r for _, r in df_info.iterrows()}

    os.makedirs(output_dir, exist_ok=True)
    n_subjects = len(subjects_to_process)

    print(f"\n[preprocess] n_classes={n_classes}  depth_z={depth_z}  "
          f"nifti_size={nifti_size}  img_size={img_size}")
    print(f"  Organs: {organs[:5]} … (total {len(organs)})")
    print(f"  Output: {output_dir}\n")

    records_2d: list[dict] = []
    records_3d: list[dict] = []

    for subj_idx, sid in enumerate(subjects_to_process):
        row = df_info_map.get(sid)
        if row is None:
            continue

        patient_dir = os.path.join(output_dir, sid)
        img_out_dir = os.path.join(patient_dir, 'images_3ch')
        seg_out_dir = os.path.join(patient_dir, 'segmentations')
        nifti_dir   = os.path.join(patient_dir, 'nifti')

        # -- Skip if fully processed -------------------------------------------
        if skip_existing and os.path.exists(nifti_dir):
            if os.path.exists(img_out_dir):
                for fname in natsorted(f for f in os.listdir(img_out_dir)
                                       if f.endswith('.png')):
                    records_2d.append(_make_2d_record(
                        img_out_dir, seg_out_dir, fname, sid, row))
            for nf in natsorted(f for f in os.listdir(nifti_dir)
                                 if f.endswith('_img.nii.gz')):
                pidx = int(nf.split('_part')[1].split('_')[0])
                ip = os.path.join(nifti_dir, nf)
                sp = ip.replace('_img.nii.gz', '_seg.nii.gz')
                records_3d.append(_make_3d_record(ip, sp, pidx, depth_z, sid, row))
            continue

        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(seg_out_dir, exist_ok=True)

        # -- Load MRI volume ---------------------------------------------------
        try:
            nii_img    = nib.load(row['Path_Image_Origin'])
            vol        = nii_img.get_fdata()
            zooms      = nii_img.header.get_zooms()[:3]
            slice_axis = int(np.argmax(zooms))
            voxsz_z    = float(zooms[slice_axis])
        except Exception as e:
            print(f"[WARN] Cannot load {row['Path_Image_Origin']}: {e}")
            continue

        # -- Volume-level normalization parameters (consistent scale) ----------
        vmin, vmax = _volume_norm_params(vol)

        # -- Combine all organ masks into one multi-class volume ---------------
        try:
            mask = combine_organ_masks(
                row['Path_Mask_Origin'], organs, reference_shape=vol.shape)
        except Exception as e:
            print(f"[WARN] Cannot load masks for {sid}: {e}")
            continue

        n_slices  = vol.shape[slice_axis]
        slice_cnt = 0

        nifti_imgs:  list[np.ndarray] = []
        nifti_masks: list[np.ndarray] = []

        for z in range(n_slices):
            img_slice  = np.take(vol,  z, axis=slice_axis)
            mask_slice = np.take(mask, z, axis=slice_axis)

            # Normalize using the volume-level parameters
            norm_slice = _normalize(img_slice, vmin, vmax)

            # -- NIfTI accumulation: ALL slices, 256×256 -----------------------
            img_nifti  = cv2.resize(norm_slice,
                                    (nifti_size, nifti_size),
                                    interpolation=cv2.INTER_LINEAR)
            mask_nifti = cv2.resize(mask_slice.astype(np.float32),
                                    (nifti_size, nifti_size),
                                    interpolation=cv2.INTER_NEAREST).astype(np.uint8)
            nifti_imgs.append(img_nifti)
            nifti_masks.append(mask_nifti)

            # -- PNG slices: only if enough foreground pixels, 128×128 ---------
            if np.sum(mask_slice > 0) < min_organ_pixels:
                continue

            img_resized  = cv2.resize(norm_slice,
                                      (img_size, img_size),
                                      interpolation=cv2.INTER_LINEAR)
            mask_resized = cv2.resize(mask_slice.astype(np.float32),
                                      (img_size, img_size),
                                      interpolation=cv2.INTER_NEAREST).astype(np.uint8)

            img_3ch = np.stack([(img_resized * 255).astype(np.uint8)] * 3, axis=-1)

            fname    = f"{sid}_{slice_cnt:04d}.png"
            cv2.imwrite(os.path.join(img_out_dir, fname), img_3ch)
            cv2.imwrite(os.path.join(seg_out_dir, fname), mask_resized)

            records_2d.append(_make_2d_record(
                img_out_dir, seg_out_dir, fname, sid, row,
                slice_axis=slice_axis))
            slice_cnt += 1

        # -- Save NIfTI parts --------------------------------------------------
        parts = _save_nifti_parts(
            nifti_imgs, nifti_masks, nifti_dir,
            sid, depth_z, voxsz_z, nifti_size)
        for p in parts:
            records_3d.append(_make_3d_record(
                p['nifti_img_path'], p['nifti_seg_path'],
                p['part_idx'], p['n_slices_raw'], sid, row,
                slice_axis=slice_axis))

        if (subj_idx + 1) % 25 == 0 or subj_idx == n_subjects - 1:
            print(f"  [{subj_idx+1:4d}/{n_subjects}] {sid}: "
                  f"{slice_cnt} PNG slices, {len(parts)} NIfTI parts")

    # -- Save DataFrames -------------------------------------------------------
    df_2d = pd.DataFrame(records_2d)
    df_3d = pd.DataFrame(records_3d)

    df_2d.to_csv(os.path.join(output_dir, 'df_totalsegmentator.csv'),    index=False)
    df_3d.to_csv(os.path.join(output_dir, 'df_totalsegmentator_3d.csv'), index=False)

    print(f"\nDone: {len(df_2d):,} PNG slices | {len(df_3d):,} NIfTI parts "
          f"from {n_subjects} subjects")
    print(f"  n_classes={n_classes}  NIfTI shape={nifti_size}×{nifti_size}×{depth_z}")

    return df_2d, df_3d
