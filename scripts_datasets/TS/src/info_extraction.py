
import os
import pandas as pd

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





    