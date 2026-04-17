"""
Merge per-architecture dataframes and build the global QC dataframe.

Roles:
  1. Concatenate all per-architecture DFs.
  2. Compute the DSC bin (for analysis).
  3. Optionally merge with the old QC dataset
     (/home/jorfo/Documents/Donnees/QC_Data_2024/datas/df_2D_ultbal.csv).
  4. Save df_global.csv, df_train_global.csv, df_test_global.csv.

Can also be used standalone:
    python build_final_dataframe.py --output_dir ./output
                                    [--merge_old]
                                    [--test_ratio 0.15]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))


# -- Expected columns in per-architecture DFs ----------------------------------

EXPECTED_COLS = [
    'arch', 'encoder_name', 'model_id', 'epoch', 'target_dsc', 'phase',
    'image_path', 'gt_path', 'pred_path',
    'Patient_Name', 'DS_Origin', 'Pathological_Group', 'ED_or_ES',
    # 2D per-slice metrics
    'dc_class1', 'dc_class2', 'dc_class3', 'dc_class4',
    'mvsf_class1', 'mvsf_class2', 'mvsf_class3', 'mvsf_class4',
    'mean_dc',
    # 3D volumetric metrics (same value repeated for every slice of the patient)
    'dc3d_class1', 'dc3d_class2', 'dc3d_class3', 'dc3d_class4',
    'mvsf3d_class1', 'mvsf3d_class2', 'mvsf3d_class3', 'mvsf3d_class4',
    'mean_dc3d',
]


# -- Main function -------------------------------------------------------------

def build_global_df(
    dfs: list[pd.DataFrame],
    n_bins: int = 20,
    primary_class: int = 1,
    old_dataset_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Concatenate multiple per-architecture dataframes and produce the global DF.

    Parameters
    ----------
    dfs : list[pd.DataFrame]
        One DataFrame per architecture, from generate_per_arch.
    n_bins : int
        Number of bins for the dc_bin column.
    primary_class : int
        Primary class for dc_bin computation (e.g. 1 = Myo).
    old_dataset_path : str | None
        Path to the old QC CSV (df_2D_ultbal.csv or similar).
        If provided and valid, both are merged.

    Returns
    -------
    pd.DataFrame
    """
    if not dfs:
        raise ValueError("The list of dataframes is empty.")

    # Concatenate
    df = pd.concat(dfs, ignore_index=True)

    # Ensure missing columns (e.g. if an architecture did not generate class 4)
    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Compute dc_bin on the primary class
    col_primary = f'dc_class{primary_class}'
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df['dc_bin'] = pd.cut(
        df[col_primary].clip(0.0, 1.0),
        bins=bins, labels=False, include_lowest=True
    )

    # -- Merge with old dataset (optional) -------------------------------------
    if old_dataset_path and os.path.exists(old_dataset_path):
        df_old = _load_old_dataset(old_dataset_path, n_bins, primary_class, bins)
        if df_old is not None:
            df = pd.concat([df, df_old], ignore_index=True)
            print(f"[build_final_df] Merged with old dataset: +{len(df_old):,} rows")
    elif old_dataset_path:
        print(f"[build_final_df] Old dataset not found: {old_dataset_path}")

    print(f"[build_final_df] Global dataframe: {len(df):,} rows, "
          f"{df['model_id'].nunique() if 'model_id' in df.columns else '?'} architectures")
    return df


def _load_old_dataset(
    path: str,
    n_bins: int,
    primary_class: int,
    bins: np.ndarray,
) -> Optional[pd.DataFrame]:
    """
    Load and harmonize the old QC dataset to the new global DF format.

    Columns from the old format (dc_class1, vol_class1, etc.) are renamed
    to mvsf_class1 for consistency. Missing columns are set to NaN.
    A 'DS_Origin' = 'legacy' and 'arch' = 'legacy_TF' marker is added.
    """
    try:
        df_old = pd.read_csv(path)
    except Exception as e:
        print(f"[build_final_df] Unable to read {path}: {e}")
        return None

    # Rename vol_class -> mvsf_class columns (old format)
    rename_map = {}
    for c in range(5):
        if f'vol_class{c}' in df_old.columns:
            rename_map[f'vol_class{c}'] = f'mvsf_class{c}'
    if rename_map:
        df_old = df_old.rename(columns=rename_map)

    # Missing identification columns in the old format
    if 'arch'         not in df_old.columns: df_old['arch']         = 'legacy_TF'
    if 'encoder_name' not in df_old.columns: df_old['encoder_name'] = 'DenseUNet'
    if 'model_id'     not in df_old.columns: df_old['model_id']     = 'legacy_TF_DenseUNet'
    if 'epoch'        not in df_old.columns: df_old['epoch']        = np.nan
    if 'target_dsc'   not in df_old.columns: df_old['target_dsc']   = np.nan
    if 'phase'        not in df_old.columns: df_old['phase']        = 'legacy'
    if 'DS_Origin'    not in df_old.columns: df_old['DS_Origin']    = 'legacy'

    # 'names' -> image_path / pred_path (no absolute path in old format)
    if 'names' in df_old.columns and 'image_path' not in df_old.columns:
        df_old['image_path'] = df_old['names']
        df_old['pred_path']  = df_old.get('model_folder', '') + df_old['names'].fillna('')

    # Recompute dc_bin
    col_primary = f'dc_class{primary_class}'
    if col_primary in df_old.columns:
        df_old['dc_bin'] = pd.cut(
            df_old[col_primary].clip(0.0, 1.0),
            bins=bins, labels=False, include_lowest=True
        )

    return df_old


# -- Train / Test split by patient --------------------------------------------

def train_test_split_by_patient(
    df: pd.DataFrame,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_by: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataframe into train and test without mixing slices
    from the same patient (patient-level split).

    Parameters
    ----------
    df : pd.DataFrame
        Global dataframe.
    test_ratio : float
        Test set fraction.
    stratify_by : str | None
        Column for stratification (e.g. 'DS_Origin'). If None: random split.

    Returns
    -------
    df_train, df_test
    """
    rng = np.random.default_rng(seed)

    if stratify_by and stratify_by in df.columns:
        # Stratified split per stratum
        test_patients = []
        for stratum, sub in df.groupby(stratify_by):
            patients = sub['Patient_Name'].unique()
            rng.shuffle(patients)
            n_test = max(1, int(len(patients) * test_ratio))
            test_patients.extend(patients[:n_test])
    else:
        patients = df['Patient_Name'].unique()
        rng.shuffle(patients)
        n_test   = max(1, int(len(patients) * test_ratio))
        test_patients = list(patients[:n_test])

    test_patients_set = set(test_patients)
    is_test = df['Patient_Name'].isin(test_patients_set)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


# -- Standalone CLI ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Merge per-architecture dataframes.'
    )
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Folder containing the dataframes/ subfolder')
    parser.add_argument('--merge_old', action='store_true',
                        help='Merge with the old QC dataset (config.OLD_QC_DATASET_PATH)')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Test set fraction (default: 0.15)')
    parser.add_argument('--stratify', type=str, default='DS_Origin',
                        help='Stratification column for the split (default: DS_Origin)')
    args = parser.parse_args()

    import config as cfg
    from glob import glob

    # Load all per-architecture CSVs
    df_paths = glob(os.path.join(args.output_dir, 'dataframes', 'df_*.csv'))
    if not df_paths:
        print(f"No CSV found in {args.output_dir}/dataframes/")
        sys.exit(1)

    dfs = []
    for p in df_paths:
        df_a = pd.read_csv(p)
        print(f"  Loaded: {os.path.basename(p)}  ({len(df_a):,} rows)")
        dfs.append(df_a)

    old_path = cfg.OLD_QC_DATASET_PATH if args.merge_old else None

    df_global = build_global_df(
        dfs,
        n_bins=cfg.N_BINS,
        primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
        old_dataset_path=old_path,
    )

    # Save global
    global_path = os.path.join(args.output_dir, 'df_global.csv')
    df_global.to_csv(global_path, index=False)
    print(f"\nSaved: {global_path}  ({len(df_global):,} rows)")

    # Train / test split
    df_train, df_test = train_test_split_by_patient(
        df_global, test_ratio=args.test_ratio, stratify_by=args.stratify
    )
    train_path = os.path.join(args.output_dir, 'df_train_global.csv')
    test_path  = os.path.join(args.output_dir, 'df_test_global.csv')
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path,  index=False)
    print(f"Train: {train_path}  ({len(df_train):,} rows)")
    print(f"Test : {test_path}   ({len(df_test):,} rows)")


if __name__ == '__main__':
    main()
