"""
Fusion des dataframes par architecture et construction du dataframe global QC.

Rôles :
  1. Concaténer tous les DF par architecture.
  2. Calculer le bin DSC (pour analyse).
  3. Fusionner optionnellement avec l'ancien dataset QC
     (/home/jorfo/Documents/Données/QC_Data_2024/datas/df_2D_ultbal.csv).
  4. Sauvegarder df_global.csv, df_train_global.csv, df_test_global.csv.

Peut aussi être utilisé en standalone :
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


# ── Colonnes attendues dans les DF par architecture ───────────────────────────

EXPECTED_COLS = [
    'arch', 'encoder_name', 'model_id', 'epoch', 'target_dsc', 'phase',
    'image_path', 'gt_path', 'pred_path',
    'Patient_Name', 'DS_Origin', 'Pathological_Group', 'ED_or_ES',
    'dc_class1', 'dc_class2', 'dc_class3', 'dc_class4',
    'mvsf_class1', 'mvsf_class2', 'mvsf_class3', 'mvsf_class4',
    'mean_dc',
]


# ── Fonction principale ───────────────────────────────────────────────────────

def build_global_df(
    dfs: list[pd.DataFrame],
    n_bins: int = 20,
    primary_class: int = 1,
    old_dataset_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Concatène plusieurs dataframes par architecture et produit le DF global.

    Parameters
    ----------
    dfs : list[pd.DataFrame]
        Un DataFrame par architecture, issus de generate_per_arch.
    n_bins : int
        Nombre de bins pour la colonne dc_bin.
    primary_class : int
        Classe principale pour le calcul de dc_bin (ex. 1 = Myo).
    old_dataset_path : str | None
        Chemin vers l'ancien CSV QC (df_2D_ultbal.csv ou similaire).
        Si fourni et valide, les deux sont fusionnés.

    Returns
    -------
    pd.DataFrame
    """
    if not dfs:
        raise ValueError("La liste de dataframes est vide.")

    # Concaténer
    df = pd.concat(dfs, ignore_index=True)

    # Assurer les colonnes manquantes (ex: si une archi n'a pas généré class 4)
    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Calculer dc_bin sur la classe principale
    col_primary = f'dc_class{primary_class}'
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df['dc_bin'] = pd.cut(
        df[col_primary].clip(0.0, 1.0),
        bins=bins, labels=False, include_lowest=True
    )

    # ── Fusion avec l'ancien dataset (optionnel) ─────────────────────────
    if old_dataset_path and os.path.exists(old_dataset_path):
        df_old = _load_old_dataset(old_dataset_path, n_bins, primary_class, bins)
        if df_old is not None:
            df = pd.concat([df, df_old], ignore_index=True)
            print(f"[build_final_df] Fusion avec ancien dataset : +{len(df_old):,} lignes")
    elif old_dataset_path:
        print(f"[build_final_df] Ancien dataset introuvable : {old_dataset_path}")

    print(f"[build_final_df] Dataframe global : {len(df):,} lignes, "
          f"{df['model_id'].nunique() if 'model_id' in df.columns else '?'} architectures")
    return df


def _load_old_dataset(
    path: str,
    n_bins: int,
    primary_class: int,
    bins: np.ndarray,
) -> Optional[pd.DataFrame]:
    """
    Charge et harmonise l'ancien dataset QC vers le format du nouveau DF global.

    Les colonnes de l'ancien format (dc_class1, vol_class1, etc.) sont renommées
    vers mvsf_class1 pour homogénéité. Les colonnes manquantes sont mises à NaN.
    Un marqueur 'DS_Origin' = 'legacy' et 'arch' = 'legacy_TF' est ajouté.
    """
    try:
        df_old = pd.read_csv(path)
    except Exception as e:
        print(f"[build_final_df] Impossible de lire {path} : {e}")
        return None

    # Renommage des colonnes vol_class → mvsf_class (ancien format)
    rename_map = {}
    for c in range(5):
        if f'vol_class{c}' in df_old.columns:
            rename_map[f'vol_class{c}'] = f'mvsf_class{c}'
    if rename_map:
        df_old = df_old.rename(columns=rename_map)

    # Colonnes d'identification manquantes dans l'ancien format
    if 'arch'         not in df_old.columns: df_old['arch']         = 'legacy_TF'
    if 'encoder_name' not in df_old.columns: df_old['encoder_name'] = 'DenseUNet'
    if 'model_id'     not in df_old.columns: df_old['model_id']     = 'legacy_TF_DenseUNet'
    if 'epoch'        not in df_old.columns: df_old['epoch']        = np.nan
    if 'target_dsc'   not in df_old.columns: df_old['target_dsc']   = np.nan
    if 'phase'        not in df_old.columns: df_old['phase']        = 'legacy'
    if 'DS_Origin'    not in df_old.columns: df_old['DS_Origin']    = 'legacy'

    # 'names' → image_path / pred_path (sans chemin absolu dans l'ancien format)
    if 'names' in df_old.columns and 'image_path' not in df_old.columns:
        df_old['image_path'] = df_old['names']
        df_old['pred_path']  = df_old.get('model_folder', '') + df_old['names'].fillna('')

    # Recalculer dc_bin
    col_primary = f'dc_class{primary_class}'
    if col_primary in df_old.columns:
        df_old['dc_bin'] = pd.cut(
            df_old[col_primary].clip(0.0, 1.0),
            bins=bins, labels=False, include_lowest=True
        )

    return df_old


# ── Train / Test split par patient ───────────────────────────────────────────

def train_test_split_by_patient(
    df: pd.DataFrame,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_by: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sépare le dataframe en train et test en ne mélangeant pas les slices
    d'un même patient (split au niveau patient).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe global.
    test_ratio : float
        Fraction du test set.
    stratify_by : str | None
        Colonne pour stratifier (ex. 'DS_Origin'). Si None : split aléatoire.

    Returns
    -------
    df_train, df_test
    """
    rng = np.random.default_rng(seed)

    if stratify_by and stratify_by in df.columns:
        # Split stratifié par strate
        test_patients = []
        for strate, sub in df.groupby(stratify_by):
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


# ── CLI standalone ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Fusion des dataframes par architecture.'
    )
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Dossier contenant le sous-dossier dataframes/')
    parser.add_argument('--merge_old', action='store_true',
                        help='Fusionner avec l\'ancien dataset QC (config.OLD_QC_DATASET_PATH)')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Fraction du test set (défaut: 0.15)')
    parser.add_argument('--stratify', type=str, default='DS_Origin',
                        help='Colonne de stratification pour le split (défaut: DS_Origin)')
    args = parser.parse_args()

    import config as cfg
    from glob import glob

    # Charger tous les CSVs par architecture
    df_paths = glob(os.path.join(args.output_dir, 'dataframes', 'df_*.csv'))
    if not df_paths:
        print(f"Aucun CSV trouvé dans {args.output_dir}/dataframes/")
        sys.exit(1)

    dfs = []
    for p in df_paths:
        df_a = pd.read_csv(p)
        print(f"  Chargé : {os.path.basename(p)}  ({len(df_a):,} lignes)")
        dfs.append(df_a)

    old_path = cfg.OLD_QC_DATASET_PATH if args.merge_old else None

    df_global = build_global_df(
        dfs,
        n_bins=cfg.N_BINS,
        primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
        old_dataset_path=old_path,
    )

    # Sauvegarde globale
    global_path = os.path.join(args.output_dir, 'df_global.csv')
    df_global.to_csv(global_path, index=False)
    print(f"\nSauvegardé : {global_path}  ({len(df_global):,} lignes)")

    # Split train / test
    df_train, df_test = train_test_split_by_patient(
        df_global, test_ratio=args.test_ratio, stratify_by=args.stratify
    )
    train_path = os.path.join(args.output_dir, 'df_train_global.csv')
    test_path  = os.path.join(args.output_dir, 'df_test_global.csv')
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path,  index=False)
    print(f"Train : {train_path}  ({len(df_train):,} lignes)")
    print(f"Test  : {test_path}   ({len(df_test):,} lignes)")


if __name__ == '__main__':
    main()
