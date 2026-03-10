"""
Prépare le dataframe fusionné pour l'entraînement QC sur le dataset APHM élargi.

Sources :
  1. QC/QC_DS/QC_DS_Archs_Failed/output/dataframes/*_minimal.csv
       → filtre DS_Origin == 'APHM'
       → image_path déjà en images_3ch (format 'new')
       → ajoute gt_otsu_path
  2. QC/Dataframes/df_2D_ultbal_APHM.csv
       → converti en format 'new' (image_path, pred_path, mvsf_class*)
       → image remappée vers images_3ch (Test_Dataset_Final)
       → filtre les 3 patients absents de Test_Dataset_Final

Sortie : QC/Dataframes/df_merged_aphm.csv (format 'new')

Usage :
    python scripts/prepare_merged_df.py
    python scripts/prepare_merged_df.py --check   # vérifie les chemins sur 100 lignes
"""

import os
import sys
import argparse
import pandas as pd
from glob import glob

# ── Racine du projet (2 niveaux au-dessus de scripts/) ───────────────────────
ROOT = '/disk01/Joris/Training/qc4bias'

ARCHS_DIR  = os.path.join('/disk01/Joris/Training', 'QC_DS_Archs',
                           'output', 'dataframes')
OLD_DF_PATH = os.path.join('/disk01/Joris/Training/UK_QC', 'df_2D_ultbal_APHM.csv')
OUT_PATH    = os.path.join(ROOT, 'QC', 'Dataframes', 'df_merged_aphm.csv')
TDF_ROOT    = os.path.join(ROOT, 'Test_Dataset_Final', 'APHM')

# Colonnes conservées dans le CSV final
FINAL_COLS = [
    'image_path', 'pred_path', 'gt_otsu_path',
    'Patient_Name', 'DS_Origin',
    'dc_class0', 'mvsf_class0',
    'dc_class1', 'mvsf_class1',
    'dc_class2', 'mvsf_class2',
    'mean_dc',
    'source',
]


# ── Partie 1 : nouveaux DFs (QC_DS_Archs_Failed) ─────────────────────────────

def load_arch_dfs() -> pd.DataFrame:
    files = sorted(glob(os.path.join(ARCHS_DIR, '*_minimal.csv')))
    if not files:
        print(f"[WARN] Aucun fichier *_minimal.csv dans {ARCHS_DIR}")
        return pd.DataFrame()

    print(f"  {len(files)} minimal DFs trouvés")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        aphm = df[df['DS_Origin'] == 'APHM'].copy()
        if len(aphm) == 0:
            continue

        # image_path pointe déjà vers images_3ch sur le serveur — OK tel quel
        # Extraire le suffix depuis pred_path (basename)
        suffix = aphm['pred_path'].apply(os.path.basename)

        # Construire gt_otsu_path à partir de image_path (remplacer dossier)
        aphm['gt_otsu_path'] = aphm['image_path'].str.replace(
            '/images_3ch/', '/segmentations_gt_otsu/', regex=False
        )

        aphm['source'] = aphm['model_id']
        dfs.append(aphm)

    if not dfs:
        return pd.DataFrame()

    out = pd.concat(dfs, ignore_index=True)
    print(f"  → {len(out):,} lignes APHM depuis les nouveaux DFs "
          f"({out['Patient_Name'].nunique()} patients, "
          f"{out['source'].nunique()} architectures)")
    return out


# ── Partie 2 : ancien DF (df_2D_ultbal_APHM.csv) ─────────────────────────────

def load_old_df() -> pd.DataFrame:
    df = pd.read_csv(OLD_DF_PATH)

    # Patients valides = présents dans Test_Dataset_Final/APHM/
    valid_patients = set(os.listdir(TDF_ROOT)) if os.path.exists(TDF_ROOT) else set()
    n_before = df['names'].nunique()
    df = df[df['names'].isin(valid_patients)].copy()
    n_after = df['names'].nunique()
    if n_before > n_after:
        print(f"  [INFO] Filtre patients absents de Test_Dataset_Final : "
              f"{n_before} → {n_after} patients")

    # Construire les chemins serveur
    df['Patient_Name'] = df['names']
    df['DS_Origin']    = 'APHM'

    df['image_path'] = (ROOT + '/Test_Dataset_Final/APHM/'
                        + df['names'] + '/images_3ch/' + df['suffix'])

    # pred_path : model_folder est relatif à ROOT
    # ex: 'QC/MM_QCDS/K36_target_05/197/' → ROOT/QC/MM_QCDS/.../197/{suffix}
    df['pred_path'] = '/disk01/Joris/Training/UK_QC/datas/QC' + '/' + df['model_folder'] + df['suffix']

    df['gt_otsu_path'] = (ROOT + '/Test_Dataset_Final/APHM/'
                          + df['names'] + '/segmentations_gt_otsu/' + df['suffix'])

    # Renommer vol_class → mvsf_class pour uniformiser
    df = df.rename(columns={
        'vol_class0': 'mvsf_class0',
        'vol_class1': 'mvsf_class1',
        'vol_class2': 'mvsf_class2',
    })

    df['source'] = df['model_folder'].str.extract(r'(K36[^/]*)', expand=False).fillna('K36_legacy')

    print(f"  → {len(df):,} lignes depuis df_2D_ultbal_APHM "
          f"({df['Patient_Name'].nunique()} patients)")
    return df


# ── Fusion et sauvegarde ───────────────────────────────────────────────────────

def merge_and_save(check_paths: bool = False):
    print("\n[1/3] Chargement des nouveaux DFs (architectures) …")
    df_new = load_arch_dfs()

    print("\n[2/3] Chargement de l'ancien DF (legacy K36) …")
    df_old = load_old_df()

    # Sélectionner les colonnes communes
    available = set(FINAL_COLS)
    dfs = []
    for df in [df_new, df_old]:
        if len(df) == 0:
            continue
        cols = [c for c in FINAL_COLS if c in df.columns]
        sub = df[cols].copy()
        # Compléter les colonnes manquantes à 0.0
        for c in FINAL_COLS:
            if c not in sub.columns:
                sub[c] = 0.0
        dfs.append(sub[FINAL_COLS])

    if not dfs:
        print("[ERREUR] Aucun dataframe chargé.")
        sys.exit(1)

    merged = pd.concat(dfs, ignore_index=True)

    print(f"\n[3/3] Fusion : {len(merged):,} lignes total "
          f"({merged['Patient_Name'].nunique()} patients uniques)")
    print(f"  Sources : {merged['source'].value_counts().head(5).to_dict()}")

    if check_paths:
        print("\n  Vérification des chemins (échantillon 100 lignes) …")
        sample = merged.sample(min(100, len(merged)), random_state=42)
        missing_img  = (~sample['image_path'].apply(os.path.exists)).sum()
        missing_pred = (~sample['pred_path'].apply(os.path.exists)).sum()
        missing_otsu = (~sample['gt_otsu_path'].apply(os.path.exists)).sum()
        print(f"  image_path manquantes  : {missing_img}/100")
        print(f"  pred_path manquantes   : {missing_pred}/100")
        print(f"  gt_otsu_path manquantes: {missing_otsu}/100")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    merged.to_csv(OUT_PATH, index=False)
    print(f"\n  Sauvegardé : {OUT_PATH}")
    print(f"  Colonnes   : {merged.columns.tolist()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true',
                        help='Vérifie que les chemins existent (échantillon)')
    args = parser.parse_args()
    merge_and_save(check_paths=args.check)
