"""
Comparaison de 3 expériences QC sur les patients APHM (Test_Dataset_Final).

Expériences :
  1. nnunet  + SynthGMM
  2. legacy  + SynthGMM
  3. [meilleur] + image réelle (pas de GMM, p_zero_image=0)

Chaque expérience est lancée dans un sous-processus indépendant (isolation TF).
Le split train/test est sauvegardé après la première expérience pour être
rigoureusement identique entre toutes les expériences.

Usage :
    cd <racine projet>
    python QC/TrainQC/compare_archs.py
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd

_HERE    = os.path.dirname(os.path.abspath(__file__))
_PYTHON  = sys.executable
_OUT_DIR = os.path.join(_HERE, 'output_compare')
_CONFIGS = os.path.join(_OUT_DIR, 'configs')   # configs et launcher générés
_RESULTS = os.path.join(_OUT_DIR, 'results')

SPLIT_CSV_TRAIN = os.path.join(_OUT_DIR, 'split_train.csv')
SPLIT_CSV_TEST  = os.path.join(_OUT_DIR, 'split_test.csv')

# ── Paramètres communs ────────────────────────────────────────────────────────

BASE_CFG = dict(
    DF_SOURCES_PATH = os.path.join(_HERE, '..', 'Dataframes', 'df_APHM_tdf.csv'),
    TEST_PATIENT_FRACTION = 0.2,
    SPLIT_SEED            = 42,
    N_CLASSES    = 3,   # BG, Myo, Cav+ (clip 3,4 → 2 dans le générateur)
    K_FILTERS    = 45,
    BATCH_SIZE   = 8,
    N_EPOCHS     = 10,
    STEPS_PER_EPOCH = 300,
    LEARNING_RATE   = 1e-3,
    LR_DECAY        = 1e-5,
    P_ZERO_IMAGE     = 0.3,
    DSC_MIN_FOR_CROP = 0.7,
)

EXPERIMENTS = [
    dict(name='nnunet_gmm',  arch='nnunet', gmm=True,  p_zero=BASE_CFG['P_ZERO_IMAGE']),
    dict(name='legacy_gmm',  arch='legacy', gmm=True,  p_zero=BASE_CFG['P_ZERO_IMAGE']),
    # exp 3 est ajoutée dynamiquement après comparaison exp 1 et 2
]

# ── Génération du config Python à la volée ────────────────────────────────────

def make_config_src(exp: dict) -> str:
    """Génère le source Python d'un module config pour une expérience."""
    gmm_enabled = str(exp['gmm'])
    arch        = exp['arch']
    name        = exp['name']
    p_zero      = exp.get('p_zero', BASE_CFG['P_ZERO_IMAGE'])
    df_path     = os.path.realpath(BASE_CFG['DF_SOURCES_PATH'])
    lines = [
        "import os",
        f"GPU_ID = '0'",
        f"DF_SOURCES = [{{'path': r'{df_path}', 'format': 'new'}}]",
        "OLD_IMG_ROOT  = ''",
        "OLD_DATA_ROOT = ''",
        f"OUTPUT_DIR  = r'{_OUT_DIR}'",
        "WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')",
        "RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')",
        "FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')",
        f"TEST_PATIENT_FRACTION = {BASE_CFG['TEST_PATIENT_FRACTION']}",
        f"SPLIT_SEED            = {BASE_CFG['SPLIT_SEED']}",
        "FILTER_DS_ORIGIN          = None",
        "FILTER_PATHOLOGICAL_GROUP = None",
        f"N_CLASSES  = {BASE_CFG['N_CLASSES']}",
        f"MODEL_ARCH = '{arch}'",
        f"K_FILTERS  = {BASE_CFG['K_FILTERS']}",
        "IMG_SIZE   = 128",
        f"BATCH_SIZE      = {BASE_CFG['BATCH_SIZE']}",
        f"N_EPOCHS        = {BASE_CFG['N_EPOCHS']}",
        f"STEPS_PER_EPOCH = {BASE_CFG['STEPS_PER_EPOCH']}",
        f"LEARNING_RATE   = {BASE_CFG['LEARNING_RATE']}",
        f"LR_DECAY        = {BASE_CFG['LR_DECAY']}",
        f"MODEL_NAME      = '{name}'",
        f"P_ZERO_IMAGE     = {p_zero}",
        f"DSC_MIN_FOR_CROP = {BASE_CFG['DSC_MIN_FOR_CROP']}",
        f"SYNTH_GMM = {{'enabled': {gmm_enabled}, 'p': 1.0, "
        f"'mu_range': (0.0, 1.0), 'sigma_range': (0.0, 35.0/255.0), 'apply_bias': True}}",
    ]
    return "\n".join(lines)


# ── Launcher inline ───────────────────────────────────────────────────────────

LAUNCHER_SRC = "\n".join([
    "import sys, os, types",
    # launcher est dans output_compare/configs/ → remonter 2 niveaux pour TrainQC
    "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))",
    "cfg_path = sys.argv[1]",
    "sys.argv  = [sys.argv[0]]   # éviter que argparse voie le chemin config",
    "cfg_mod  = types.ModuleType('config_train')",
    "with open(cfg_path) as f:",
    "    exec(compile(f.read(), cfg_path, 'exec'), cfg_mod.__dict__)",
    "sys.modules['config_train'] = cfg_mod",
    "from train_qc import main",
    "main()",
])


# ── Split fixé ────────────────────────────────────────────────────────────────

def compute_and_save_split():
    """Calcule et sauvegarde le split patient-level une seule fois."""
    df_all = pd.read_csv(BASE_CFG['DF_SOURCES_PATH'])
    patients = df_all[['Patient_Name', 'DS_Origin']].drop_duplicates()
    rng = np.random.default_rng(BASE_CFG['SPLIT_SEED'])

    train_pats, test_pats = [], []
    for _, grp in patients.groupby('DS_Origin'):
        pats = grp['Patient_Name'].tolist()
        rng.shuffle(pats)
        n_test = max(1, round(len(pats) * BASE_CFG['TEST_PATIENT_FRACTION']))
        test_pats.extend(pats[:n_test])
        train_pats.extend(pats[n_test:])

    df_train = df_all[df_all['Patient_Name'].isin(train_pats)].reset_index(drop=True)
    df_test  = df_all[df_all['Patient_Name'].isin(test_pats)].reset_index(drop=True)

    os.makedirs(_OUT_DIR, exist_ok=True)
    df_train.to_csv(SPLIT_CSV_TRAIN, index=False)
    df_test.to_csv(SPLIT_CSV_TEST,   index=False)
    print(f"  Split sauvegardé : {df_train['Patient_Name'].nunique()} train /"
          f" {df_test['Patient_Name'].nunique()} test patients")
    return df_test


# ── Résultats ─────────────────────────────────────────────────────────────────

def load_results(model_name: str) -> pd.DataFrame | None:
    path = os.path.join(_RESULTS, f'df_ae_2D_{model_name}.csv')
    if not os.path.exists(path):
        print(f"  [WARN] Résultats introuvables : {path}")
        return None
    return pd.read_csv(path)


def print_comparison(results: dict):
    """Affiche un tableau MAE par classe et par expérience."""
    n_classes = BASE_CFG['N_CLASSES']
    header = f"{'Metric':<18}" + "".join(f"{k:>18}" for k in results)
    sep    = "─" * len(header)
    print(f"\n{'═' * len(header)}")
    print("  Comparaison MAE sur test set (APHM TDF, patients fixés)")
    print(f"{'═' * len(header)}")
    print(header)
    print(sep)

    rows = []
    for i in range(1, n_classes):    # skip BG
        for metric in ('dc', 'mvsf'):
            col  = f'ae_{metric}{i}'
            vals = {k: (df[col].mean() if df is not None and col in df.columns else float('nan'))
                    for k, df in results.items()}
            label = f'MAE {metric.upper()} class{i}'
            row_str = f"{label:<18}" + "".join(f"{v:>18.4f}" for v in vals.values())
            print(row_str)
            rows.append({'metric': label, **vals})

    # Résumé : MAE globale sur classes 1..N-1
    print(sep)
    for metric in ('dc', 'mvsf'):
        cols = [f'ae_{metric}{i}' for i in range(1, n_classes)]
        vals = {k: (df[[c for c in cols if c in df.columns]].values.mean()
                    if df is not None else float('nan'))
                for k, df in results.items()}
        label = f'MAE {metric.upper()} global'
        row_str = f"{label:<18}" + "".join(f"{v:>18.4f}" for v in vals.values())
        print(row_str)
    print(f"{'═' * len(header)}\n")

    return pd.DataFrame(rows)


# ── Runner ────────────────────────────────────────────────────────────────────

def run_experiment(exp: dict):
    """Lance une expérience dans un sous-processus isolé."""
    name = exp['name']
    print(f"\n{'━' * 60}")
    print(f"  Expérience : {name}  (arch={exp['arch']}, gmm={exp['gmm']})")
    print(f"{'━' * 60}")

    # Écrire le fichier de config temporaire
    cfg_src  = make_config_src(exp)
    os.makedirs(_CONFIGS, exist_ok=True)
    cfg_path = os.path.join(_CONFIGS, f'cfg_{name}.py')
    with open(cfg_path, 'w') as f:
        f.write(cfg_src)

    # Écrire le launcher
    launcher_path = os.path.join(_CONFIGS, '_launcher.py')
    with open(launcher_path, 'w') as f:
        f.write(LAUNCHER_SRC)

    env = os.environ.copy()
    env['PYTHONPATH'] = (
        os.path.join(os.path.dirname(_HERE), '..', 'src')
        + ':' + _HERE
        + ':' + env.get('PYTHONPATH', '')
    )
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'

    proc = subprocess.run(
        [_PYTHON, launcher_path, cfg_path],
        env=env,
        text=True,
    )
    if proc.returncode != 0:
        print(f"  [ERREUR] Expérience {name} — code retour {proc.returncode}")
    else:
        print(f"  [OK] Expérience {name} terminée.")


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    os.makedirs(_RESULTS, exist_ok=True)
    os.makedirs(_CONFIGS, exist_ok=True)

    # 1. Calculer et fixer le split
    print("\nCalcul du split patient-level …")
    compute_and_save_split()

    # 2. Exp 1 : nnunet + GMM
    run_experiment(EXPERIMENTS[0])

    # 3. Exp 2 : legacy + GMM
    run_experiment(EXPERIMENTS[1])

    # 4. Comparer exp 1 et 2 pour choisir l'arch de exp 3
    print("\nComparaison intermédiaire (exp 1 vs 2) …")
    res1 = load_results('nnunet_gmm')
    res2 = load_results('legacy_gmm')
    interim = {'nnunet_gmm': res1, 'legacy_gmm': res2}
    print_comparison(interim)

    mae1 = res1['ae_dc1'].mean() if res1 is not None else float('inf')
    mae2 = res2['ae_dc1'].mean() if res2 is not None else float('inf')
    best_arch = 'nnunet' if mae1 <= mae2 else 'legacy'
    print(f"  Meilleure architecture (MAE DSC Myo) : {best_arch.upper()}\n")

    # 5. Exp 3 : meilleur arch + image réelle (GMM désactivé, p_zero=0 → toujours image)
    exp3 = dict(name=f'{best_arch}_image', arch=best_arch, gmm=False, p_zero=0.0)
    run_experiment(exp3)

    # 6. Comparaison finale
    print("\nComparaison finale …")
    res3 = load_results(f'{best_arch}_image')
    all_results = {'nnunet_gmm': res1, 'legacy_gmm': res2,
                   f'{best_arch}_image': res3}
    df_cmp = print_comparison(all_results)

    cmp_path = os.path.join(_RESULTS, 'comparison.csv')
    df_cmp.to_csv(cmp_path, index=False)
    print(f"Tableau sauvegardé : {cmp_path}")


if __name__ == '__main__':
    main()
