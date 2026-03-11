"""
Applique le QC uniquement MC_1Do_ultbal sur les prédictions XP18_1Do_noIM Training 1,
génère les nouvelles sorties dans Plots/Step_Monitoring/,
puis compare les stat_tables avec les anciennes dans Plots_old/Step_Monitoring/.

Usage:
    cd /home/jorfo/Documents/Codage/Jupyter_Clean/QC4Bias
    python experiments/rerun_qc_xp18_mc1do.py
"""

import os
import pandas as pd

from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics
from qc4bias.evaluation.inference.qc_inference import ControlQuality, AddSlicePosition
from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.mitigation.pseudo_labelling import GeneratePseudoWithQC

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

folder_current_step = "Experiments/XP_PyTorch_01/XP_PyTorch_01_Training_1_GT_894_PL_0/"
classes_names = ['BG', 'Myo', 'Tra', 'Cav', 'MP']

monitoring_parameters = {
    "monitoring_1": ["Pathological_Group", "ED_or_ES", "DS_Origin", "Machine"],
    "monitoring_2": ["Sex", "Age_group", "Weight_group", "Height_group"],
    "keep_path_groups": None,
    "keep_classes": ["DSC Myo", "DSC Cav+"],
}

# Critères limités à Myo + Cav+ : MC_1Do_ultbal ne prédit pas Tra/MP
criteria = {
    "3D_in": {
        "DSC Myo": ["sup", 0.86], "MVSF Myo": ["inf", 0.1],
        "DSC Cav+": ["sup", 0.92], "MVSF Cav+": ["inf", 0.1],
    },
    "2D_in": {
        "DSC Myo": ["sup", 0.88], "MVSF Myo": ["inf", 0.08],
        "DSC Cav+": ["sup", 0.93], "MVSF Cav+": ["inf", 0.08],
    },
    "2D_out": {
        "DSC Myo": ["sup", 0.85], "MVSF Myo": ["inf", 0.15],
        "DSC Cav+": ["sup", 0.8], "MVSF Cav+": ["inf", 0.15],
    },
    "Groups": ["Healthy"],
    "DS_Origin": ["APHM", "M&M", "Pheno"],
    "gap HCM": 0.005,
    "gap ES": 0.012,
}

# ═══════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DU DF_EXPERIMENT (réutilisé depuis XP_PyTorch_01 — même config)
# ═══════════════════════════════════════════════════════════════════════════════

df_experiment = pd.read_csv("Experiments/XP_PyTorch_01/df_experiment.csv")
df_experiment_nonDA = df_experiment[df_experiment["Usage"] != "DA"]
df_experiment_nonDA_GT = df_experiment_nonDA[df_experiment_nonDA["Has_Mask"] == "GT"]

# ═══════════════════════════════════════════════════════════════════════════════
# CRÉATION DES DOSSIERS MANQUANTS
# ═══════════════════════════════════════════════════════════════════════════════

for sub in ["Quality", os.path.join("Plots", "Step_Monitoring")]:
    os.makedirs(os.path.join(folder_current_step, sub), exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 : MÉTRIQUES GT
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 1 : Calcul des métriques GT ---")
metrics_2D, metrics_3D = get_GT_metrics(
    folder_current_step, df_experiment_nonDA_GT, classes_names
)
print("Métriques GT calculées.")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 : QC MC_1Do_ultbal uniquement
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 2 : QC MC_1Do_ultbal ---")

from qc4bias.evaluation.models.qc_unet_uk import get_QC_unet

model_qc = get_QC_unet(
    k=45,
    weights_path="QC/TrainQC/experiment/weights/legacy_gmm_merged_best.keras",
)

qc_2D, qc_3D = ControlQualityv2(
    df_experiment_nonDA,
    folder_current_step,
    "1Do_GMM",
    model_qc,
    MC=True,
    sharpen=False,
    drop_image=False,
    img_3ch=True,
    use_otsu_gmm=True,
    n_gmm_regions=32


)

print("QC MC_1Do_ultbal terminé.")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 : AJOUT DE LA POSITION DES COUPES + BOXPLOTS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 3 : Régénération des boxplots ---")

metrics_2D = AddSlicePosition(metrics_2D, column="names")
qc_2D = AddSlicePosition(qc_2D, column="Path")

folder_save = os.path.join(folder_current_step, "Plots", "Step_Monitoring")
SaveMonitoringBoxplots(
    qc_2D.copy(), qc_3D.copy(), metrics_2D.copy(), metrics_3D.copy(),
    monitoring_parameters.copy(), folder_save, equalize_GT_QC=True,
)
print("Boxplots régénérés dans Plots/Step_Monitoring/")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 : PSEUDO-LABELS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 4 : Pseudo-labels ---")
GeneratePseudoWithQC(
    1, qc_2D, qc_3D, criteria, pd.DataFrame(), folder_current_step,
    n_max_filtering=0, level_filtering="2D",
    delete_parameters={"do": True, "rate": 0.5, "delay": 6},
)
print("Pseudo-labels régénérés.")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : COMPARAISON ANCIENS vs NOUVEAUX STAT TABLES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("COMPARAISON OLD vs NEW (DSC Myo QC)")
print("="*70)

folder_old = os.path.join(folder_current_step, "Plots_old", "Step_Monitoring")
folder_new = os.path.join(folder_current_step, "Plots", "Step_Monitoring")

stat_files = [
    "stat_table_Pathological_Group.csv",
    "stat_table_DS_Origin.csv",
    "stat_table_Machine.csv",
    "stat_table_ED_or_ES.csv",
    "stat_table_Sex.csv",
    "stat_table_Age_group.csv",
]

for fname in stat_files:
    path_old = os.path.join(folder_old, fname)
    path_new = os.path.join(folder_new, fname)
    if not os.path.exists(path_old) or not os.path.exists(path_new):
        print(f"\n[SKIP] {fname} — fichier manquant")
        continue

    df_old = pd.read_csv(path_old, index_col=0)
    df_new = pd.read_csv(path_new, index_col=0)

    axis_name = fname.replace("stat_table_", "").replace(".csv", "")
    print(f"\n{'─'*60}")
    print(f"  {axis_name}")
    print(f"{'─'*60}")
    print("  ANCIEN (QC précédent) :")
    print(df_old.to_string())
    print("  NOUVEAU (MC_1Do_ultbal) :")
    print(df_new.to_string())

print("\nTerminé.")
