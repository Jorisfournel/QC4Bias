"""
Re-lance PerformQC uniquement pour MC_1Do_ultbal sur les prédictions déjà
générées dans XP_PyTorch_01 Training 1, puis régénère les sorties
(Mix CSV, monitoring boxplots, pseudo-labels).

Usage:
    cd /home/jorfo/Documents/Codage/Jupyter_Clean/QC4Bias
    python experiments/rerun_qc_mc1do_training1.py
"""

import os
import pandas as pd
from natsort import natsorted
from glob import glob

from qc4bias.evaluation.inference.qc_inference import (
    ControlQuality, AddSlicePosition
)
from qc4bias.evaluation.inference.qc_inference import CombineTwoQCDicts
from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.mitigation.pseudo_labelling import GeneratePseudoWithQC

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  (copié depuis experiment_pytorch.py — ne pas modifier)
# ═══════════════════════════════════════════════════════════════════════════════

root_df_final = "Test_Dataset_Final/"
df_final = pd.read_csv(os.path.join(root_df_final, "df_dataset.csv"))
df_final["Path_Patient_DS"] = df_final["Path_Patient_DS"].apply(
    lambda el: "/".join(el.split("/")[6:])
)
df_final.loc[
    (df_final["DS_Origin"] == "M&M") & (df_final["Machine"] == "Siemens 1.5T"),
    "Machine",
] = "Siemens 3T"
df_final["Sex"] = df_final["Sex"].apply(lambda el: "F" if el == "0.0" else el)

name_experience = "XP_PyTorch_01"
folder_exp = os.path.join("Experiments", name_experience)

monitoring_parameters = {
    "monitoring_1": ["Pathological_Group", "ED_or_ES", "DS_Origin", "Machine"],
    "monitoring_2": ["Sex", "Age_group", "Weight_group", "Height_group"],
    "keep_path_groups": None,
    "keep_classes": ["DSC Myo", "DSC Cav+"],
}

criteria = {
    "3D_in": {
        "DSC Myo": ["sup", 0.86], "MVSF Myo": ["inf", 0.1],
        "DSC Cav+": ["sup", 0.92], "MVSF Cav+": ["inf", 0.1],
        "DSC Tra": ["sup", 0.61], "MVSF Tra": ["inf", 0.25],
        "DSC MP": ["sup", 0.78], "MVSF MP": ["inf", 0.15],
    },
    "2D_in": {
        "DSC Myo": ["sup", 0.88], "MVSF Myo": ["inf", 0.08],
        "DSC Cav+": ["sup", 0.93], "MVSF Cav+": ["inf", 0.08],
        "DSC Tra": ["sup", 0.62], "MVSF Tra": ["inf", 0.2],
        "DSC MP": ["sup", 0.78], "MVSF MP": ["inf", 0.15],
    },
    "2D_out": {
        "DSC Myo": ["sup", 0.85], "MVSF Myo": ["inf", 0.15],
        "DSC Cav+": ["sup", 0.8], "MVSF Cav+": ["inf", 0.15],
        "DSC Tra": ["sup", 0.62], "MVSF Tra": ["inf", 0.2],
    },
    "Groups": ["Healthy"],
    "DS_Origin": ["APHM", "M&M", "Pheno"],
    "gap HCM": 0.005,
    "gap ES": 0.012,
}

# ═══════════════════════════════════════════════════════════════════════════════
# IDENTIFICATION DU DOSSIER TRAINING 1
# ═══════════════════════════════════════════════════════════════════════════════

k = 1
all_training_folders = natsorted(
    glob(os.path.join(folder_exp, name_experience + "_Training_*"))
)
folder_current_step = all_training_folders[k - 1]
print(f"Dossier Training 1 : {folder_current_step}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DU DATAFRAME D'EXPÉRIENCE
# ═══════════════════════════════════════════════════════════════════════════════

df_experiment = pd.read_csv(os.path.join(folder_exp, "df_experiment.csv"))
df_experiment_nonDA = df_experiment[df_experiment["Usage"] != "DA"]

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 : RE-LANCER ControlQuality pour MC_1Do_ultbal uniquement
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 1 : QC MC_1Do_ultbal ---")

from qc4bias.evaluation.models.qc_unet_uk import get_QC_unet

model_qc = get_QC_unet(
    k=45,
    weights_path="/home/jorfo/Documents/Codage/Jupyter_Clean/QC4Bias/Evaluation_3/Weights/model_dc_2D_UO_ultbal_1Do.hdf5",
)

qc_2D_mc, qc_3D_mc = ControlQuality(
    df_experiment_nonDA,
    folder_current_step,
    "1Do_IM",
    model_qc,
    MC=True,
    sharpen=False,
    drop_image=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 : MISE À JOUR DU MIX (Tra + nouveaux scores MC_1Do_ultbal)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 2 : Mise à jour des fichiers Mix ---")

# On recharge le Mix existant comme base "Tra" (il contient déjà DSC Tra/Cav/MP)
quality_folder = os.path.join(folder_current_step, "Quality")
qc_2D_tra = pd.read_csv(os.path.join(quality_folder, "QC_2D_Mix.csv"), index_col=0)
qc_3D_tra = pd.read_csv(os.path.join(quality_folder, "QC_3D_Mix.csv"), index_col=0)

# Reconstruction des dicts pour CombineTwoQCDicts
dfs_2D = {"Tra": qc_2D_tra, "MC_1Do_ultbal": qc_2D_mc}
dfs_3D = {"Tra": qc_3D_tra, "MC_1Do_ultbal": qc_3D_mc}

list_model_names = ["Tra", "MC_1Do_ultbal"]
qc_2D = CombineTwoQCDicts(dfs_2D, list_model_names, "2D", mvsf=True)
qc_3D = CombineTwoQCDicts(dfs_3D, list_model_names, "3D", mvsf=True)

qc_3D.to_csv(os.path.join(quality_folder, "QC_3D_Mix.csv"))
qc_2D.to_csv(os.path.join(quality_folder, "QC_2D_Mix.csv"))
print("Mix CSV mis à jour.")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 : AJOUT DE LA POSITION DES COUPES
# ═══════════════════════════════════════════════════════════════════════════════

metrics_2D = pd.read_csv(os.path.join(quality_folder, "metrics_2D.csv"))
metrics_3D = pd.read_csv(os.path.join(quality_folder, "metrics_3D.csv"))

metrics_2D = AddSlicePosition(metrics_2D, column="names")
qc_2D = AddSlicePosition(qc_2D, column="Path")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 : RÉGÉNÉRATION DES BOXPLOTS DE MONITORING
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 3 : Régénération des boxplots ---")

folder_save = os.path.join(folder_current_step, "Plots", "Step_Monitoring")
SaveMonitoringBoxplots(
    qc_2D.copy(), qc_3D.copy(), metrics_2D.copy(), metrics_3D.copy(),
    monitoring_parameters.copy(), folder_save, equalize_GT_QC=True,
)
print("Boxplots régénérés.")

# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : RÉGÉNÉRATION DES PSEUDO-LABELS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n--- Étape 4 : Régénération des pseudo-labels ---")

df_pseudo = GeneratePseudoWithQC(
    k, qc_2D, qc_3D, criteria, pd.DataFrame(), folder_current_step,
    n_max_filtering=0, level_filtering="2D",
    delete_parameters={"do": True, "rate": 0.5, "delay": 6},
)
print("Pseudo-labels régénérés.")
print("\nTerminé.")
