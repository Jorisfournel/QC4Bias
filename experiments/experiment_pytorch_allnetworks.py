"""
Experiment script with PyTorch backend for segmentation.

Identical pipeline to Experiment17_1Do.py / Experiment18_1Do.py but uses
PyTorch + segmentation_models_pytorch for the segmentation model.

The QC, pseudo-labelling, and monitoring pipelines are unchanged.

Usage:
    python Experiment_PyTorch.py
"""

import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pandas as pd
from glob import glob
from natsort import natsorted

# ── PyTorch segmentation imports ──
from qc4bias.segmentation.generator.pytorch_generator import get_train_test_dataloaders
from qc4bias.segmentation.training.pytorch_trainer import train_seg_model_pytorch
from qc4bias.segmentation.inference.pytorch_inference import inference_on_dataset_pytorch

# ── Unchanged TensorFlow-based QC and evaluation imports ──
from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics
from qc4bias.evaluation.inference.qc_inference import PerformQC, AddSlicePosition
from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.mitigation.pseudo_labelling import GeneratePseudoWithQC
from qc4bias.integration.define_xp_ds import extract_experience_subsets


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# ── Dataset ──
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

# ── Experiment definition ──
name_experience = "XP_PyTorch_01"
bias_axis = "Pathological_Group"
group_train_DA = "Healthy"
n_train_DA = 100

folder_exp = os.path.join("Experiments", name_experience)
# Load existing experiment or create one:
# df_experiment = pd.read_csv(os.path.join(folder_exp, "df_experiment.csv"))

condition_DA = lambda df: (df["DS_Origin"] == "APHM")
condition_DB = None
df_final_DA, df_final_DB, df_final_DC = extract_experience_subsets(
    df_final, bias_axis, group_train_DA, n_train_DA,
    condition_DA, condition_DB, add_DC=1, proportion_DC=0.2,
)
df_final_DA["Usage"] = "DA"
df_final_DB["Usage"] = "DB"
df_final_DC["Usage"] = "DC"
df_experiment = pd.concat([df_final_DA, df_final_DB, df_final_DC])

if not os.path.exists(folder_exp):
    os.makedirs(folder_exp)
df_experiment.to_csv(os.path.join(folder_exp, "df_experiment.csv"))

# ── Segmentation parameters ──
segmentation_parameters = {
    "classes_names": ["BG", "Myo", "Tra", "Cav", "MP"],
    "n_classes": 5,
    "batch_size": 15,
    "n_epochs_basis": 600,
    "adapt_num_epochs": False,
}

# ── PyTorch model parameters ──
# Change these to try different architectures / backbones:
pytorch_parameters = {
    # ── Architecture ──────────────────────────────────────────────────────────
    # CNN rapides : unet, unetplusplus, deeplabv3plus, manet, fpn, linknet, pan
    # Transformers : segformer (mit_b0..b5), dpt, upernet
    # MedSAM      : medsam  (lent — 1024×1024 interne, séquentiel)
    # DINOv2      : arch="dpt", encoder_name="timm-vit_base_patch14_dinov2.lvd142m", target_size=196
    # ── Architecture ──────────────────────────────────────────────────────────
    # CNN rapides : unet, unetplusplus, deeplabv3plus, manet, fpn, linknet, pan
    # Transformers : segformer (mit_b0..b5), dpt, upernet
    # MedSAM      : medsam  (lent — 1024×1024 interne, séquentiel)
    # DINOv2      : dinov2  (ViT-B/14 + tête conv légère, target_size requis)
    "arch": "segformer",
    "encoder_name": "mit_b2", #"vit_base_patch14_dinov2.lvd142m",  # timm DINOv2-Base
    "encoder_weights": "imagenet",
    # DINOv2 utilise des patches 14×14 : target_size doit être un multiple de 14.
    # 196 = 14×14 — les images 128×128 sont redimensionnées avant le modèle,
    # puis les prédictions sont remises à 128×128 pour le pipeline QC aval.
    #"target_size": 196,
    # MedSAM uniquement (ignoré pour les autres architectures) :
    # "checkpoint_path": os.path.join(os.path.dirname(__file__), "..", "Weights", "medsam_vit_b.pth"),
    # "freeze_encoder": True,
    #"lr": 1e-4,          # LR réduit pour le fine-tuning de ViT
    #"weight_decay": 1e-5
    }

# ── SynthGMM augmentation ──
# Remplace l'IRM en entrée du modèle de segmentation par une image synthétique
# générée depuis le GT label (SynthSeg-style). Active la robustesse au contraste.
#   enabled  — True pour activer
#   p        — probabilité par sample (ex. 0.5 = 50% du temps)
#   mu_range / sigma_range — plages GMM normalisées [0,1]
#   apply_bias — champ de biais multiplicatif lisse
synth_gmm_parameters = {
    "enabled":     False,
    "p":           0.5,
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}

# ── Monitoring parameters ──
monitoring_parameters = {
    "monitoring_1": ["Pathological_Group", "ED_or_ES", "DS_Origin", "Machine"],
    "monitoring_2": ["Sex", "Age_group", "Weight_group", "Height_group"],
    "keep_path_groups": None,
    "keep_classes": ["DSC Myo", "DSC Cav+"],
}

# ── QC parameters ──
list_model_names = ["Tra", "MC_1Do_ultbal"]

# ── Selection criteria for pseudo-labels ──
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
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

num_trainings = 2
hp_max_ratio = False

classes_names = segmentation_parameters["classes_names"]
n_classes = segmentation_parameters["n_classes"]
batch_size = segmentation_parameters["batch_size"]
n_epochs_basis = segmentation_parameters["n_epochs_basis"]
adapt_num_epochs = segmentation_parameters["adapt_num_epochs"]

for k in range(1, num_trainings + 1):
    print(f"\n{'='*60}")
    print(f"Step {k}/{num_trainings}")
    print(f"{'='*60}")

    # Load pseudo-labels from previous step
    if k > 1:
        folder_previous_steps = natsorted(
            glob(os.path.join(folder_exp, name_experience + "_Training_*"))
        )
        folder_previous_step = folder_previous_steps[k - 2]
        df_current_pseudo = pd.read_csv(
            os.path.join(folder_previous_step, "df_pseudo_labels.csv")
        )
        df_current_pseudo["Root_Pred"] = df_current_pseudo["Step"].apply(
            lambda el: os.path.join(folder_previous_steps[el - 1], "Predictions_DB_DC")
        )
    else:
        df_current_pseudo = pd.DataFrame()

    # Build DataLoaders
    train_loader, val_loader, n_gt_human, n_gt_pseudo = get_train_test_dataloaders(
        df_experiment, df_current_pseudo, bias_axis, group_train_DA,
        n_classes, batch_size, hp_max_ratio=hp_max_ratio,
        target_size=pytorch_parameters.get("target_size", None),
        synth_gmm_cfg=synth_gmm_parameters,
    )

    # Create step folder
    id_current_step = (
        f"{name_experience}_Training_{k}_GT_{n_gt_human}_PL_{n_gt_pseudo}"
    )
    folder_current_step = os.path.join(folder_exp, id_current_step)

    if not os.path.exists(folder_current_step):
        os.makedirs(os.path.join(folder_current_step, "Predictions_DB_DC"))
        os.makedirs(os.path.join(folder_current_step, "Weights"))
        os.makedirs(os.path.join(folder_current_step, "Plots", "Step_Monitoring"))
        os.makedirs(os.path.join(folder_current_step, "Quality"))

    # Compute number of epochs
    if adapt_num_epochs:
        num_epochs = int(
            (n_epochs_basis * n_gt_human / batch_size) / len(train_loader)
        )
    else:
        num_epochs = n_epochs_basis

    print(f"Epochs: {num_epochs}")

    # ── Train PyTorch model ──
    seg_model = train_seg_model_pytorch(
        folder_current_step, train_loader, val_loader, n_classes, num_epochs,
        **pytorch_parameters,
    )

    # ── Inference (output format identical to TF → QC pipeline unchanged) ──
    inference_on_dataset_pytorch(
        seg_model,
        df_experiment[df_experiment["Usage"] != "DA"],
        os.path.join(folder_current_step, "Predictions_DB_DC"),
        target_size=pytorch_parameters.get("target_size", None),
    )

    # ── GT evaluation (unchanged) ──
    df_experiment_nonDA = df_experiment[df_experiment["Usage"] != "DA"]
    df_experiment_nonDA_GT = df_experiment_nonDA[df_experiment_nonDA["Has_Mask"] == "GT"]
    metrics_2D, metrics_3D = get_GT_metrics(
        folder_current_step, df_experiment_nonDA_GT, classes_names
    )

    # ── QC evaluation (unchanged, still TensorFlow) ──
    qc_2D, qc_3D = PerformQC(
        list_model_names,
        df_experiment[df_experiment["Usage"] != "DA"],
        folder_current_step,
    )

    metrics_2D = AddSlicePosition(metrics_2D, column="names")
    qc_2D = AddSlicePosition(qc_2D, column="Path")

    # ── Monitoring plots (unchanged) ──
    folder_save = os.path.join(folder_current_step, "Plots", "Step_Monitoring")
    SaveMonitoringBoxplots(
        qc_2D.copy(), qc_3D.copy(), metrics_2D.copy(), metrics_3D.copy(),
        monitoring_parameters.copy(), folder_save, equalize_GT_QC=True,
    )

    # ── Pseudo-label generation (unchanged) ──
    df_pseudo = GeneratePseudoWithQC(
        k, qc_2D, qc_3D, criteria, df_current_pseudo, folder_current_step,
        n_max_filtering=0, level_filtering="2D",
        delete_parameters={"do": True, "rate": 0.5, "delay": 6},
    )

