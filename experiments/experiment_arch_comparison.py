"""
Comparaison de 4 architectures de segmentation sur le même jeu de données.

Pour chaque architecture, un seul entraînement est effectué, puis le modèle QC
MC_1Do_ultbal est appliqué via ControlQualityv2 (drop_image=True).

Architectures testées (diversité maximale) :
  - unet          : CNN, skip-connections symétriques          (ResNet-50)
  - segformer     : Transformer hiérarchique, décodeur MLP     (MiT-B2)
  - deeplabv3plus : ASPP, récepteur global via dilatation       (ResNet-50)
  - fpn           : Pyramide de features multi-échelle          (EfficientNet-B4)

Sortie : Experiments/XP_ArchComparison/{arch_name}/

Usage :
    python experiments/experiment_arch_comparison.py
"""

import os

import pandas as pd
from glob import glob
from natsort import natsorted

# ── PyTorch segmentation ──
from qc4bias.segmentation.generator.pytorch_generator import get_train_test_dataloaders
from qc4bias.segmentation.training.pytorch_trainer import train_seg_model_pytorch
from qc4bias.segmentation.inference.pytorch_inference import inference_on_dataset_pytorch

# ── QC + évaluation ──
from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics
from qc4bias.evaluation.inference.qc_inference import ControlQualityv2, AddSlicePosition
from qc4bias.evaluation.models.qc_unet_uk import get_QC_unet
from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.integration.define_xp_ds import extract_experience_subsets


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION COMMUNE
# ═══════════════════════════════════════════════════════════════════════════════

os.environ['CUDA_VISIBLE_DEVICES'] = "0"

import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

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

# ── Experiment commun ──
bias_axis      = "Pathological_Group"
group_train_DA = "Healthy"
n_train_DA     = 100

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

# ── Dossier racine de comparaison ──
XP_ROOT = os.path.join("Experiments", "XP_ArchComparison")
os.makedirs(XP_ROOT, exist_ok=True)

# Sauvegarder le dataset commun une seule fois
df_experiment.to_csv(os.path.join(XP_ROOT, "df_experiment_common.csv"), index=False)

# ── Segmentation ──
segmentation_parameters = {
    "classes_names": ["BG", "Myo", "Tra", "Cav", "MP"],
    "n_classes":     5,
    "batch_size":    15,
    "n_epochs_basis": 600,
    "adapt_num_epochs": False,
}

# ── SynthGMM désactivé pour comparaison pure architectures ──
synth_gmm_parameters = {
    "enabled":     False,
    "p":           0.5,
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}

# ── Monitoring ──
monitoring_parameters = {
    "monitoring_1": ["Pathological_Group", "ED_or_ES", "DS_Origin", "Machine"],
    "monitoring_2": ["Sex", "Age_group", "Weight_group", "Height_group"],
    "keep_path_groups": None,
    "keep_classes": ["DSC Myo", "DSC Cav+"],
}

# ── 4 architectures à comparer ──
ARCHITECTURES = [
    {
        "name":             "unet_resnet50",
        "arch":             "unet",
        "encoder_name":     "resnet50",
        "encoder_weights":  "imagenet",
    },
    {
        "name":             "segformer_mitb2",
        "arch":             "segformer",
        "encoder_name":     "mit_b2",
        "encoder_weights":  "imagenet",
    },
    {
        "name":             "deeplabv3plus_resnet50",
        "arch":             "deeplabv3plus",
        "encoder_name":     "resnet50",
        "encoder_weights":  "imagenet",
    },
    {
        "name":             "fpn_efficientnetb4",
        "arch":             "fpn",
        "encoder_name":     "efficientnet-b4",
        "encoder_weights":  "imagenet",
    },
]

# ── Modèle QC (chargé une seule fois, partagé par toutes les architectures) ──
print("\nChargement du modèle QC MC_1Do_ultbal …")
model_qc = get_QC_unet(
    k=45,
    weights_path=os.path.join(
        os.path.dirname(__file__), "..",
        "Evaluation_3", "Weights", "model_dc_2D_UO_ultbal_1Do.hdf5",
    ),
)
print("Modèle QC chargé.")


# ═══════════════════════════════════════════════════════════════════════════════
# BOUCLE SUR LES ARCHITECTURES
# ═══════════════════════════════════════════════════════════════════════════════

classes_names     = segmentation_parameters["classes_names"]
n_classes         = segmentation_parameters["n_classes"]
batch_size        = segmentation_parameters["batch_size"]
n_epochs_basis    = segmentation_parameters["n_epochs_basis"]
adapt_num_epochs  = segmentation_parameters["adapt_num_epochs"]

df_experiment_nonDA = df_experiment[df_experiment["Usage"] != "DA"]
df_nonDA_GT         = df_experiment_nonDA[df_experiment_nonDA["Has_Mask"] == "GT"]

for arch_cfg in ARCHITECTURES:
    arch_name = arch_cfg["name"]
    pytorch_parameters = {k: v for k, v in arch_cfg.items() if k != "name"}

    print(f"\n{'='*60}")
    print(f"Architecture : {arch_name}")
    print(f"{'='*60}")

    folder_arch = os.path.join(XP_ROOT, arch_name)
    os.makedirs(os.path.join(folder_arch, "Predictions_DB_DC"), exist_ok=True)
    os.makedirs(os.path.join(folder_arch, "Weights"),           exist_ok=True)
    os.makedirs(os.path.join(folder_arch, "Plots", "Step_Monitoring"), exist_ok=True)
    os.makedirs(os.path.join(folder_arch, "Quality"),           exist_ok=True)

    # ── DataLoaders ──
    train_loader, val_loader, n_gt_human, n_gt_pseudo = get_train_test_dataloaders(
        df_experiment, pd.DataFrame(), bias_axis, group_train_DA,
        n_classes, batch_size, hp_max_ratio=False,
        target_size=pytorch_parameters.get("target_size", None),
        synth_gmm_cfg=synth_gmm_parameters,
    )

    # ── Nombre d'époques ──
    if adapt_num_epochs:
        num_epochs = int(
            (n_epochs_basis * n_gt_human / batch_size) / len(train_loader)
        )
    else:
        num_epochs = n_epochs_basis

    print(f"  GT: {n_gt_human} | Epochs: {num_epochs}")

    # ── Entraînement ──
    seg_model = train_seg_model_pytorch(
        folder_arch, train_loader, val_loader, n_classes, num_epochs,
        **pytorch_parameters,
    )

    # ── Inférence ──
    inference_on_dataset_pytorch(
        seg_model,
        df_experiment_nonDA,
        os.path.join(folder_arch, "Predictions_DB_DC"),
        target_size=pytorch_parameters.get("target_size", None),
    )

    # ── Évaluation GT ──
    metrics_2D, metrics_3D = get_GT_metrics(folder_arch, df_nonDA_GT, classes_names)

    # ── QC MC_1Do_ultbal via ControlQualityv2 ──
    print(f"  QC MC_1Do_ultbal …")
    qc_2D, qc_3D = ControlQualityv2(
        df_experiment_nonDA,
        folder_arch,
        "MC_1Do",
        model_qc,
        MC=True,
        sharpen=False,
        drop_image=True,
        batch_size=64,
    )
    print(f"  QC terminé.")

    # ── Position des coupes ──
    metrics_2D = AddSlicePosition(metrics_2D, column="names")
    qc_2D      = AddSlicePosition(qc_2D,      column="Path")

    # ── Boxplots de monitoring ──
    folder_save = os.path.join(folder_arch, "Plots", "Step_Monitoring")
    SaveMonitoringBoxplots(
        qc_2D.copy(), qc_3D.copy(), metrics_2D.copy(), metrics_3D.copy(),
        monitoring_parameters.copy(), folder_save, equalize_GT_QC=True,
    )
    print(f"  Boxplots sauvegardés → {folder_save}")

print(f"\n{'='*60}")
print("Toutes les architectures traitées.")
print(f"Résultats dans : {XP_ROOT}/")
print(f"{'='*60}")
