"""
Short test experiment: trains a UNet for 2 epochs on Test_Dataset_Final
to verify the full pipeline (train → inference → QC → pseudo-labels) works.
"""

import os
import sys
import pandas as pd
import numpy as np
from glob import glob
from natsort import natsorted

from qc4bias.segmentation.generator.pytorch_generator import get_train_test_dataloaders
from qc4bias.segmentation.training.pytorch_trainer import train_seg_model_pytorch
from qc4bias.segmentation.inference.pytorch_inference import inference_on_dataset_pytorch
from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics
from qc4bias.evaluation.inference.qc_inference import PerformQC, AddSlicePosition


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # ── Load dataset ──
    root_df_final = "Test_Dataset_Final/"
    df_path = os.path.join(root_df_final, "df_dataset.csv")

    if not os.path.exists(df_path):
        print(f"ERROR: {df_path} not found. Run from the QC4Bias root directory.")
        sys.exit(1)

    df_final = pd.read_csv(df_path)

    # Fix paths to be relative to current dir
    df_final["Path_Patient_DS"] = df_final["Path_Patient_DS"].apply(
        lambda el: os.path.join(root_df_final, "/".join(el.split("/")[-2:]))
    )

    # Use a small subset for this test (limit to 5 patients)
    unique_patients = df_final["Patient_Name"].unique()[:5]
    df_final = df_final[df_final["Patient_Name"].isin(unique_patients)].copy()

    # Split: 3 DA, 1 DB, 1 DC
    patients_list = df_final["Patient_Name"].unique()
    n_patients = len(patients_list)
    df_final["Usage"] = "DA"
    if n_patients >= 3:
        df_final.loc[df_final["Patient_Name"] == patients_list[-2], "Usage"] = "DB"
        df_final.loc[df_final["Patient_Name"] == patients_list[-1], "Usage"] = "DC"

    # Ensure Pathological_Group exists
    if "Pathological_Group" not in df_final.columns:
        df_final["Pathological_Group"] = "Healthy"

    name_experience = "TEST_SHORT"
    folder_exp = os.path.join("Experiments", name_experience)
    os.makedirs(folder_exp, exist_ok=True)
    df_final.to_csv(os.path.join(folder_exp, "df_experiment.csv"), index=False)

    # ── Parameters ──
    n_classes = 5
    batch_size = 4
    num_epochs = 2  # Very short, just to test the pipeline

    df_experiment = df_final
    df_current_pseudo = pd.DataFrame()
    bias_axis = "Pathological_Group"
    group_train_DA = "Healthy"

    # ── Build DataLoaders ──
    print("Building DataLoaders...")
    train_loader, val_loader, n_gt_human, n_gt_pseudo = get_train_test_dataloaders(
        df_experiment, df_current_pseudo, bias_axis, group_train_DA,
        n_classes, batch_size, num_workers=0,  # 0 workers for debugging
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print(f"GT human: {n_gt_human}, GT pseudo: {n_gt_pseudo}")

    # ── Create step folder ──
    folder_current_step = os.path.join(folder_exp, f"{name_experience}_Training_1_GT_{n_gt_human}_PL_0")
    for subdir in ["Predictions_DB_DC", "Weights", "Plots/Step_Monitoring", "Quality"]:
        os.makedirs(os.path.join(folder_current_step, subdir), exist_ok=True)

    # ── Train ──
    print(f"\nTraining UNet for {num_epochs} epochs...")
    seg_model = train_seg_model_pytorch(
        folder_current_step, train_loader, val_loader, n_classes, num_epochs,
        arch="unet", encoder_name="resnet18", encoder_weights="imagenet",
        lr=1e-3, weight_decay=1e-5,
    )
    print("Training complete!")

    # ── Inference ──
    df_non_DA = df_experiment[df_experiment["Usage"] != "DA"]
    if len(df_non_DA) > 0:
        print("\nRunning inference on DB/DC...")
        inference_on_dataset_pytorch(
            seg_model, df_non_DA,
            os.path.join(folder_current_step, "Predictions_DB_DC"),
        )
        print("Inference complete!")

        # ── Check output files ──
        pred_files = glob(os.path.join(folder_current_step, "Predictions_DB_DC", "**", "segmentations", "*.png"), recursive=True)
        print(f"Prediction files generated: {len(pred_files)}")

        # ── GT Metrics ──
        df_non_DA_GT = df_non_DA[df_non_DA["Has_Mask"] == "GT"]
        if len(df_non_DA_GT) > 0:
            print("\nComputing GT metrics...")
            classes_names = ["BG", "Myo", "Tra", "Cav", "MP"]
            metrics_2D, metrics_3D = get_GT_metrics(
                folder_current_step, df_non_DA_GT, classes_names
            )
            print(f"GT 3D metrics computed for {len(metrics_3D)} patients")
            print(metrics_3D[["Patient_Name", "DSC Myo", "DSC Cav+"]].head())

        # ── QC (requires QC model weights — skip if unavailable) ──
        qc_weights_exist = os.path.exists("Evaluation_3/Weights/model_dc_2DRes_One.h5")
        if qc_weights_exist:
            print("\nRunning QC...")
            qc_2D, qc_3D = PerformQC(["Tra"], df_non_DA, folder_current_step)
            print(f"QC 3D computed for {len(qc_3D)} patients")
        else:
            print("\nSkipping QC (no QC model weights found at Evaluation_3/Weights/)")
    else:
        print("No DB/DC data to run inference on")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    print(f"Results in: {folder_current_step}")


if __name__ == "__main__":
    main()
