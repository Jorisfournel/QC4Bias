import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ── PyTorch segmentation imports ──
from qc4bias.segmentation.generator.pytorch_generator import get_train_test_dataloaders
from qc4bias.segmentation.training.pytorch_trainer import train_seg_model_pytorch
from qc4bias.segmentation.inference.pytorch_inference import inference_on_dataset_pytorch

# ── Unchanged TensorFlow-based QC and evaluation imports ──
from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics
from qc4bias.evaluation.inference.qc_inference import AddSlicePositionv2, qc_inference
from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.mitigation.pseudo_labelling import GeneratePseudoWithQC
from qc4bias.integration.define_xp_ds import extract_experience_subsets

from qc4bias.visualization.plotsv2 import load_previous_step_QC, prepare_metadata, GeneratePlotsBias

# 1. Définir un fichier de configuration
import yaml
import pandas as pd
from glob import glob
from natsort import natsorted
import os

def main():

    cfg = yaml.safe_load(open("config_xp1.yaml", 'r'))

    # ── Dataset ──
    root_df_final = cfg['ROOT_DATASET']

    df_final = pd.read_csv(os.path.join(root_df_final, cfg['NAME_DF']))

    # ═══════════════════════════════════════════════════════════════════════════════
    # CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════════
    df_final["Path_Patient_DS"] = cfg['ROOT_DATASET'] + df_final[cfg['id_col']]
    folder_exp = os.path.join(cfg['save_dir'], cfg['name_experience'])

    if "Has_Mask" not in df_final.columns:
        df_final["Has_Mask"] = "GT"

    df_final_DA, df_final_DB, df_final_DC = extract_experience_subsets(
        df_final, cfg['bias_axis'], cfg['group_train_DA'], cfg['n_train_DA'],
        cfg['condition_DA'], cfg['condition_DB'], add_DC=0, proportion_DC=0.2,
    )

    df_final_DA["Usage"] = "DA"
    df_final_DB["Usage"] = "DB"
    df_final_DC["Usage"] = "DC"

    df_experiment = pd.concat([df_final_DA, df_final_DB, df_final_DC])

    if not os.path.exists(folder_exp):
        os.makedirs(folder_exp)
        
    df_experiment.to_csv(os.path.join(folder_exp, "df_experiment.csv"))

    # ── Segmentation parameters ──
    segmentation_parameters = cfg['segmentation_parameters']

    # ── PyTorch model parameters ──
    # Change these to try different architectures / backbones:
    pytorch_parameters = cfg['segmentation_model']

    # ── SynthGMM augmentation ──
    synth_gmm_parameters = cfg['synth_gmm_parameters']


    # ── Monitoring parameters ──
    monitoring_parameters = cfg['monitoring_parameters']

    # ── QC parameters ──
    list_model_names = cfg['list_model_names']

    # ── Selection criteria for pseudo-labels ──
    criteria = cfg['criteria']

    # ═══════════════════════════════════════════════════════════════════════════════
    # TRAINING LOOP
    # ═══════════════════════════════════════════════════════════════════════════════

    num_trainings = segmentation_parameters["num_trainings"]
    hp_max_ratio = segmentation_parameters["hp_max_ratio"]  
    batch_size = segmentation_parameters["batch_size"]
    n_classes = segmentation_parameters["n_classes"]
    bias_axis = cfg['bias_axis']
    group_train_DA = cfg['group_train_DA']
    name_experience = cfg['name_experience']
    adapt_num_epochs = segmentation_parameters['adapt_num_epochs']
    n_epochs_basis = segmentation_parameters['n_epochs_basis']

    for k in range(1, num_trainings + 1):
        print(f"\n{'='*60}")
        print(f"Step {k}/{num_trainings}")
        print(f"{'='*60}")

        folder_previous_steps = natsorted(
                glob(os.path.join(folder_exp, name_experience + "_Training_*"))
            )
        if len(folder_previous_steps) >= k:
            print(f"Step {k} already done, jumping to the next")
            continue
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
            df_experiment, df_current_pseudo, cfg, segmentation_parameters,
            synth_gmm_cfg=synth_gmm_parameters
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
            df_experiment[df_experiment["Usage"] != "DA"], cfg,
            os.path.join(folder_current_step, "Predictions_DB_DC"),
            target_size=segmentation_parameters.get("img_size", None),
            
        )

        # ── GT evaluation (unchanged) ──
        df_experiment_nonDA = df_experiment[df_experiment["Usage"] != "DA"]
        df_experiment_nonDA_GT = df_experiment_nonDA[df_experiment_nonDA["Has_Mask"] == "GT"]
        metrics_2D, metrics_3D = get_GT_metrics(
            folder_current_step, df_experiment_nonDA_GT, cfg
        )
        metrics_2D = AddSlicePositionv2(metrics_2D, cfg, column="suffix", n_categories=15)
        qc_2D, qc_3D = qc_inference(metrics_2D, metrics_3D, cfg, segmentation_parameters)
        qc_2D.to_csv(os.path.join(folder_current_step, 'Quality', 'QC_2D.csv'), index=False)
        qc_3D.to_csv(os.path.join(folder_current_step, 'Quality', 'QC_3D.csv'), index=False)

        qc_2D_mask, qc_3D_mask = qc_inference(metrics_2D, metrics_3D, cfg, segmentation_parameters, mask_only=True)
        qc_2D_mask.to_csv(os.path.join(folder_current_step, 'Quality', 'QC_2D_Mask.csv'), index=False)
        qc_3D_mask.to_csv(os.path.join(folder_current_step, 'Quality', 'QC_3D_Mask.csv'), index=False)


        metrics = {}
        metrics['metrics_2D'] = metrics_2D.copy()
        metrics['metrics_3D'] = metrics_3D.copy()
        metrics['qc_2D'] = qc_2D_mask.copy()
        metrics['qc_3D'] = qc_3D_mask.copy()

        for key in metrics.keys():    
            #metrics[key] = metrics[key].rename(columns=monitoring_parameters['replace'])
            metrics[key] = prepare_metadata(metrics[key], monitoring_parameters)  
            metrics[key] = metrics[key][metrics[key]['Field Strength'] == 3].reset_index()

        output_dir = os.path.join(folder_current_step, 'Plots2')

        metrics = GeneratePlotsBias(metrics, monitoring_parameters, output_dir, compare=True)

        n_max_filtering = cfg['max_pseudo_step']

        if k < 3:
            n_max_filtering /= 4
        elif 3 <= k < 5:
            n_max_filtering /= 2

        df_pseudo = GeneratePseudoWithQC(
        k, qc_2D_mask, qc_3D_mask, cfg, df_current_pseudo, folder_current_step,
        n_max_filtering=n_max_filtering, n_min_filtering=cfg['min_pseudo_step'], level_filtering="2D",
        delete_parameters={"do": True, "rate": 0.5, "delay": 6},
    )


if __name__ == '__main__':
    main()
