"""
PyTorch inference for cardiac segmentation.

Produces identical output to the TensorFlow version:
  - Reads 128x128 RGB PNGs
  - Predicts class probabilities, applies argmax
  - Post-processes with largest connected component
  - Saves segmentation masks as single-channel PNGs (integer class labels)

This ensures full compatibility with the downstream QC pipeline.
"""

import os
import numpy as np
import cv2
import torch

from DSCreation.DSCreation.DSAnalysis import get_paths_from_dataset_DF
from Segmentation.Inference.ImageProcessing import getLargestConnectedComponent_2D


def inference_on_dataset_pytorch(seg_model, df_experiment, folder_save, device=None):
    """
    Run inference on a dataset and save predictions as PNGs.

    Parameters
    ----------
    seg_model : torch.nn.Module
        Trained PyTorch segmentation model.
    df_experiment : pd.DataFrame
        Experiment dataframe (same as TF version).
    folder_save : str
        Root folder to save predictions.
    device : str or None
        "cuda", "cpu", or None (auto-detect).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    seg_model.eval()
    seg_model.to(device)

    x_all_filenames, _, _ = get_paths_from_dataset_DF(df_experiment)

    with torch.no_grad():
        for x_all in x_all_filenames:
            row = df_experiment[df_experiment["Patient_Name"] == x_all.split("/")[-3]]
            name = row["Patient_Name"].values[0]
            future_patient_folder = os.path.join(
                folder_save, row["DS_Origin"].values[0], name
            )

            if not os.path.exists(future_patient_folder):
                os.makedirs(os.path.join(future_patient_folder, "segmentations"))

            # Load and preprocess (same as TF: /255, shape (1, 3, 128, 128))
            img = cv2.imread(x_all).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)

            # Predict
            logits = seg_model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            res = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            # Post-process (identical to TF version)
            res = getLargestConnectedComponent_2D(res)

            suffix = x_all.split("/")[-1]
            cv2.imwrite(
                os.path.join(future_patient_folder, "segmentations", suffix), res
            )
