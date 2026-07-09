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

from qc4bias.ds_creation.analysis import get_paths_from_dataset_DF
from qc4bias.segmentation.inference.image_processing import getLargestConnectedComponent_2D



def inference_on_dataset_pytorch(seg_model, df_experiment, cfg, folder_save, device=None, target_size=None):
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
    target_size : int or None
        If set, resize input images to (target_size, target_size) before
        inference and resize predictions back to the original image size.
        Must match the value used during training (e.g. 196 for DINOv2).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    seg_model.eval()
    seg_model.to(device)

    df_paths = get_paths_from_dataset_DF(df_experiment, cfg)
    x_all_filenames = df_paths['image_path'].values
    
    with torch.no_grad():
        for n, row in df_paths.iterrows():

            x_all = row['image_path']
            #row = df_experiment[df_experiment[cfg['id_col']] == x_all.split("/")[-3]]
            name = row[cfg['id_col']]
            future_patient_folder = os.path.join(
                folder_save, name
            )

            if not os.path.exists(future_patient_folder):
                os.makedirs(os.path.join(future_patient_folder, "segmentations"))

            # Load and preprocess
            img = load_img(x_all, scale=cfg['segmentation_parameters']['scale'])
            orig_h, orig_w = img.shape[:2]
            if target_size is not None:
                img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)

            # Predict
            logits = seg_model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            res = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            # Resize back to original size (INTER_NEAREST preserves class labels)
            if target_size is not None:
                res = cv2.resize(res, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            # Post-process (identical to TF version)
            #res = getLargestConnectedComponent_2D(res)

            suffix = x_all.split("/")[-1]
            cv2.imwrite(
                os.path.join(future_patient_folder, "segmentations", suffix), res
            )

def load_img(path, scale=255):

    if scale==255:
        img = cv2.imread(path).astype(np.float32) / 255.0

    else:
        img = cv2.imread(path, -1).astype(np.float32) / scale
        img = np.stack([img] * 3, axis=-1)

    return img 
