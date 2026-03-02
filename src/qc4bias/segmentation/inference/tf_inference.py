import os
import pandas as pd
import numpy as np
import cv2

from qc4bias.ds_creation.analysis import get_paths_from_dataset_DF
from qc4bias.segmentation.inference.image_processing import getLargestConnectedComponent_2D

def inference_on_dataset(seg_model, df_experiment, folder_save):
    
    x_all_filenames, x_ada_filenames, _ = get_paths_from_dataset_DF(df_experiment)
    
    for x_all in x_all_filenames:

        row = df_experiment[df_experiment['Patient_Name'] == x_all.split('/')[-3]]
        name = row['Patient_Name'].values[0]
        future_patient_folder = os.path.join(folder_save, row['DS_Origin'].values[0], name)

        if not os.path.exists(future_patient_folder):
            os.makedirs(os.path.join(future_patient_folder, 'segmentations'))

        img = cv2.imread(x_all).reshape(1,128,128,3) / 255
        predicted_label = seg_model.predict(img)[0]
        res = np.argmax(predicted_label, axis=2).copy()
        res = getLargestConnectedComponent_2D(res)
      
        suffix = x_all.split('/')[-1]
      #preds_test[suffix] = res
        cv2.imwrite(os.path.join(future_patient_folder, 'segmentations', suffix), res)


