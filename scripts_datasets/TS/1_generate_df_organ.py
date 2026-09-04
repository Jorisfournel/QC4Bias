
import sys, os
import pandas as pd
import nibabel as nib
import numpy as np
import cv2
#sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from src.load import combine_organ_masks
from src.normalize import ALL_ORGANS

def main():

    ROOT_TS    = '/home/fournel/Documents/Données/QC4Bias/TotalsegmentatorMRI_dataset_v200/'
    OUTPUT_DIR = '../2_TS_IRM/dataset/'

    df_meta = pd.read_csv(os.path.join(ROOT_TS, 'meta.csv'), sep=';')

    df_organs = pd.DataFrame(columns = ['axis', 'image_id'] + ALL_ORGANS)

    rows_axis = []
    row_organs_basis = {}

    for organ in ALL_ORGANS:
        row_organs_basis[organ] = False

    #### Récupérer axes et organes présents pour chaque patient

    for _, patient in df_meta.iterrows():

        try:
            nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
            #vol        = nii_img.get_fdata()
            patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))

            seg, _ = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
            uniques = np.unique(seg)
            organs_present = [ALL_ORGANS[val-1] for val in uniques[1:]]
            
            row_organs = row_organs_basis.copy()
            for organ in organs_present:
                row_organs[organ] = True
            
            row_organs['image_id'] = patient['image_id'] 
            row_organs['axis'] = patient['axis'] 
            
            df_organs.loc[len(df_organs)] = row_organs

            rows.append(patient)
            
        except:
            continue


    df_organs.to_csv('/home/fournel/Documents/Données/QC4Bias/Test_Dataset_Final/TotalSegmentator/df_organ_volumes.csv', index=False)

if name == '__main__':
    main()