
import sys, os
import pandas as pd
import nibabel as nib
import numpy as np
import cv2
#sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.normalize import ALL_ORGANS

from src.load import combine_organ_masks, save_nifti_v2, save_nifti
from src.resample import get_best_dim, resample_TS_case

import cfg

def main():

    ROOT_TS    = cfg.ROOT_TS
    OUTPUT_DS_DIR = cfg.OUTPUT_DIR
    os.makedirs(OUTPUT_DS_DIR, exist_ok=True)
    df_meta = pd.read_csv(os.path.join(ROOT_TS, 'meta.csv'), sep=';')

    df_organs = pd.DataFrame(columns = ['axis', 'image_id'] + ALL_ORGANS)

    row_organs_basis = {}

    for organ in ALL_ORGANS:
        row_organs_basis[organ] = False

    #### Récupérer axes et organes présents pour chaque patient
    rows = []

    for _, patient in df_meta.iterrows():
        if _ > 50:
            break
        try:
            nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
            #vol        = nii_img.get_fdata()
            patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))

            seg, affine = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
            uniques = np.unique(seg)
            organs_present = [ALL_ORGANS[val-1] for val in uniques[1:]]

            if not os.path.exists(os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz')):
                save_nifti(seg, affine, os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz'))
                print('Saved all organs for :', patient['image_id'])

            row_organs = row_organs_basis.copy()
            for organ in organs_present:
                row_organs[organ] = True
            
            row_organs['image_id'] = patient['image_id'] 
            row_organs['axis'] = patient['axis'] 
            
            df_organs.loc[len(df_organs)] = row_organs

            rows.append(patient)
            
        except:
            continue


    df_organs.to_csv(os.path.join(OUTPUT_DS_DIR, "df_organs.csv"), index=False)


    # Restrict data to subjects with liver and extract spacing statistics for resampling

    df_liver = df_organs[df_organs['liver'] == True]

    rows = []

    for n, patient in df_liver.iterrows():

        nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
        #vol        = nii_img.get_fdata()
        patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))
        sx,sy,sz,_ = np.abs(np.diag(nii_img.affine.round(2)))
        patient['sx'] = sx
        patient['sy'] = sy
        patient['sz'] = sz
        patient['dimx'], patient['dimy'], patient['dimz'] = nii_img.shape
        patient['dx'], patient['dy'], patient['dz'] = patient['dimx']*patient['sx'], patient['dimy']*patient['sy'], patient['dimz']*patient['sz']
        rows.append(patient)

    df_liver = pd.DataFrame(rows)

    # Exclusion of non-axial acquisitions
    df_liver = df_liver[df_liver['axis'] == 2]

    # Compute median resolution
    sx_new, sy_new, sz_new = df_liver[['sx', 'sy', 'sz']].median()

    print("Median spacing is: ", sx_new, sy_new, sz_new)

    # Compute future dimension
    dimy = round(df_liver['dx'].median() / sy_new) + 1
    best_dim = get_best_dim(dimy)
    print("Best x/y dim is", best_dim)
    # 2. Create TSDataset
    rows = []
    for n, patient in df_liver.reset_index().iterrows():
        if patient['image_id'] in ['s0327', 's0571', 's0332', 's0381']:
            continue
                                
        vol_fixe, seg_fixe = resample_TS_case(ROOT_TS, patient, ALL_ORGANS, new_spacing=(sx_new, sy_new, sz_new), fixed_xydim = best_dim, )
        lungr_val = ALL_ORGANS.index('lung_right') + 1
        lungl_val = ALL_ORGANS.index('lung_left') + 1
        
        seg_fixe[seg_fixe == lungr_val] = 0
        seg_fixe[seg_fixe == lungl_val] = 0
        
        spacing = (sx_new, sy_new, sz_new)

        # Sauvegarde au format Nifti
        os.makedirs(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'Nifti'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'PNG'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'PNG', 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'PNG', 'segmentations'), exist_ok=True)
        save_nifti_v2(vol_fixe, spacing, os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'Nifti', patient['image_id'] + '.nii.gz'))
        save_nifti_v2(seg_fixe, spacing, os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'Nifti', patient['image_id'] + '_mask.nii.gz'))

        # Sauvegarde au format png
        for i in range(seg_fixe.shape[0]):
            
            im_2D, seg_2D = vol_fixe[i,:,:], seg_fixe[i,:,:]
            cv2.imwrite(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'PNG', 'images', patient['image_id'] + '_00' + str(i+1) + '.png'), (im_2D*65535).astype(np.uint16))
            cv2.imwrite(os.path.join(OUTPUT_DS_DIR, patient['image_id'], 'PNG', 'segmentations', patient['image_id'] + '_00' + str(i+1) + '.png'), seg_2D)
                
        # Récupération des meta-informations et ajout au tableau final

        row_meta = df_meta[df_meta['image_id'] == patient['image_id']]
        z = {**patient, **row_meta} 

        if n == 0:
            df_qc4bias = pd.DataFrame(z)
        else:
            df_qc4bias.loc[len(df_qc4bias)+1] = z

    df_qc4bias.to_csv(f'{OUTPUT_DS_DIR}/df_totalsegmentator.csv')    


if __name__ == '__main__':
    main()