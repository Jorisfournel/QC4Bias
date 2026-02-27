## Here we find function to analyze a created dataset: number of patients, meta-informations,
## file location, etc...

import os
import pandas as pd
from natsort import natsorted
from glob import glob
import shutil
import numpy as np
import cv2


def get_paths_from_dataset_DF(df, pseudo=False):
    # Beware to give patients with existing GT if to use for segmentation training generator
    # I

    x_alls = []
    x_adas = []
    ys = []
    
    if not pseudo:

        for _, row in df.iterrows():

            root = row['Path_Patient_DS']
        #has_gt = True if row['Has_Mask'] == 'GT'
            x_alls += natsorted(glob(os.path.join(root, 'images_3ch', '*')))
            x_adas += natsorted(glob(os.path.join(root, 'images_ada', '*')))
            ys += natsorted(glob(os.path.join(root, 'segmentations', '*')))
    
    else:
        
        for _, row in df.iterrows():

            root_im = row['Path_Patient_DS']

            root_pred = os.path.join(row['Root_Pred'], '/'.join(root_im.split('/')[-2:]))
            
            path_mask_pseudo = row['Path']
            path_suffix = path_mask_pseudo.split('/')[-1]

        #has_gt = True if row['Has_Mask'] == 'GT'
            x_alls.append(os.path.join(root_im, 'images_3ch', path_suffix))
            x_adas.append(os.path.join(root_im, 'images_ada', path_suffix))
            ys.append(os.path.join(root_pred, 'segmentations', path_mask_pseudo))

    return x_alls, x_adas, ys




def names_from_folder(PATH_TO_DATA):

    """ Récupère sous forme de dictionnaire et de liste le nom des patients d'un dossier
        avec le nombre d'images par patient.
    
    Args:
        PATH_TO_DATA: chemin vers le dossier contenant les images des patients
    
    Returns:
        n_file: dictionnaire avec les noms de patients en clé et le nombre d'images associé
        names: liste des patients par ordre alphabétique
    """
    
    n_file = {}
    paths = sorted(glob(PATH_TO_DATA + '*.png'))
    df = pd.DataFrame({"names" : paths})
    
    if 'Healthy' in PATH_TO_DATA:
        l = 33
    elif 'NCVG' in PATH_TO_DATA:
        l = 6
    else: 
        l = 12
        
    df["count"] = np.ones(len(paths))
    df["names"] = df["names"].apply(lambda el: el[len(PATH_TO_DATA):])
    df["names"] = df["names"].apply(lambda el: '_'.join(el.split('_')[:-1]))
   
    
    names = df["names"].unique()
    
    
    for name in names:
        k = np.random.randint(len(paths))
        while name not in paths[k]:
              k = np.random.randint(len(paths))
        img = cv2.imread(paths[k])
        width, height = img.shape[0], img.shape[1]
        n_file[name] = df[df['names'] == name]["count"].value_counts()[1]#, width, height]
        
    return n_file, sorted(names)
    
def PathsFromDatasetBasis(start_path, masks=True, gt=False):
    # Example usage
    """
    Creates a dataframe with the paths of images and segmentations for each patient
    
    We expect the basis dataset folder to have the following structure:
    
    images in png format are located in a templates_all and a templates_adapthist folders
    segmentations in png format are located in a On5 folder.
    
    The image and segmentation path are supposed to contain the name of the patient + _001.png...
    
    """
    
    df_paths = pd.DataFrame(columns=['Name', 'path_all', 'path_adapt', 'path_pseudo', 'path_gt'])
    
    folders_templates_all = find_folders(start_path, 'templates_all')
    folders_templates_adapt = find_folders(start_path, 'templates_adapthist')
    if masks:
        folders_mask = find_folders(start_path, 'On5')
    
    n_roots = len(folders_templates_adapt)
    names = []
    
    for n in range(n_roots):
        
        
        f1, f2 = folders_templates_all[n], folders_templates_adapt[n]            
        p1, p2 = natsorted(glob(f1 + '/*')), natsorted(glob(f2 + '/*'))
        
        if masks:
            f3 = folders_mask[n]
            p3 = natsorted(glob(f3 + '/*'))
            
        _, current_names = names_from_folder(f1 + '/')
        names += current_names
        
        for name in names:
            
            p1_name, p2_name = [p for p in p1 if name in p], [p for p in p2 if name in p]
            
            n_imgs_name = len(p1_name)
            
            if masks:
                p3_name = [p for p in p3 if name in p]
                for p_all, p_adapt, p_seg in zip(p1_name, p2_name, p3_name):
                    df_paths = df_paths.append({'Name': name, 'path_all': p_all, 'path_adapt': p_adapt, 'path_seg': p_seg}, ignore_index=True)
            else:
                for p_all, p_adapt in zip(p1_name, p2_name):
                    df_paths = df_paths.append({'Name': name, 'path_all': p_all, 'path_adapt': p_adapt, 'path_seg': 0}, ignore_index=True)
    return df_paths
    
    
def find_folders(start_path, name_folder = 'name_folder'):
    result = []
    for root, dirs, files in os.walk(start_path):
        if name_folder in dirs:
            result.append(os.path.join(root, name_folder))
    return result
    
    
def get_difference_dfs(df1, df2):
    # Merge with indicator to identify differences
    diff_df = df1.merge(df2, how='outer', indicator=True)

    # Filter rows that are only in df1
    result_df = diff_df[diff_df['_merge'] == 'left_only'].drop(columns=['_merge'])

    # Reset index if needed
    df_diff = result_df.reset_index(drop=True)
    
    return df_diff
