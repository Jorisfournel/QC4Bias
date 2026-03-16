import os
import pandas as pd
import cv2
from natsort import natsorted
from glob import glob
import numpy as np
from skimage import filters
from scipy.ndimage import median_filter, grey_closing
from tqdm import tqdm

from qc4bias.evaluation.generator.generator import create_x_qc, one_hot#, resize_volume
from qc4bias.evaluation.models.qc_resnet import get_QC_resnet #TODO verifier poids au bon endroit
from qc4bias.evaluation.models.qc_unet_uk import get_QC_unet

try:
    from qc4bias.synth_gmm import SynthGMMAugment
except ImportError:
    SynthGMMAugment = None

#TODO: fonction qui prend une liste de noms de modèles en entrée, fait l'inférence, sauvegarde chaque sortie particulière
# ainsi que la moyenne des deux. Puis se sert du contrôle retenu pour effectuer les sauvegardes. 

def AddSlicePosition(metrics, column = 'names'):
    
    metrics['ID_Slice'] = metrics[column].apply(lambda el: int(el.split('_')[-1].split('.')[0]))

    # Fonction pour attribuer les catégories (1-9)
    def assign_category(row):
    
        total_slices = row['Number_Slices']
        
        current_index = row['ID_Slice']  # Index de la coupe actuelle (1-indexé)
        
        # Calculer la catégorie en fonction de la position relative
        return int(((current_index - 1) / (total_slices - 1)) * 8) + 1

    # Appliquer la fonction à chaque ligne pour ajouter une colonne 'Category'
    metrics['Slice_Position'] = metrics.apply(assign_category, axis=1)
    
    return metrics


def PerformQC(list_model_names, df_experiment, experiment_folder, sharpen=False):
    
    dfs_3D, dfs_2D = {}, {}
    
    for model_name in list_model_names:
    
        if model_name == 'MC_noLW':
            model_qc = get_QC_unet(weights_path='Evaluation/Weights/model_dc_2DUnet_One_UK_DA_noweighting.h5')
            MC = True
            rot = False
        
        if model_name == 'MC_B60':
            model_qc = get_QC_unet(weights_path='Evaluation/Weights/model_dc_2DUnet_One_UK_DA_noweighting_B60.h5')
            MC = True
            rot = False
        
        if model_name == 'MC_noMM':
            model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_noMM.h5')
            MC = True
            rot = False
        
        if model_name == 'MC_noIM':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_noIm.hdf5')
            model_qc = get_QC_unet(weights_path='Evaluation/Weights/model_dc_2D_Unet_One_UK_DA_noIm.hdf5')
            #model_qc = get_QC_unet( k=45, weights_path='Evaluation/Weights/model_dc_2D_UO_ultbal_noIm.h5')
            MC = True
            rot = False
            drop_image = True
        else:
            drop_image = False

        if model_name == 'MC_noIM_ultbal':
            #model_qc = get_QC_unet(k=45, weights_path='../UK_QC/poids/model_dc_2D_UO_ultbal_noIm.hdf5')
            model_qc = get_QC_unet(k=45, weights_path='../UK_QC/poids/model_dc_2D_UO_ultbal_noIm.hdf5')
            MC = True
            rot = False
            drop_image = True
    
        
        if model_name == 'MC_3Do_ultbal':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            model_qc = get_QC_unet(k=45, weights_path='../UK_QC/poids/model_dc_2D_UO_ultbal_3Do.hdf5')
            MC = True
            rot = False

        if model_name == 'MC_2Do_ultbal_ACDC':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            model_qc = get_QC_unet(k=45, weights_path='../UK_QC/poids/model_dc_2D_UO_ultbal_2Do_noACDC.h5')
            MC = True
            rot = False
            drop_image = False

        if model_name == 'MC_2Do_ultbal_MM':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            model_qc = get_QC_unet(k=45, weights_path='../UK_QC/poids/model_dc_2D_UO_ultbal_2Do_new.h5')
            MC = True
            rot = False
            drop_image = True

        if model_name == 'MC_1Do_ultbal':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            model_qc = get_QC_unet(k=45, weights_path='/home/jorfo/Documents/Codage/Jupyter_Clean/QC4Bias/Evaluation_3/Weights/model_dc_2D_UO_ultbal_1Do.hdf5')
            MC = True
            rot = False
            drop_image = True

        if model_name == 'MC_balnoMM':
            #model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_balnoMM.h5')
            model_qc = get_QC_unet(weights_path='../UK_QC/poids/model_dc_2D_Unet_One_UK_DA_noMM.hdf5')
            MC = True
            rot = False

        if model_name == 'Tra':
            model_qc = get_QC_resnet()
            MC = False
            rot = False
            
        print("Drop image?", drop_image)
        qc_2D, qc_3D = ControlQuality(df_experiment, experiment_folder, "1Do_IM", model_qc, MC=MC, sharpen=sharpen, drop_image = drop_image)  
        dfs_3D[model_name] = qc_3D
        dfs_2D[model_name] = qc_2D
        
    
    if len(list_model_names) == 2:

        qc_2D = CombineTwoQCDicts(dfs_2D, list_model_names, '2D', mvsf=True)
        qc_3D = CombineTwoQCDicts(dfs_3D, list_model_names, '3D', mvsf=True)
        
        #TODO: Temporaire
        #qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
        #qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.87 else el)
        
        qc_3D.to_csv(os.path.join(experiment_folder, 'Quality/QC_3D_Mix.csv'))
        qc_2D.to_csv(os.path.join(experiment_folder, 'Quality/QC_2D_Mix.csv'))
    
    return qc_2D, qc_3D

def CombineTwoQCDicts(qc_dict, list_model_names, level, mvsf=True):
    
    df_final= []
    
    qc_v1, qc_v2 = qc_dict[list_model_names[0]], qc_dict[list_model_names[1]]
    
    if level == '2D':
        qc_v1, qc_v2 = qc_v1.sort_values('Path'), qc_v2.sort_values('Path')
    else:
        qc_v1, qc_v2 = qc_v1.sort_values('Patient_Name'), qc_v2.sort_values('Patient_Name')
        
    qc_v1['DSC Myo'] = qc_v2['DSC Myo'].values
    qc_v1['MVSF Myo'] = qc_v2['MVSF Myo'].values
        
    qc_v1['DSC Cav+'] = qc_v2['DSC Cav+'].values
    qc_v1['MVSF Cav+'] = qc_v2['MVSF Cav+'].values
     
    return qc_v1

def _load_3ch(path: str) -> np.ndarray:
    """
    Charge depuis le nouveau format (image_path, pred_path).
    Retourne : img (H,W) float32 [0,1]
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    return img


def ControlQuality(df_experiment, path_folder_results, suffix_save, model_qc, MC=True, ratio=0, sharpen=True, drop_image = False, img_3ch=False):

   
    df_3DDSC = pd.DataFrame(columns=['Patient_Name', 'DSC Myo','MVSF Myo', 'DSC Tra', 'MVSF Tra', 'DSC Cav','MVSF Cav','DSC MP', 'MVSF MP','DSC Cav+', 'MVSF Cav+'])
    df_2DDSC = pd.DataFrame(columns=['Patient_Name', 'Path', 'DSC Myo','MVSF Myo', 'DSC Tra', 'MVSF Tra', 'DSC Cav','MVSF Cav','DSC MP', 'MVSF MP','DSC Cav+', 'MVSF Cav+'])

    
    folder_save = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions = os.path.join(path_folder_results, 'Predictions_DB_DC')
    
    # Idée générale: on prédit et calcule le QC pour chaque image 2D et chaque patient 3D, sauvant au passage les masques
    # Puis on passe à la sauvegarde dans le dossier Train_NoGT:
    #
    df_experiment = df_experiment.reset_index()
    
    for n, row in df_experiment.iterrows():

        name = row['Patient_Name']
        root_gt = row['Path_Patient_DS']

        prediction_patient_folder = os.path.join(path_folder_predictions, row['DS_Origin'], name)

        if not os.path.exists(prediction_patient_folder):
            continue

        if not img_3ch:
            paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_ada', '*')))
        else:
            paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_3ch', '*')))

        paths_preds = natsorted(glob(os.path.join(prediction_patient_folder, 'segmentations', '*')))
           
        middle_slice = len(paths_preds) // 2
        y = cv2.imread(paths_preds[middle_slice - 1], 0)

        current_ratio = np.array([y>0]).sum() / 128 / 128
        
        if current_ratio < 0.08 and current_ratio > 0.025:
           
            final_ratio = 0.11
            zoom_factor = np.sqrt(final_ratio/current_ratio)
            print(name, zoom_factor)

        else:
            zoom_factor = 0

        zoom_factor = 0

        if n % 40 == 0:
           print("Patients déjà traités: ", n, " Patient actuel: ", name)
        
        #    if n % 1000 == 0:
            
        #     df_2DDSC = pd.merge(df_experiment, df_2DDSC, on='Patient_Name')
        #     df_3DDSC = pd.merge(df_experiment, df_3DDSC, on='Patient_Name')

        #     df_3DDSC.to_csv(os.path.join(folder_save, 'QC_3D_' + suffix_save + '.csv'))
        #     df_2DDSC.to_csv(os.path.join(folder_save, 'QC_2D_' + suffix_save + '.csv'))
           
        XuY = 0
        X = 0
        Y = 0
        
        for path_adapt, path_pred in zip(paths_adapt, paths_preds):
            
            path_id = path_adapt.split('/')[-1]
            
            if drop_image:
                
                img_ada = np.zeros((128,128))
            else:
                if not img_3ch:
                   img_ada = cv2.imread(path_adapt,-1)
                else:
                   img_ada = _load_3ch(path_adapt)

            res = cv2.imread(path_pred, 0)
            
            if MC:
                res[res > 1] = 2
              
            #TODO: ajouter prédiction avec rotations et renversements (pas compliqué et véritable potentiel) 
            if zoom_factor > 0:

                res = clipped_zoom(res, zoom_factor, order=0)

                img_ada = clipped_zoom(img_ada, zoom_factor, order=1, sharpen=sharpen)

                if res.shape[0] != 128:

                    res = cv2.resize(res, (128, 128), interpolation=cv2.INTER_NEAREST)

                    img_ada = cv2.resize(img_ada, (128, 128), interpolation=cv2.INTER_LINEAR)
                
            
            if MC:
               n_classes = 3
            else:
               n_classes = 5
                         
            input_dc = create_x_qc(img_ada, res, n_classes)
            
            
            if MC:
                qc_output = model_qc.predict(input_dc, verbose=0)[0][0][0]
            else:
                qc_output = model_qc.predict(input_dc, verbose=0)[0]
                
            dsc_2D, mvsf_2D = qc_output[:n_classes], qc_output[n_classes:]
            
            mvsf_2D = ((mvsf_2D * 2) - 1)*2
            
            if MC:
                df_2DDSC = df_2DDSC._append({'Patient_Name':name, 'Path': path_id,'DSC Myo':dsc_2D[1],'MVSF Myo':mvsf_2D[1], 
                                        'DSC Tra': None,  'MVSF Tra': None, 'DSC Cav': None, 'MVSF Cav': None,
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': dsc_2D[2], 'MVSF Cav+': mvsf_2D[2]}, ignore_index=True)
            else:
                df_2DDSC = df_2DDSC._append({'Patient_Name':name, 'Path': path_id,'DSC Myo':dsc_2D[1],'MVSF Myo':mvsf_2D[1], 
                                        'DSC Tra': dsc_2D[2], 'MVSF Tra': mvsf_2D[2], 'DSC Cav': dsc_2D[3], 'MVSF Cav': mvsf_2D[3],
                                        'DSC MP':dsc_2D[4], 'MVSF MP': mvsf_2D[4], 'DSC Cav+': None,
                                       'MVSF Cav+': None},ignore_index=True)                          
            
            x = input_dc[0][:,:,1:].sum(axis=1).sum(axis=0)
            y = x * ((2 - mvsf_2D) / (2 + mvsf_2D))
            X += x
            Y += y
            XuY += dsc_2D * (x + y)


        DSC_3D = XuY / (X + Y)
        MVSF_3D = 2*(X-Y) / (X+Y)
        
        if MC:
           df_3DDSC = df_3DDSC._append({'Patient_Name':name,'DSC Myo':DSC_3D[1],'MVSF Myo':MVSF_3D[1], 
                                        'DSC Tra': None,  'MVSF Tra': None, 'DSC Cav': None, 'MVSF Cav': None,
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': DSC_3D[2], 'MVSF Cav+': MVSF_3D[2]},ignore_index=True)
        else:
           df_3DDSC = df_3DDSC._append({'Patient_Name':name,'DSC Myo':DSC_3D[1],'MVSF Myo':MVSF_3D[1], 
                                        'DSC Tra': DSC_3D[2], 'MVSF Tra': MVSF_3D[2], 'DSC Cav': DSC_3D[3], 'MVSF Cav': MVSF_3D[3],
                                        'DSC MP':DSC_3D[4], 'MVSF MP': MVSF_3D[4], 'DSC Cav+': None,
                                       'MVSF Cav+': None},ignore_index=True)       
           
    #return df_3DDSC, df_2DDSC

    df_2DDSC = pd.merge(df_experiment, df_2DDSC, on='Patient_Name')
    df_3DDSC = pd.merge(df_experiment, df_3DDSC, on='Patient_Name')

    df_3DDSC.to_csv(os.path.join(folder_save, 'QC_3D_' + suffix_save + '.csv'))
    df_2DDSC.to_csv(os.path.join(folder_save, 'QC_2D_' + suffix_save + '.csv'))
    
    print("Quality Control of no_GT: Done")
   
    return df_2DDSC, df_3DDSC
   
def ControlQuality3D(df_experiment, path_folder_results, suffix_save, model_qc, MC=True, ratio=0, lat_flip=False, hor_flip=False, rot=False):

   
    df_3DDSC = pd.DataFrame(columns=['Patient_Name', 'DSC Myo','MVSF Myo', 'DSC Tra', 'MVSF Tra', 'DSC Cav','MVSF Cav','DSC MP', 'MVSF MP','DSC Cav+', 'MVSF Cav+'])
    
    folder_save = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions = os.path.join(path_folder_results, 'Predictions_DB_DC')
    
    # Idée générale: on prédit et calcule le QC pour chaque image 2D et chaque patient 3D, sauvant au passage les masques
    # Puis on passe à la sauvegarde dans le dossier Train_NoGT:
    
    
    for n, row in df_experiment.iterrows():
        
        name = row['Patient_Name']
        root_gt = row['Path_Patient_DS']
        prediction_patient_folder = os.path.join(path_folder_predictions, row['DS_Origin'], name)
        paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_ada', '*')))
        paths_preds = natsorted(glob(os.path.join(prediction_patient_folder, 'segmentations', '*')))

        im = [cv2.imread(mri,-1) for mri in paths_adapt]
        pred = [one_hot(cv2.imread(pred,0)).reshape(128,128,5) for pred in paths_preds]
        
        im = [create_x(i,p, n_classes) for (i,p) in zip(im, pred)]
        im = np.array(im)
            
        input_dc = resize_volume(im)#zoom(im, (1/factor, 1,1,1))
        input_dc = new_array.reshape(1,128,128,8,6)
        
        qc_output = model_qc.predict(input_dc, verbose=0)[0][0][0]
        
        DSC_3D = qc_output[:n_classes]
        
        df_3DDSC = df_3DDSC._append({'Patient_Name':name,'DSC Myo':DSC_3D[1],'MVSF Myo':None, 
                                        'DSC Tra': None,  'MVSF Tra': None, 'DSC Cav': None, 'MVSF Cav': None,
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': DSC_3D[2], 'MVSF Cav+': None},ignore_index=True)
       

    df_3DDSC = pd.merge(df_experiment, df_3DDSC, on='Patient_Name')

    df_3DDSC.to_csv(os.path.join(folder_save, 'QC_direct3D_' + suffix_save + '.csv'))
    
    
    print("Quality Control of no_GT: Done")
   
    return df_3DDSC
   

from scipy.ndimage import zoom

def clipped_zoom(img, zoom_factor, sharpen=False, **kwargs):

    h, w = img.shape[:2]

    # For multichannel images we don't want to apply the zoom factor to the RGB
    # dimension, so instead we create a tuple of zoom factors, one per array
    # dimension, with 1's for any trailing dimensions after the width and height.
    zoom_tuple = (zoom_factor,) * 2 + (1,) * (img.ndim - 2)

    # Zooming out
    if zoom_factor < 1:

        # Bounding box of the zoomed-out image within the output array
        zh = int(np.round(h * zoom_factor))
        zw = int(np.round(w * zoom_factor))
        top = (h - zh) // 2
        left = (w - zw) // 2

        # Zero-padding
        out = np.zeros_like(img)
        out[top:top+zh, left:left+zw] = zoom(img, zoom_tuple, **kwargs)

    # Zooming in
    elif zoom_factor > 1:
            zh = max(1, int(np.floor(h / zoom_factor)))
            zw = max(1, int(np.floor(w / zoom_factor)))
            top = max(0, (h - zh) // 2)
            left = max(0, (w - zw) // 2)
            cropped = img[top:top+zh, left:left+zw]
            out = zoom(cropped, zoom_tuple, **kwargs)
            trim_top = max(0, (out.shape[0] - h) // 2)
            trim_left = max(0, (out.shape[1] - w) // 2)
            out = out[trim_top:trim_top+h, trim_left:trim_left+w]
    else:
            out = img

    if sharpen:

        kernel = np.array([[0, -1,  0],
                   [-1,  5, -1],
                   [0, -1,  0]])
        out = cv2.filter2D(src=out, ddepth=-1, kernel=kernel)
    return out

DENOISE_SIGMA = 3
CLOSING_RADIUS = 2
MEDIAN_SIZE    = 1

def _otsu_mask(img_gray: np.ndarray, n_regions: int) -> np.ndarray:
    """
    Débruite (σ=DENOISE_SIGMA), seuille par quantiles, grey_closing + médian.
    Retourne labels 1-indexés (1..n_classes).
    """
    g      = filters.gaussian(img_gray, sigma=DENOISE_SIGMA)
    percs  = np.linspace(0, 100, n_regions + 1)[1:-1]
    thr    = np.percentile(g, percs)
    labels = np.digitize(g, thr)
    labels = grey_closing(labels, size=2 * CLOSING_RADIUS + 1)
    labels = median_filter(labels, size=MEDIAN_SIZE) + 1
    return labels.astype(np.uint8)


# def _otsu_mask(img_gray: np.ndarray, n_regions: int = 8) -> np.ndarray:
#     """
#     Masque multi-niveaux par seuillage quantile sur une image [0, 1].
#     Retourne un masque uint8 (H, W) avec des labels 0..n_regions.
#     Utilisé comme substitut sans GT pour SynthGMMAugment à l'inférence.
#     """
    
#     DENOISE_SIGMA = 3
#     CLOSING_RADIUS = 2
#     MEDIAN_SIZE    = 1
#     img_u8 = (img_gray * 255).clip(0, 255).astype(np.uint8)
#     thresholds = np.percentile(img_u8, np.linspace(0, 100, n_regions + 1)[1:-1])
#     return np.digitize(img_u8, thresholds.astype(np.uint8)).astype(np.uint8)


def _tta_augmentations(input_2d: np.ndarray) -> list:
    """
    Génère augmentations TTA : flips H/V, rotations, crops.
    Retourne liste de (augmented_input, aug_type) pour suivi.

    Args:
        input_2d: (128, 128, C) - slice unique

    Returns:
        List[(np.ndarray, str)] - chaque ndarray est (128, 128, C)
    """
    augmentations = [("original", input_2d)]

    # Flips
    augmentations.append(("flip_h", np.fliplr(input_2d)))
    augmentations.append(("flip_v", np.flipud(input_2d)))

    # Rotations (90, 180, 270)
    for k in [1, 2, 3]:
        augmentations.append((f"rot_{k*90}", np.rot90(input_2d, k)))

    # Crops: avant (haut) et arrière (bas), 10% réduction puis resize back to 128x128
    crop_size = int(128 * 0.9)
    pad_size = (128 - crop_size) // 2

    # Crop haut
    cropped_top = input_2d[pad_size:pad_size+crop_size, :, :]
    cropped_top_resized = np.stack([
        cv2.resize(cropped_top[:, :, c], (128, 128), interpolation=cv2.INTER_LINEAR)
        for c in range(input_2d.shape[2])
    ], axis=2)
    augmentations.append(("crop_top", cropped_top_resized))

    # Crop bas
    cropped_bottom = input_2d[128-pad_size-crop_size:128-pad_size, :, :]
    cropped_bottom_resized = np.stack([
        cv2.resize(cropped_bottom[:, :, c], (128, 128), interpolation=cv2.INTER_LINEAR)
        for c in range(input_2d.shape[2])
    ], axis=2)
    augmentations.append(("crop_bottom", cropped_bottom_resized))

    return augmentations


def _reverse_tta_transform(pred: np.ndarray, aug_type: str, n_classes: int) -> np.ndarray:
    """
    Inverse les transformations TTA pour ramener la prédiction à l'espace original.

    Args:
        pred: (n_classes,) - prédiction augmentée
        aug_type: type d'augmentation appliquée
        n_classes: nombre de classes

    Returns:
        (n_classes,) - prédiction inversée (pas de changement pour DSC/MVSF scalaires)
    """
    # Pour les métriques scalaires (DSC, MVSF), pas d'inversion nécessaire
    # Car elles ne dépendent pas de la géométrie spatiale
    return pred


def ControlQualityv2(df_experiment, path_folder_results, suffix_save, model_qc,
                     MC=True, sharpen=True, drop_image=False, img_3ch=False,
                     batch_size=64, use_otsu_gmm=False, n_gmm_regions=8,
                     synth_gmm_cfg: dict | None = None, ratio=0, use_tta=False,
                     tta_config: dict | None = None):
    """
    Version batched de ControlQuality avec TTA optionnel.

    Différences vs ControlQuality :
      - Passe 1 : collecte tous les inputs (images + masques) sans appeler le réseau
      - Prédiction unique en batch sur l'ensemble des slices
      - Passe 2 : reconstruction des scores 2D/3D depuis le batch de sorties
      - Remplacement de _append() par accumulation en liste → DataFrame en fin de boucle

    Args:
      use_tta (bool): Activer Test-Time Augmentation (flips, rotations, crops)
      tta_config (dict): Configuration TTA (réservé pour futures options)

    TTA applique :
      - Original + flips (H/V)
      - Rotations (90°, 180°, 270°)
      - Crops (10% réduction haut/bas)
      Moyenne des prédictions sur tous les variants.
    """
    n_classes = 3 if MC else 5

    df_experiment = df_experiment.reset_index(drop=True)
    folder_save              = os.path.join(path_folder_results, 'Quality')
    path_folder_predictions  = os.path.join(path_folder_results, 'Predictions_DB_DC')

    # ── Instanciation SynthGMM (optionnel) ───────────────────────────────────
    if use_otsu_gmm:
        if SynthGMMAugment is None:
            raise ImportError("qc4bias.synth_gmm introuvable — impossible d'utiliser use_otsu_gmm=True")
        cfg = synth_gmm_cfg or {}
        _gmm = SynthGMMAugment(
            mu_range    = cfg.get('mu_range',    (0.0, 1.0)),
            sigma_range = cfg.get('sigma_range', (0.0, 35.0 / 255.0)),
            apply_bias  = cfg.get('apply_bias',  False),
        )
    else:
        _gmm = None

    # ── Passe 1 : collecter inputs + métadonnées ─────────────────────────────
    all_inputs = []   # chaque élément : (128, 128, n_classes+1)
    all_x      = []   # poids 3D par slice : (n_classes,)
    slice_meta = []   # [{'Patient_Name': ..., 'Path': ...}, ...]

    # Bornes dans all_inputs pour chaque patient valide
    patient_spans = []  # [{'row': ..., 'start': int, 'end': int}, ...]

    for _, row in df_experiment.iterrows():
        name     = row['Patient_Name']
        root_gt  = row['Path_Patient_DS']
        pred_dir = os.path.join(path_folder_predictions, row['DS_Origin'], name)

        if not os.path.exists(pred_dir):
            continue

        paths_adapt = natsorted(glob(os.path.join(
            root_gt, 'images_3ch' if img_3ch else 'images_ada', '*')))
        paths_preds = natsorted(glob(os.path.join(pred_dir, 'segmentations', '*')))

        start = len(all_inputs)

        # ── Zoom par patient (ratio > 0 uniquement) ───────────────────────
        if ratio > 0 and paths_preds:
            middle_slice = len(paths_preds) // 2
            y_mid = cv2.imread(paths_preds[middle_slice - 1], 0)
            current_ratio = (y_mid > 0).sum() / 128 / 128
            if 0.025 < current_ratio < 0.08:
                zoom_factor = float(np.sqrt(ratio / current_ratio))
            else:
                zoom_factor = 0
        else:
            zoom_factor = 0

        for path_adapt, path_pred in zip(paths_adapt, paths_preds):
            path_id = os.path.basename(path_adapt)

            if use_otsu_gmm and img_3ch:
                img_gray = _load_3ch(path_adapt)           # [0, 1]
                otsu_mask = _otsu_mask(img_gray, n_gmm_regions)
                img_ada = _gmm(otsu_mask).astype(np.float32) * 65535  # SynthGMM → [0,1] → scale
            elif img_3ch:
                img_ada = _load_3ch(path_adapt) * 65535
            else:
                img_ada = cv2.imread(path_adapt, -1)
            if drop_image:
                img_ada = np.zeros((128, 128), dtype=np.float32)
                
            res = cv2.imread(path_pred, 0)
            if MC:
                res[res > 1] = 2

            if zoom_factor > 0:
                img_ada = clipped_zoom(img_ada, zoom_factor, order=1, sharpen=sharpen)
                res     = clipped_zoom(res,     zoom_factor, order=0)
                if img_ada.shape[0] != 128:
                    img_ada = cv2.resize(img_ada, (128, 128), interpolation=cv2.INTER_LINEAR)
                    res     = cv2.resize(res,     (128, 128), interpolation=cv2.INTER_NEAREST)

            inp = create_x_qc(img_ada, res, n_classes)   # (1, 128, 128, n_classes+1)
            x   = inp[0, :, :, 1:].sum(axis=0).sum(axis=0)  # (n_classes,)

            all_inputs.append(inp[0])
            all_x.append(x)
            slice_meta.append({'Patient_Name': name, 'Path': path_id})

        end = len(all_inputs)
        if end > start:
            patient_spans.append({'row': row, 'start': start, 'end': end})

    if not all_inputs:
        return pd.DataFrame(), pd.DataFrame()

    # ── Prédiction en batch (avec TTA optionnel) ──────────────────────────────
    X_all = np.stack(all_inputs, axis=0)   # (N, 128, 128, n_classes+1)
    x_all = np.stack(all_x,     axis=0)   # (N, n_classes)

    if use_tta:
        # TTA : batcher PLUSIEURS slices avec leurs augmentations
        print(f"Test-Time Augmentation activé — {len(X_all)} slices × 8 augmentations")
        dsc_all_tta = []
        mvsf_all_tta = []

        # Grouper les slices par batch TTA (ex: 10 slices → 80 augmentations/prédiction)
        tta_slice_batch = 10  # slices par batch TTA

        for batch_start in tqdm(range(0, len(X_all), tta_slice_batch), desc="TTA Inference"):
            batch_end = min(batch_start + tta_slice_batch, len(X_all))

            # Accumuler toutes les augmentations de ce batch
            all_aug_inputs = []   # liste des inputs augmentés
            aug_metadata = []     # [(slice_idx, aug_type), ...]

            for i in range(batch_start, batch_end):
                augs = _tta_augmentations(X_all[i])
                for aug_type, aug_input in augs:
                    all_aug_inputs.append(aug_input)
                    aug_metadata.append((i - batch_start, aug_type))

            # Prédire TOUTES les augmentations en un seul batch
            aug_batch_large = np.stack(all_aug_inputs, axis=0)
            raw_batch_large = model_qc.predict(aug_batch_large, batch_size=batch_size, verbose=0)

            # Normaliser
            if raw_batch_large.ndim == 4:
                raw_batch_large = raw_batch_large[:, 0, 0, :]
            elif raw_batch_large.ndim != 2:
                raw_batch_large = raw_batch_large.reshape(raw_batch_large.shape[0], -1)

            # Traiter par slice : moyenner les 8 augmentations
            for local_i in range(batch_end - batch_start):
                raw_preds = []
                # Extraire les 8 prédictions de cette slice
                for j, (meta_i, aug_type) in enumerate(aug_metadata):
                    if meta_i == local_i:
                        raw_pred = raw_batch_large[j]
                        raw_pred = _reverse_tta_transform(raw_pred, aug_type, n_classes)
                        raw_preds.append(raw_pred)

                # Moyenner sur les 8 augmentations
                raw_mean = np.mean(raw_preds, axis=0)
                dsc_all_tta.append(raw_mean[:n_classes])
                mvsf_all_tta.append(raw_mean[n_classes:])

        dsc_all = np.stack(dsc_all_tta, axis=0)              # (N, n_classes)
        mvsf_all = np.stack(mvsf_all_tta, axis=0)            # (N, n_classes)
        mvsf_all = ((mvsf_all * 2) - 1) * 2
        print(f"TTA complété")

    else:
        raw = model_qc.predict(X_all, batch_size=batch_size, verbose=1)
        # Normaliser la sortie : (N, 1, 1, 2*n_classes) → (N, 2*n_classes)
        if raw.ndim == 4:
            raw = raw[:, 0, 0, :]
        elif raw.ndim == 2:
            pass  # resnet : déjà (N, 2*n_classes)

        dsc_all  = raw[:, :n_classes]                    # (N, n_classes)
        mvsf_all = ((raw[:, n_classes:] * 2) - 1) * 2   # (N, n_classes)

    # ── Passe 2 : reconstruction 2D et 3D ────────────────────────────────────
    rows_2D, rows_3D = [], []

    for ps in patient_spans:
        row  = ps['row']
        name = row['Patient_Name']
        s, e = ps['start'], ps['end']

        dsc_pat  = dsc_all[s:e]    # (n_slices, n_classes)
        mvsf_pat = mvsf_all[s:e]
        x_pat    = x_all[s:e]

        # ── Scores 2D ────────────────────────────────────────────────────────
        for i in range(e - s):
            d, m   = dsc_pat[i], mvsf_pat[i]
            path_id = slice_meta[s + i]['Path']
            if MC:
                rows_2D.append({
                    'Patient_Name': name, 'Path': path_id,
                    'DSC Myo': d[1], 'MVSF Myo': m[1],
                    'DSC Tra': None,  'MVSF Tra': None,
                    'DSC Cav': None,  'MVSF Cav': None,
                    'DSC MP':  None,  'MVSF MP':  None,
                    'DSC Cav+': d[2], 'MVSF Cav+': m[2],
                })
            else:
                rows_2D.append({
                    'Patient_Name': name, 'Path': path_id,
                    'DSC Myo': d[1], 'MVSF Myo': m[1],
                    'DSC Tra': d[2], 'MVSF Tra': m[2],
                    'DSC Cav': d[3], 'MVSF Cav': m[3],
                    'DSC MP':  d[4], 'MVSF MP':  m[4],
                    'DSC Cav+': None, 'MVSF Cav+': None,
                })

        # ── Score 3D : agrégation pondérée par volume ─────────────────────────
        y_pat   = x_pat * ((2 - mvsf_pat) / (2 + mvsf_pat))
        X_sum   = x_pat.sum(axis=0)
        Y_sum   = y_pat.sum(axis=0)
        XuY_sum = (dsc_pat * (x_pat + y_pat)).sum(axis=0)

        DSC_3D  = XuY_sum / (X_sum + Y_sum)
        MVSF_3D = 2 * (X_sum - Y_sum) / (X_sum + Y_sum)

        if MC:
            rows_3D.append({
                'Patient_Name': name,
                'DSC Myo': DSC_3D[1], 'MVSF Myo': MVSF_3D[1],
                'DSC Tra': None,       'MVSF Tra': None,
                'DSC Cav': None,       'MVSF Cav': None,
                'DSC MP':  None,       'MVSF MP':  None,
                'DSC Cav+': DSC_3D[2], 'MVSF Cav+': MVSF_3D[2],
            })
        else:
            rows_3D.append({
                'Patient_Name': name,
                'DSC Myo': DSC_3D[1], 'MVSF Myo': MVSF_3D[1],
                'DSC Tra': DSC_3D[2], 'MVSF Tra': MVSF_3D[2],
                'DSC Cav': DSC_3D[3], 'MVSF Cav': MVSF_3D[3],
                'DSC MP':  DSC_3D[4], 'MVSF MP':  MVSF_3D[4],
                'DSC Cav+': None,     'MVSF Cav+': None,
            })

    df_2DDSC = pd.merge(df_experiment, pd.DataFrame(rows_2D), on='Patient_Name')
    df_3DDSC = pd.merge(df_experiment, pd.DataFrame(rows_3D), on='Patient_Name')

    os.makedirs(folder_save, exist_ok=True)
    df_3DDSC.to_csv(os.path.join(folder_save, 'QC_3D_' + suffix_save + '.csv'))
    df_2DDSC.to_csv(os.path.join(folder_save, 'QC_2D_' + suffix_save + '.csv'))

    print("Quality Control done (batched inference)")
    return df_2DDSC, df_3DDSC