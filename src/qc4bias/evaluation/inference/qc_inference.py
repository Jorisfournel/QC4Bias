import os
import pandas as pd
import cv2
from natsort import natsorted
from glob import glob
import numpy as np
             
from qc4bias.evaluation.generator.generator import create_x_qc, one_hot#, resize_volume
from qc4bias.evaluation.models.qc_resnet import get_QC_resnet #TODO verifier poids au bon endroit
from qc4bias.evaluation.models.qc_unet_uk import get_QC_unet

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

def ControlQuality(df_experiment, path_folder_results, suffix_save, model_qc, MC=True, ratio=0, sharpen=True, drop_image = False):

   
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

        paths_adapt = natsorted(glob(os.path.join(root_gt, 'images_ada', '*')))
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
                img_ada = cv2.imread(path_adapt,-1)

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
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': dsc_2D[2], 'MVSF Cav+': mvsf_2D[2]},ignore_index=True)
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