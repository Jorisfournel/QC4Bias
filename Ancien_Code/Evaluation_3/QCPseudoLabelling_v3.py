import os

import pandas as pd
import cv2
import pickle
import matplotlib.pyplot as plt
import shutil
             
from Preprocessing.CreateDSFinalAPHM import PathsFromDatasetBasis
from Preprocessing.utils_metrics import *
from Preprocessing.Generator import create_x_qc
from Testing.ScoringSegModel import load_preds_dict

from Models.QC_2D_Res_One import get_QC_resnet #TODO verifier poids au bon endroit
from Models.QC_2D_Unet_One_UK import get_QC_unet

#TODO: fonction qui prend une liste de noms de modèles en entrée, fait l'inférence, sauvegarde chaque sortie particulière
# ainsi que la moyenne des deux. Puis se sert du contrôle retenu pour effectuer les sauvegardes. 


    
def GeneratePseudoWithQC(list_model_names, criteria, root_df_final, experiment_folder, n_max_filtering=0, level_filtering='2D'):
    
    dfs_3D, dfs_2D = {}, {}
    
    for model_name in list_model_names:
    
        
        if model_name == 'MC_noLW':
            model_qc = get_QC_unet(weights_path='Weights/model_dc_2DUnet_One_UK_DA_noweighting.h5')
            MC = True
            rot = False
        
        if model_name == 'MC':
            model_qc = get_QC_unet()
            MC = True
            rot = False
            
        if model_name == 'Tra':
            model_qc = get_QC_resnet()
            MC = False
            rot = False
            
        preds_all, qc_2D, qc_3D = ControlQuality(root_df_final, experiment_folder, model_name, model_qc, MC=MC, ratio=0, lat_flip=False, hor_flip=False, rot=rot)  
        dfs_3D[model_name] = qc_3D
        dfs_2D[model_name] = qc_2D
       
    
    if len(list_model_names) == 2:
        qc_2D = CombineTwoQCDicts(dfs_2D, list_model_names, '2D', mvsf=True)
        qc_3D = CombineTwoQCDicts(dfs_3D, list_model_names, '3D', mvsf=True)
        
        #TODO: Temporaire
        #qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
        #qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.87 else el)
        
        qc_3D.to_csv(os.path.join(experiment_folder, 'QC_3D_Mix.csv'))
        qc_2D.to_csv(os.path.join(experiment_folder, 'QC_2D_Mix.csv'))
    
    
    qc_2D_criteria, qc_3D_criteria = ApplyCriteriaOnQCOutput(criteria, qc_2D, qc_3D)
     
     # Load currently existing pseudo-annotations

    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    df_paths_nogt_with_pseudo = PathsFromDatasetBasis(root_train_nogt, True)
    exclude_pseudo = list(df_paths_nogt_with_pseudo['path_seg']) # Plutôt name vu que la sauvegarde est par patient désormais
    exclude_pseudo = [path.split('/')[-1] for path in exclude_pseudo]
     
     # Exclude them from further analysis
    qc_2D_criteria = qc_2D_criteria[~qc_2D_criteria.Path.isin(exclude_pseudo)]
     
    qc_2D_criteria, qc_3D_criteria = IntersectQCLevels(qc_2D_criteria, qc_3D_criteria, cut_level='2D')
     
     # Eventually restrict the maximum number of pseudo-annotation at this step       
    if n_max_filtering > 0:
     
        if level_filtering == '2D':
            if len(qc_2D_criteria) > n_max_filtering:
               qc_2D_criteria, qc_3D_criteria = DynamicQCFiltering(qc_2D_criteria, qc_3D_criteria, level=level_filtering, n_max=n_max_filtering)

        if level_filtering == '3D':
            if len(qc_3D_criteria) > n_max_filtering:
               qc_2D_criteria, qc_3D_criteria = DynamicQCFiltering(qc_2D_criteria, qc_3D_criteria, level=level_filtering, n_max=n_max_filtering)
     
     # Save the filtered pseudo-annotations
    n_saved_images = 0
      
    for n in range(len(qc_2D_criteria)):
        
        name, group, path = qc_2D_criteria.iloc[n][['Name', 'Group', 'Path']]
        
        saving_path = os.path.join(root_df_final, 'Train/No_GT/', group, 'On5', path)
        pred_path = os.path.join(experiment_folder, 'Predictions_NoGT_cv2', path)
        
        res = cv2.imread(pred_path, 0)
        
        somme = np.array([res>0]).sum()
    
        proportion_labelled = somme / 128 / 128 
        
        if proportion_labelled < 0.2:
            shutil.copy(pred_path, saving_path)
        
        n_saved_images += 1
            
        
    print("Total saved 2D pseudo labels: ", n_saved_images)
    
def LoadQCOutput(folder_step, csv_prefix, csv_suffix):
    
    qc_2D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_2D' + csv_suffix + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_3D' + csv_suffix + '.csv'))
    
    return qc_2D, qc_3D
    
def LoadTwoQCOutputs(folder_experiment, approaches_names, csv_prefix, csv_suffix):
    
    qc_2Ds, qc_3Ds = {}, {}
    
    for k, pre in enumerate(csv_prefix):
        
        qc_2D, qc_3D = LoadQCOutput(folder_experiment, csv_prefix[k], csv_suffix[k])
        qc_2Ds[approaches_names[k]] = qc_2D
        qc_3Ds[approaches_names[k]] = qc_3D
    
    return qc_2Ds, qc_3Ds


def CombineTwoQCDicts(qc_dict, list_model_names, level, mvsf=True):
    
    groups_QCv2 = ['HCM', 'Pheno', 'Other']
    
    df_final= []
    
    qc_v1, qc_v2 = qc_dict[list_model_names[0]], qc_dict[list_model_names[1]]
    
    if level == '2D':
        qc_v1, qc_v2 = qc_v1.sort_values('Path'), qc_v2.sort_values('Path')
    else:
        qc_v1, qc_v2 = qc_v1.sort_values('Name'), qc_v2.sort_values('Name')
        
    for group in list(set(qc_v1.Group)):
        
        
            
        v1_group = qc_v1[qc_v1.Group == group]
        v2_group = qc_v2[qc_v2.Group == group]
    
        if True:#group in groups_QCv2:
            v1_group['DSC Myo'] = v2_group['DSC Myo'].values
            v1_group['MVSF Myo'] = v2_group['MVSF Myo'].values
        else:
            v1_group['DSC Myo'] += v2_group['DSC Myo'].values
            v1_group['MVSF Myo'] += v2_group['MVSF Myo'].values
            v1_group['MVSF Myo'] /= 2
            v1_group['DSC Myo'] /= 2
    
        v1_group['DSC Cav+'] = v2_group['DSC Cav+'].values
        v1_group['MVSF Cav+'] = v2_group['MVSF Cav+'].values
    
        df_final.append(v1_group)

    qc_final = pd.concat(df_final)
    
    return qc_final
    
def LoadQCOutput(folder_step, csv_prefix, csv_suffix):
    
    qc_2D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_2D' + csv_suffix + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_3D' + csv_suffix + '.csv'))
    
    return qc_2D, qc_3D
    
def CleanPseudo(root_df_final, group_keep='Healthy'):
   

    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    df_paths_nogt_with_pseudo = PathsFromDatasetBasis(root_train_nogt, True)
    
    
    to_delete = [p for p in df_paths_nogt_with_pseudo['path_seg'] if group_keep not in p]
    for path_pseudo in to_delete: #df_paths_nogt_with_pseudo['path_seg']:
            os.remove(path_pseudo)
            

def IntersectQCLevels(qc_2D, qc_3D, cut_level='3D'):
    
    if cut_level == '3D':
        
        qc_2D = qc_2D[qc_2D['Name'].isin(list(qc_3D.Name))]
        
    else:
        qc_3D = qc_3D[qc_3D['Name'].isin(list(qc_2D.Name))]
        
    return qc_2D, qc_3D

def ApplyCriterion(df, criterion):
    
    conditions = criterion.keys()
    
    for condition in conditions:
                
            direction, value = criterion[condition]
            if direction == "sup":
                df = df[np.abs(df[condition]) > value]
            else:
                df = df[np.abs(df[condition]) < value]
    return df
    

    
def ApplyCriteriaOnQCOutput(criteria, qc_2D, qc_3D):

    df_3D, df_2D = qc_3D.copy(), qc_2D.copy()
    
    if criteria['gap HCM'] > 0:
        df_2D.loc[df_2D.Group.isin(['HCM', 'Pheno', 'Other']), 'DSC Myo'] -= criteria['gap HCM']
        df_3D.loc[df_3D.Group.isin(['HCM', 'Pheno', 'Other']), 'DSC Myo'] -= criteria['gap HCM']

    
    groups = criteria['Groups']
    
    if 'All' in groups:
        pass
    else:
        df_3D, df_2D = df_3D[df_3D.Group.isin(groups)], df_2D[df_2D.Group.isin(groups)]
    
    qc_2D, qc_3D = df_2D.copy(), df_3D.copy()
        
    for level in ['3D_in', '2D_out', '2D_in']:
        
        criterion = criteria[level]
        if len(criterion.keys()) == 0:
            
            continue
            
        if '3D' in level:
            df = df_3D
        
        if level == '2D_in':
            
            df = qc_2D.copy()
            
            if len(criteria['3D_in'].keys()) != 0:
                df = df[~df['Path'].isin(list(df_2D.Path))]
           
        if level == '2D_out':
            df = df_2D
           
        df = ApplyCriterion(df, criterion)
        
        if '3D' in level:
            df_3D = df
            df_2D, df_3D = IntersectQCLevels(df_2D, df_3D, cut_level='3D')
            
        if level == '2D_out':
            df_2D = df
            #df_2D, df_3D = IntersectQCLevels(df_2D, df_3D, cut_level='3D')
            
        if level == '2D_in':
            
            if len(criteria['3D_in'].keys()) != 0:
                df_2D = df_2D.append(df)
            else:
                df_2D = df
        
    return df_2D, df_3D 

def DynamicQCFiltering(qc_2D, qc_3D, level='2D', variable='DSC Myo', n_max=100):
    
    if level == '2D':
        df = qc_2D.copy()
    else:
        df = qc_3D.copy()
    
    threshold = df[variable].min()
    
    while len(df) > n_max:
          threshold += 0.0002
          df = df[df[variable] > threshold]
    print("Final ", variable, "thresholding value: ", threshold)
    
    if level == '2D':
        qc_2D = df
        qc_2D, qc_3D = IntersectQCLevels(qc_2D, qc_3D, cut_level='2D')
        
    else:
        qc_3D = df
        qc_2D, qc_3D = IntersectQCLevels(qc_2D, qc_3D, cut_level='3D')
    
    return qc_2D, qc_3D
    
def SavePseudo(root_df_final, path_folder_results, df_3DDSC, df_2DDSC, include_groups = ['Healthy', 'Other', 'Pheno'],
               n_subjects_max=15, saving_dsc_tresholds_basis={'Myo': 0.88, 'Cav+': 0.92}, only_class='Myo'):



         #   exclude_groups = ['Healthy', 'Other', 'Pheno'], saving_dsc_tresholds_basis={'Myo': 0.88, 'Cav': 0.88}, qc_level_saving='2D', clean_prev_pseudo=False,
         #   save_all_predictions=False, max_to_save=30, min_to_save=10, only_class=False):
    
    # 1. Options principales: Choisir le ou les groupes à considérer
    df_3DDSC = df_3DDSC[df_3DDSC['Group'].isin(include_groups)]
    df_2DDSC = df_2DDSC[df_2DDSC['Group'].isin(include_groups)]
    
    # 2. TODO: Conditionner la conservation des sujets déjà sauvegardés par l'amélioration du DSC prédit (en attendant les exclure)
    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    df_paths_nogt_with_pseudo = PathsFromDatasetBasis(root_train_nogt, True)
    exclude_pseudo = list(df_paths_nogt_with_pseudo['path_seg']) # Plutôt name vu que la sauvegarde est par patient désormais
    exclude_pseudo = [path.split('/')[-1] for path in exclude_pseudo]
    
    # 3. Récupérer les X meilleurs sujets au dessus d'un seuil minimal (groupe dépendant)
    bests_predictions_3D = GetBestsPredictions3D(df_3DDSC, n_subjects_max, saving_dsc_tresholds_basis, only_class=False)
    bests_predictions_2D = df_2DDSC[df_2DDSC['Name'].isin(list(bests_predictions['Name']))]
    # 4. Sauvegarder en filtrant les mauvaises segmentations 2D pour les sujets sélectionnés.
    
    
    if qc_level_saving == '2D':
        bests = get_bests_predictions(df_2DDSC, max_to_save//2, saving_dsc_tresholds_basis, exclude_groups, exclude_pseudo, only_class)
        bests.to_csv(os.path.join(path_folder_results, 'QC_best_saved_2D.csv'))
    else:
        bests = get_bests_predictions_3D(df_3DDSC, max_to_save//2, saving_dsc_tresholds_basis, exclude_groups, exclude_pseudo, only_class)
        bests.to_csv(os.path.join(path_folder_results, 'QC_best_saved_3D.csv'))
        
    
    n_saved_images = 0
       
    for n in range(len(bests)):
        
        name, group = bests.iloc[n][['Name', 'Group']]
        
        keys = [key for key in preds_all.keys() if name in key] 
        
        for key in keys:
        
            saving_path = os.path.join(root_df_final, 'Train/No_GT/', group, 'On5', key)
            pred = preds_all[key]
            
            if not os.path.exists(saving_path):
                cv2.imwrite(saving_path, pred)
                n_saved_images += 1
            
        
    print("Total saved 2D pseudo labels: ", n_saved_images)
            


def ControlQuality(root_df_final, path_folder_results, suffix_save, model_qc, MC=True, ratio=0, lat_flip=False, hor_flip=False, rot=False):

    # for a given step, we already have the No_GT predictions in a folder
    #preds_all = load_preds_dict(os.path.join(path_folder_results, 'Predictions_NoGT_cv2')) # No_GT need not to be huge, otherwise charge iteratively under.
    preds_all = load_preds_dict(os.path.join(path_folder_results, 'Predictions_Test')) # No_GT need not to be huge, otherwise charge iteratively under.
    #preds_all = load_preds_dict(path_folder_results)
    
    # Load the paths of relative input mris 
    #root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    root_train_nogt = os.path.join(root_df_final, 'Test/')
    df_paths_nogt = PathsFromDatasetBasis(root_train_nogt, False)
    
    names = list(set(list(df_paths_nogt['Name'])))
    
    df_3DDSC = pd.DataFrame(columns=['Group', 'Name', 'DSC Myo','MVSF Myo', 'DSC Tra', 'MVSF Tra', 'DSC Cav','MVSF Cav','DSC MP', 'MVSF MP','DSC Cav+', 'MVSF Cav+'])
    df_2DDSC = pd.DataFrame(columns=['Group', 'Name', 'Path', 'DSC Myo','MVSF Myo', 'DSC Tra', 'MVSF Tra', 'DSC Cav','MVSF Cav','DSC MP', 'MVSF MP','DSC Cav+', 'MVSF Cav+'])

   
    # Idée générale: on prédit et calcule le QC pour chaque image 2D et chaque patient 3D, sauvant au passage les masques
    # Puis on passe à la sauvegarde dans le dossier Train_NoGT:
    #
    
    for n, name in enumerate(names):
        
        if n % 40 == 0:
           print("Patients déjà traités: ", n, " Patient actuel: ", name)
           
        df_name = df_paths_nogt[df_paths_nogt['Name'] == name]
        
        group = df_paths_nogt[df_paths_nogt['Name'] == name]['path_all'].values[0].split('/')[-3]
        
        paths_all, paths_adapt = list(df_name['path_all']), list(df_name['path_adapt'])

        XuY = 0
        X = 0
        Y = 0
        
        for path_all, path_adapt in zip(paths_all, paths_adapt):
            
            dscs4tresh = {}
            path_id = path_all.split('/')[-1]
            
            img_ada = cv2.imread(path_adapt,-1)
                              
            res = preds_all[path_id]
            
            if MC:
                res[res > 1] = 2
              
            #TODO: ajouter prédiction avec rotations et renversements (pas compliqué et véritable potentiel) 
            if ratio > 0:
                img_ada = clipped_zoom(img_ada, ratio, order=1)
                res = clipped_zoom(res, ratio, order=0)
                
            if lat_flip:
                img_ada = np.flip(img_ada, 0)
                res = np.flip(res, 0)
            if hor_flip:
                img_ada = np.flip(img_ada, 1)
                res = np.flip(res, 1)
            if rot:
                img_ada = np.rot90(img_ada)
                res = np.rot90(res)
            
            if MC:
               n_classes = 3
            else:
               n_classes = 5
                         
            input_dc = create_x_qc(img_ada, res, n_classes)
            
            if MC:
                qc_output = model_qc.predict(input_dc)[0][0][0]  
            else:
                qc_output = model_qc.predict(input_dc)[0]
                
            dsc_2D, mvsf_2D = qc_output[:n_classes], qc_output[n_classes:]
            
            mvsf_2D = ((mvsf_2D * 2) - 1)*2
            
            if MC:
                df_2DDSC = df_2DDSC.append({'Group': group, 'Name':name, 'Path': path_id,'DSC Myo':dsc_2D[1],'MVSF Myo':mvsf_2D[1], 
                                        'DSC Tra': None,  'MVSF Tra': None, 'DSC Cav': None, 'MVSF Cav': None,
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': dsc_2D[2], 'MVSF Cav+': mvsf_2D[2]},ignore_index=True)
            else:
                df_2DDSC = df_2DDSC.append({'Group': group, 'Name':name, 'Path': path_id,'DSC Myo':dsc_2D[1],'MVSF Myo':mvsf_2D[1], 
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
           df_3DDSC = df_3DDSC.append({'Group': group, 'Name':name,'DSC Myo':DSC_3D[1],'MVSF Myo':MVSF_3D[1], 
                                        'DSC Tra': None,  'MVSF Tra': None, 'DSC Cav': None, 'MVSF Cav': None,
                                        'DSC MP': None, 'MVSF MP': None, 'DSC Cav+': DSC_3D[2], 'MVSF Cav+': MVSF_3D[2]},ignore_index=True)
        else:
           df_3DDSC = df_3DDSC.append({'Group': group, 'Name':name,'DSC Myo':DSC_3D[1],'MVSF Myo':MVSF_3D[1], 
                                        'DSC Tra': DSC_3D[2], 'MVSF Tra': MVSF_3D[2], 'DSC Cav': DSC_3D[3], 'MVSF Cav': MVSF_3D[3],
                                        'DSC MP':DSC_3D[4], 'MVSF MP': MVSF_3D[4], 'DSC Cav+': None,
                                       'MVSF Cav+': None},ignore_index=True)       
           
    #return df_3DDSC, df_2DDSC
    df_3DDSC.to_csv(os.path.join(path_folder_results, 'QC_3D_' + suffix_save + '.csv'))
    df_2DDSC.to_csv(os.path.join(path_folder_results, 'QC_2D_' + suffix_save + '.csv'))
    
    print("Quality Control of no_GT: Done")
   
    return preds_all, df_2DDSC, df_3DDSC
   

