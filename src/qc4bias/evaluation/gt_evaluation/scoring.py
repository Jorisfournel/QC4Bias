import os

from glob import glob 
import pandas as pd
from natsort import natsorted
from scipy.stats import ttest_ind
from scipy.stats import mannwhitneyu
import cv2
import numpy as np

from medpy.metric.binary import hd, dc, ravd



# Etape en cours:
# DSC moyen par classe au global, par classe, p-value entre groupes ou vs le groupe de référence
# Idem pour le QC ?

# Vision globale:
# Evolution du DSC global
#def analyse_quality_results(metrics_2D, metrics_3D, qc_2D, qc_3D, df_experiment, bias_axis, group_train_DA):

    # To analyze the metrics tables, we need to connect the patients names to their properties in df_experiment
    


def get_GT_metrics(folder_current_step, df_experiment, cfg):
    
    prediction_folder = os.path.join(folder_current_step, 'Predictions_DB_DC')

    metrics_2D = metrics_from_pred_2D(prediction_folder, df_experiment, cfg)
    metrics_2D = add_sums(metrics_2D, cfg['segmentation_parameters']['n_classes'])

    metrics_3D = metrics_from_pred(prediction_folder, df_experiment, cfg)
    
    #metrics_2D[cfg['id_col']] = metrics_2D['names'].apply(lambda el: '_'.join(el.split('_')[:-1]))
    #metrics_3D[cfg['id_col']] = metrics_3D['names']

    metrics_2D = pd.merge(df_experiment, metrics_2D, on=cfg['id_col'])
    metrics_3D = pd.merge(df_experiment, metrics_3D, on=cfg['id_col'])

    metrics_2D.to_csv(os.path.join(folder_current_step, 'Quality/metrics_2D.csv'))
    metrics_3D.to_csv(os.path.join(folder_current_step, 'Quality/metrics_3D.csv'))
    
    return metrics_2D, metrics_3D
    
def metrics_from_pred_2D(prediction_folder, df_experiment, cfg):
    
    classes_names = cfg['segmentation_parameters']['class_names']

    dices = {}
    preds_paths = []
    vols = {}
    n_classes = len(classes_names)
    
    for _, row in df_experiment.iterrows():

        name = row[cfg['id_col']]
        root_gt = row['Path_Patient_DS']
        prediction_patient_folder = os.path.join(prediction_folder, name)
        gts_name = natsorted(glob(os.path.join(root_gt, cfg['folder_seg'], '*')))
        preds_name = natsorted(glob(os.path.join(prediction_patient_folder, 'segmentations', '*')))
        
        preds_paths = preds_paths + preds_name

        if len(preds_name) == 0:
            continue
        
        for pred, gt in zip(preds_name, gts_name):

            dice = {}
            vol = {}
            x = cv2.imread(gt, 0)
            x = np.clip(x, 0, n_classes - 1)

            y = cv2.imread(pred, 0)

            suffix = gt.split('/')[-1]
            
            for c in range(0, n_classes):

                if np.any(np.array([y == c])) or np.any(np.array([x == c])):
                    vol[c] = 2*(np.array([y == c]).sum() - np.array([x == c]).sum())/\
                               (np.array([y == c]).sum() + np.array([x == c]).sum()) 
                
                else:
                    vol[c] = 0
                dice[c] = dc(np.array([x == c]), np.array([y == c]))
            
            dices[suffix] = dice
            vols[suffix] = vol
            
            # if n_classes > 3:
                
            #     if np.any(np.array([y > 1])):
            #         vol[5] = 2*(np.array([y > 1]).sum() - np.array([x > 1]).sum())/\
            #                    (np.array([y > 1]).sum() + np.array([x > 1]).sum()) 
            #     else:
            #         vol[5] = 0
            
            #     dice[5] = dc(np.array([x > 1]), np.array([y > 1]))
            
        
    
    df = pd.DataFrame({'suffix': [name for name in dices.keys()]})
    df['pred_path'] = [name for name in preds_paths]
    df[cfg['id_col']] = df['suffix'].apply(lambda el: el.split('_')[0])
    # if n_classes > 3:
    #     classes_names.append('Cav+')

    
    for n in range(0, len(classes_names)):   
        
        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
        
    new_columns_names = ['suffix', 'pred_path', cfg['id_col']]

    for classe in classes_names:
        new_columns_names.append('DSC ' + classe)
        new_columns_names.append('MVSF ' + classe)
    
    df.columns = new_columns_names

    return df
    
def add_sums(df: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    
    sums = {}
    
    for classe in range(n_classes):
        sums[classe] = []

    for pred_path in df['pred_path']:
            
        if not os.path.exists(pred_path):
            print(f"Warning: pred_path does not exist: {pred_path}")
        
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        
        for classe in range(n_classes):
        
            pred_classe = (pred == classe).astype(np.uint8)
            sums[classe].append(pred_classe.sum())

    for classe in range(n_classes):
        df[f'somme_pixels_class{classe}'] = sums[classe]
    
    return df

def metrics_from_pred(prediction_folder, df_experiment, cfg):
    
    """
    
    model_folder: folder containing images to evaluate
    PATH_GT: folder with ground truth segmentations
    n_classes: number of classes (5 + Cav_total)
    
    """
    classes_names = cfg['segmentation_parameters']['class_names']
    n_classes = len(classes_names)
    dices = {}
    vols = {}
    names = []

    for _, row in df_experiment.iterrows():

        name = row[cfg['id_col']]
        root_gt = row['Path_Patient_DS']
        prediction_patient_folder = os.path.join(prediction_folder, name)
        gts_name = natsorted(glob(os.path.join(root_gt, cfg['folder_seg'], '*')))
        preds_name = natsorted(glob(os.path.join(prediction_patient_folder, 'segmentations', '*')))
    
        X = []
        Y = []
        dice = {}
        vol = {}

        if len(preds_name) == 0:
            continue
        
        names.append(name)

        for pred, gt in zip(preds_name, gts_name):
        
            x = cv2.imread(gt, 0)
            x = np.clip(x, 0, n_classes - 1)
            y = cv2.imread(pred, 0)
            X.append(x)
            Y.append(y)
            
        X = np.array(X)
        Y = np.array(Y)
        
        for c in range(n_classes):
            
            if np.any(np.array([Y == c])):
                vol[c] = 2*(np.array([Y == c]).sum() - np.array([X == c]).sum())/\
                               (np.array([Y == c]).sum() + np.array([X == c]).sum()) 
                
            else:
                vol[c] = 0
            dice[c] = dc(np.array([X == c]), np.array([Y == c]))
            
        # Cav +   
        # if n_classes > 3:
           
        #     if np.any(np.array([Y > 1])):
        #         vol[5] = 2*(np.array([Y > 1]).sum() - np.array([X > 1]).sum())/\
        #                        (np.array([Y > 1]).sum() + np.array([X > 1]).sum()) 
                
        #     else:
        #         vol[5] = 0

        #     dice[5] = dc(np.array([X > 1]), np.array([Y > 1]))
          
        dices[name] = dice
        vols[name] = vol
     
    df = pd.DataFrame({cfg['id_col']: [name for name in dices.keys()]})
    # if n_classes > 3:
    #     classes_names.append('Cav+')
    
    
    for n in range(0, len(classes_names)):    

        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
       
    new_columns_names = [cfg['id_col']]

    for classe in classes_names:
        new_columns_names.append('DSC ' + classe)
        new_columns_names.append('MVSF ' + classe)
    
    df.columns = new_columns_names 
       
    return df
    
def results_per_group(folder_save, root_df_final, groups_test = ['DCM', 'HCM', 'Healthy', 'ETC'], path_folder_results='Results/'):


    dfs_test = {}

    df_global = pd.DataFrame(columns=['Group', 'DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP',
                                      'MVSF Myo', 'MVSF Tra', 'MVSF Cav', 'MVSF MP'])
    for group in groups_test:
    
        PATH_GT = os.path.join(root_df_final, 'Test', group, 'On5/')
        dfs_test[group] = metrics_from_pred(folder_save, PATH_GT)
        dfs_test[group].to_csv(os.path.join(path_folder_results, group + '_metrics.csv'))
        
        myo, tra, cav, mp, myo_v, tra_v, cav_v, mp_v = dfs_test[group][['dc_class1', 'dc_class2', 'dc_class3', 'dc_class4', 
                                             'mvsf_class1', 'mvsf_class2', 'mvsf_class3', 'mvsf_class4']].mean()
        df_global = df_global._append({'Group': group, 'DSC Myo': myo, 'DSC Tra': tra, 'DSC Cav': cav, 'DSC MP': mp,
                                     'MVSF Myo':myo_v, 'MVSF Tra':tra_v, 'MVSF Cav':cav_v, 'MVSF MP': mp_v}, ignore_index=True)
    
    df_global.to_csv(os.path.join(path_folder_results,'global_metrics.csv'))
    
    df_mwtest = pvalues_with_healthy(dfs_test, groups_test)
    
    df_mwtest.to_csv(os.path.join(path_folder_results,'MannWhitney_pvalues.csv'))
    
    return dfs_test, df_global, df_mwtest

   
def pvalues_with_healthy(dfs_test, groups_test):

    df_mwtest = pd.DataFrame(columns=['Group', 'DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP',
                                      'MVSF Myo', 'MVSF Tra', 'MVSF Cav', 'MVSF MP'])

    for group in groups_test:
    
        if group == 'Healthy':
            continue
        p_values = []
    
        for classe in ['dc_class1', 'dc_class2', 'dc_class3', 'dc_class4',
                      'mvsf_class1', 'mvsf_class2', 'mvsf_class3', 'mvsf_class4']:
            if dfs_test[group][classe].sum() != 0:
                t_stat, p_value = mannwhitneyu(dfs_test[group][classe], dfs_test['Healthy'][classe])
                p_values.append(p_value)
            else:
                p_values.append('All zero')
        df_mwtest = df_mwtest._append({'Group': group, 'DSC Myo': p_values[0], 'DSC Tra': p_values[1], 'DSC Cav': p_values[2], 'DSC MP': p_values[3],
                                     'MVSF Myo':p_values[4], 'MVSF Tra':p_values[5], 'MVSF Cav':p_values[6], 'MVSF MP': p_values[7]}, ignore_index=True)
    
    return df_mwtest

