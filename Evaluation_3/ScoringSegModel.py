import os
import pickle

import pandas as pd
from natsort import natsorted
from scipy.stats import ttest_ind
from scipy.stats import mannwhitneyu

from Preprocessing.CreateDSFinalAPHM import PathsFromDatasetBasis
from Preprocessing.utils_metrics import *

def score_model_test(model, root_df_final, path_folder_results):
    
    root_test = os.path.join(root_df_final, 'Test/')
    df_paths_test = PathsFromDatasetBasis(root_test, masks=True)
    
    folder_save = os.path.join(path_folder_results, 'Predictions_Test') + '/'
    inference_on_filenames(list(df_paths_test['path_all']), folder_save , model)
    
    #preds_test = load_preds_dict(folder_save)
    
    dfs_test, df_global, df_mwtest = results_per_group(folder_save, root_df_final, ['DCM', 'HCM', 'Healthy', 'ETC'],
                                                      path_folder_results)
    
   
def inference_DatasetB(model, root_df_final, path_folder_results):
    
    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    df_paths_nogt = PathsFromDatasetBasis(root_train_nogt, False)
    
    folder_save = os.path.join(path_folder_results, 'Predictions_NoGT_cv2') + '/'
    inference_on_filenames(list(df_paths_nogt['path_all']), folder_save , model)
    
    
    
    
def inference_on_filenames(x_all_test_filenames, folder_save, model):
    
    preds_test = {}
    
    for n, path_test in enumerate(x_all_test_filenames):
  
      img = cv2.imread(path_test).reshape(1,128,128,3) / 255

      predicted_label = model.predict(img)[0]
      res = np.argmax(predicted_label, axis=2).copy()
      res = getLargestConnectedComponent_2D(res)
      
      suffix = path_test.split('/')[-1]
      #preds_test[suffix] = res
      
      cv2.imwrite(os.path.join(folder_save, suffix), res)
      

    #return preds_test
 
   
def load_preds_dict(folder_name):
    
    preds = {}
    paths_preds = glob(folder_name + '/*')
    
    for path in paths_preds:
        
        preds[path.split('/')[-1]] = cv2.imread(path,0)
    
    return preds
    
    
def metrics_from_pred_2D(model_folder, PATH_GT, n_classes = 5):
    
    
    gts = sorted(glob(PATH_GT + '*.png'))
    preds = load_preds_dict(model_folder)
    
    n_file, names_gt = names_from_folder(PATH_GT)
    n_file, names_pred = names_from_folder(model_folder)
    
    dices = {}
    vols = {}
    pos=0
    
    names = [name for name in names_pred if name in names_gt]
    
    for name in names:
            
        preds_name = natsorted([path for path in preds.keys() if name in path])
        gts_name = natsorted([path for path in gts if name in path])
        
        
        for pred, gt in zip(preds_name, gts_name):
            dice = {}
            vol = {}
            x = cv2.imread(gt, 0)
            y = preds[pred]
            
            
            for c in range(0, n_classes):
                if np.any(np.array([y == c])) or np.any(np.array([x == c])):
                    vol[c] = 2*(np.array([y == c]).sum() - np.array([x == c]).sum())/\
                               (np.array([y == c]).sum() + np.array([x == c]).sum()) 
                
                else:
                    vol[c] = 0
                dice[c] = dc(np.array([x == c]), np.array([y == c]))
            
            dices[gt[len(PATH_GT):]] = dice
            vols[gt[len(PATH_GT):]] = vol
            
            if np.any(np.array([y > 1])):
                vol[5] = np.abs(ravd(np.array([x > 1]), np.array([y > 1])))
                vol[5] = 2*(np.array([y > 1]).sum() - np.array([x > 1]).sum())/\
                               (np.array([y > 1]).sum() + np.array([x > 1]).sum()) 
            else:
                vol[5] = 0
            
            dice[5] = dc(np.array([x > 1]), np.array([y > 1]))
               
    df = pd.DataFrame({'names': [name for name in dices.keys()]})
    
    for n in range(0, n_classes + 1):    
        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
        if n == 0:
            df['mean_dc'] = df['dc_class'+ str(n)]
        else:
            df['mean_dc'] += df['dc_class'+ str(n)]
        
    df['mean_dc'] = df['mean_dc'] / n_classes
    df['model_folder'] = model_folder
    
    return df
    

def metrics_from_pred(model_folder, PATH_GT, n_classes = 5):
    
    """
    
    model_folder: folder containing images to evaluate
    PATH_GT: folder with ground truth segmentations
    n_classes: number of classes (5 + Cav_total)
    
    """

    
    gts = sorted(glob(PATH_GT + '*.png'))
    preds = load_preds_dict(model_folder)
    
    n_file, names_gt = names_from_folder(PATH_GT)
    n_file, names_pred = names_from_folder(model_folder)
    
    dices = {}
    vols = {}
    pos=0
    
    names = [name for name in names_pred if name in names_gt]
    
    for name in names:
           
        preds_name = natsort.natsorted([path for path in preds.keys() if name in path])
        gts_name = natsort.natsorted([path for path in gts if name in path])
        X = []
        Y = []
        dice = {}
        vol = {}
        
        
        for pred, gt in zip(preds_name, gts_name):
        
            x = cv2.imread(gt, 0)
            y = preds[pred]
            X.append(x)
            Y.append(y)
            
        X = np.array(X)
        Y = np.array(Y)
        
        
        for c in range(0, n_classes):
            
            if np.any(np.array([Y == c])):
                vol[c] = 2*(np.array([Y == c]).sum() - np.array([X == c]).sum())/\
                               (np.array([Y == c]).sum() + np.array([X == c]).sum()) 
                
            else:
                vol[c] = 0
            dice[c] = dc(np.array([X == c]), np.array([Y == c]))
            
        # Cav +    
        if np.any(np.array([Y > 1])):
                vol[5] = 2*(np.array([Y > 1]).sum() - np.array([X > 1]).sum())/\
                               (np.array([Y > 1]).sum() + np.array([X > 1]).sum()) 
                
        else:
            vol[5] = 0
        dice[5] = dc(np.array([X > 1]), np.array([Y > 1]))
          
        dices[name] = dice
        vols[name] = vol
     
    df = pd.DataFrame({'names': names})
    
    for n in range(0, n_classes + 1):    
        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
       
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
        df_global = df_global.append({'Group': group, 'DSC Myo': myo, 'DSC Tra': tra, 'DSC Cav': cav, 'DSC MP': mp,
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
        df_mwtest = df_mwtest.append({'Group': group, 'DSC Myo': p_values[0], 'DSC Tra': p_values[1], 'DSC Cav': p_values[2], 'DSC MP': p_values[3],
                                     'MVSF Myo':p_values[4], 'MVSF Tra':p_values[5], 'MVSF Cav':p_values[6], 'MVSF MP': p_values[7]}, ignore_index=True)
    
    return df_mwtest
