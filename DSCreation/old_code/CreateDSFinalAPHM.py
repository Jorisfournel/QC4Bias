import os
import pandas as pd
from natsort import natsorted
from glob import glob
import shutil

from Preprocessing.utils_metrics import names_from_folder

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

def StratifyBasisAPHMDataset(df_groups, n_sample_per_group=35, n_sample_train_gt=100, take_all_healthy_test = True):
    """Function to stratify a given dataframe where each row is a patient 
    with column 'Group' indicating its pathological group (the existence of a 'Healthy'
    entry is assumed) and 'On5_Usage' whether it was used for 'Test' or 'Train' originally. 
    
    Arguments: df_groups: the input dataframe
               n_sample_per_group: number of cases per pathological group to include in testing set
               n_sample_train_gt: number of healthy to include in training set with gt
               take_all_healthy_test: include all healthy cases from 'Test' into in testing set
               
    returns three dataframes: one for test, one for train with gt, one for train w/o gt"""
    pathological_groups = set(list(df_groups['Group']))
    pathological_groups = [group for group in pathological_groups if group != 'Healthy']
    
    list_dataframes = []
    # Start with healthy
    if take_all_healthy_test:
        list_dataframes.append(df_groups[df_groups['Group'] == 'Healthy'][df_groups['On5_Usage'] == 'Test'])
    
    else:
        list_dataframes.append(df_groups[df_groups['Group'] == 'Healthy'][df_groups['On5_Usage'] == 'Test'].sample(n_sample_per_group))
    
    for group in pathological_groups:
      
        df_pathology = df_groups[df_groups['Group'] == group][df_groups['On5_Usage'] == 'Test']
        diff = n_sample_per_group - len(df_pathology)
        df_pathology = df_pathology.append(df_groups[df_groups['Group'] == group][df_groups['On5_Usage'] == 'Train'].sample(diff))
        list_dataframes.append(df_pathology)
        assert len(df_pathology) == n_sample_per_group
   

    df_test = pd.concat(list_dataframes)
    df_train = get_difference_dfs(df_groups, df_test)
    df_train_gt = df_train[df_train['Group'] == 'Healthy'].sample(n_sample_train_gt)
    df_train_nogt = get_difference_dfs(df_train, df_train_gt)
    
    return df_test, df_train_gt, df_train_nogt
    
    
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
    


def MigrateImagesToDatasetFinal(root_final, df_paths, df_test, df_train_gt, df_train_nogt, groups =  ['Healthy', 'DCM', 'HCM', 'ETC']):
    
    
    ROOT_DF_FINAL = root_final
    
    # Create folders
    for dset in ['Test/', 'Train/GT/', 'Train/No_GT/']:
        
        if not os.path.exists(ROOT_DF_FINAL + dset):
            os.makedirs(ROOT_DF_FINAL + dset)
            
        for group in groups:
            #We only train with Healthy manual annotations
            
            if dset == 'Train/GT/' and group != 'Healthy':
                continue
                
            if not os.path.exists(ROOT_DF_FINAL + dset + group + '/'):
                os.mkdir(ROOT_DF_FINAL + dset + group + '/')
                os.mkdir(ROOT_DF_FINAL + dset + group + '/templates_all/')
                os.mkdir(ROOT_DF_FINAL + dset + group + '/templates_adapthist/')
                os.mkdir(ROOT_DF_FINAL + dset + group + '/On5/')
                        
    if not os.path.exists(ROOT_DF_FINAL + 'Train/No_GT/Other/'):
            os.mkdir(ROOT_DF_FINAL + 'Train/No_GT/Other/')
            os.mkdir(ROOT_DF_FINAL + 'Train/No_GT/Other/' + '/templates_all/')
            os.mkdir(ROOT_DF_FINAL + 'Train/No_GT/Other/' + '/templates_adapthist/')
            os.mkdir(ROOT_DF_FINAL + 'Train/No_GT/Other/' + '/On5/')
            
    # Migrate testing, training_gt and training_nogt images   
    for dset, df in [['Test/', df_test], ['Train/GT/', df_train_gt], ['Train/No_GT/', df_train_nogt]]:
    
        print('We migrate images for ', dset)
        
        for name in df['Name']:
            
            group = df[df['Name'] == name]['Group'].values[0]
            df_paths_name = df_paths[df_paths['Name'] == name]
            
            for index, row in df_paths_name.iterrows():
            
                for data_type in [['path_all', 'templates_all'], ['path_adapt', 'templates_adapthist'], ['path_seg','On5']]:
                    
                    if dset == 'Train/No_GT/' and data_type[0] == 'path_seg':
                        continue
                        
                    source_file = row[data_type[0]]
                    path_suffix = source_file.split('/')[-1]
                    destination_file = ROOT_DF_FINAL + dset + group + '/' + data_type[1] + '/' + path_suffix
                
                    shutil.copy(source_file, destination_file)
            
        
    
    
