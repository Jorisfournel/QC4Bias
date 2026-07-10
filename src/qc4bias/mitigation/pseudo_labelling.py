import os
import pandas as pd
import numpy as np


# TODO: function that takes a list of model names, runs inference, saves each output
# as well as the average of two. Then uses the retained QC control for saving.


    
def GeneratePseudoWithQC(step, qc_2D, qc_3D, cfg, df_current_pseudo, experiment_folder, n_max_filtering=0, n_min_filtering=0, level_filtering='2D', delete_parameters = {'do': False}):
    
    criteria = cfg['criteria']
    id_col = cfg['id_col']
    variable = cfg['monitoring_parameters']['keep_classes'][0]
    qc_2D_criteria, qc_3D_criteria = ApplyCriteriaOnQCOutput(criteria, qc_2D, qc_3D, id_col)
     
     # Load currently existing pseudo-annotations (exclude from new selection)
     
    if not df_current_pseudo.empty:
       exclude_pseudo = list(df_current_pseudo['pred_path']) 

       # Exclude them from further analysis
       qc_2D_criteria = qc_2D_criteria[~qc_2D_criteria['pred_path'].isin(exclude_pseudo)]
     
       qc_2D_criteria, qc_3D_criteria = IntersectQCLevels(qc_2D_criteria, qc_3D_criteria, id_col, cut_level='2D')
     
     # Eventually restrict the maximum number of pseudo-annotation at this step       
    if n_max_filtering > 0:
     
        if level_filtering == '2D':
            if len(qc_2D_criteria) > n_max_filtering:
               qc_2D_criteria, qc_3D_criteria = DynamicQCFiltering(qc_2D_criteria, qc_3D_criteria, id_col, variable = variable, level=level_filtering, n_max=n_max_filtering, n_min=n_min_filtering)

        if level_filtering == '3D':
            if len(qc_3D_criteria) > n_max_filtering:
               qc_2D_criteria, qc_3D_criteria = DynamicQCFiltering(qc_2D_criteria, qc_3D_criteria, id_col, variable = variable, level=level_filtering, n_max=n_max_filtering, n_min=n_min_filtering)
    
    qc_2D_criteria['Step'] = step

    if df_current_pseudo.empty:
       df_pseudo = qc_2D_criteria
       
    else:
       df_pseudo = pd.concat([df_current_pseudo, qc_2D_criteria])
    
    if delete_parameters['do']:

        rate = delete_parameters['rate']
        delay = delete_parameters['delay']

        if hasattr(delete_parameters, 'keep_group'):
            
            keep_group = delete_parameters['keep_group']
            to_shrink = df_pseudo[df_pseudo['Pathological_Group'] != keep_group]
            to_keep = df_pseudo[df_pseudo['Step'] == keep_group]

        else:

            to_shrink = df_pseudo[df_pseudo['Step'] <= step - delay]
            to_keep = df_pseudo[df_pseudo['Step'] > step - delay]
        
        shrinked = remove_random_elements(to_shrink, fraction=rate)
        df_pseudo = pd.concat([shrinked, to_keep])
    
    df_pseudo.to_csv(os.path.join(experiment_folder, 'df_pseudo_labels.csv'))

    return df_pseudo


def remove_random_elements(df, fraction=0.1, random_seed=None):
    """
    Removes a random fraction of rows from the DataFrame.

    Parameters:
    - df: DataFrame from which rows will be removed.
    - fraction: The fraction of rows to remove (between 0 and 1).
    - random_seed: Seed for the random number generator (for reproducibility).

    Returns:
    - DataFrame with the specified fraction of rows removed.
    """
    # Set the seed for reproducibility
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Determine the number of rows to remove
    num_rows = len(df)
    num_to_remove = int(num_rows * fraction)
    
    # Get random indices to remove
    indices_to_remove = np.random.choice(df.index, num_to_remove, replace=False)
    
    # Drop the rows
    df_dropped = df.drop(indices_to_remove)
    
    return df_dropped

    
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

    
def LoadQCOutput(folder_step, csv_prefix, csv_suffix):
    
    qc_2D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_2D' + csv_suffix + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_3D' + csv_suffix + '.csv'))
    
    return qc_2D, qc_3D
    
            

def IntersectQCLevels(qc_2D, qc_3D, id_col, cut_level='3D'):
    
    if cut_level == '3D':
        
        qc_2D = qc_2D[qc_2D[id_col].isin(list(qc_3D[id_col]))]
        
    else:
        qc_3D = qc_3D[qc_3D[id_col].isin(list(qc_2D[id_col]))]
        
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
    

    
def ApplyCriteriaOnQCOutput(criteria, qc_2D, qc_3D, id_col, metric_column='DSC class1'):

    df_3D, df_2D = qc_3D.copy(), qc_2D.copy()
    
    # if criteria['gap HCM'] > 0:
    #     df_2D.loc[df_2D['Pathological_Group'].isin(['HCM', 'Pheno', 'Other']), metric_column] -= criteria['gap HCM']
    #     df_3D.loc[df_3D['Pathological_Group'].isin(['HCM', 'Pheno', 'Other']), metric_column] -= criteria['gap HCM']

    # if criteria['gap ES'] > 0:
    #     df_2D.loc[df_2D['ED_or_ES'].isin(['ES']), metric_column] += criteria['gap ES']
    #     df_3D.loc[df_3D['ED_or_ES'].isin(['ES']), metric_column] += criteria['gap ES']
    if 'Groups' in criteria.keys():

        exclude_groups = criteria['Groups']
        
        for axis, group in exclude_groups:
            
            df_3D, df_2D = df_3D[~df_3D[axis].isin(group)], df_2D[~df_2D[axis].isin(group)]
        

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
                df = df[~df['pred_path'].isin(list(df_2D.pred_path))]
           
        if level == '2D_out':
            df = df_2D
           
        df = ApplyCriterion(df, criterion)
        
        if '3D' in level:
            df_3D = df
            df_2D, df_3D = IntersectQCLevels(df_2D, df_3D, id_col, cut_level='3D')
            
        if level == '2D_out':
            df_2D = df
            #df_2D, df_3D = IntersectQCLevels(df_2D, df_3D, cut_level='3D')
            
        if level == '2D_in':
            
            if len(criteria['3D_in'].keys()) != 0:
                df_2D = pd.concat([df_2D, df])
            else:
                df_2D = df
        
    return df_2D, df_3D 

def DynamicQCFiltering(qc_2D, qc_3D, id_col, level='2D', variable='DSC class1', n_max=100, n_min=2):
    
    if level == '2D':
        df = qc_2D.copy()
    else:
        df = qc_3D.copy()
    
    threshold = df[variable].min()
    
    while len(df) > n_max:
          threshold += 0.0002
          df = df[df[variable] > threshold]

    while len(df) < n_min:
          threshold -= 0.0002
          df = df[df[variable] > threshold]

    print("Final ", variable, "thresholding value: ", threshold)
    
    if level == '2D':
        qc_2D = df
        qc_2D, qc_3D = IntersectQCLevels(qc_2D, qc_3D, id_col, cut_level='2D')
        
    else:
        qc_3D = df
        qc_2D, qc_3D = IntersectQCLevels(qc_2D, qc_3D, id_col, cut_level='3D')
    
    return qc_2D, qc_3D
    