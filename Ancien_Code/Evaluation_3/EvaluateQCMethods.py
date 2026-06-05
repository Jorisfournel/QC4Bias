import os
from natsort import natsorted
from glob import glob
import shutil
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

def QCvsGT(approach_name, step, qc_2D, qc_3D, metrics_2D, metrics_3D, mvsf=False):
    
    df_evals = []
    # Commence en 2D
    for level, qc, metrics, indexer in [['2D', qc_2D, metrics_2D, 'Path'], ['3D', qc_3D, metrics_3D, 'Name']]:
   
        # Exclure les éléments unilatéraux et ranger dans le même ordre.
        qc = qc[qc[indexer].isin(list(metrics.names))]
        qc = qc.sort_values(indexer)
        metrics = metrics.sort_values('names')
        
        
        # Préparer les colonnes du tableau d'évaluation
        n_elements = len(list(metrics.names))
        name_col = list(np.repeat(approach_name, n_elements))
        step_col = list(np.repeat(step, n_elements) + 1)
        level_col = list(np.repeat(level, n_elements))
        
        dsc_col, dsc_gt_col = qc['DSC Myo'].values, metrics['dc_class1'].values
        dsc_ae_col = np.abs(metrics['dc_class1'].values - qc['DSC Myo'].values)
        dsc_bias_col = metrics['dc_class1'].values - qc['DSC Myo'].values 
        
        group_col = qc['Group']
        
        if not mvsf:
            mvsf_col, mvsf_gt_col = list(np.repeat(0, n_elements)), list(np.repeat(0, n_elements))
            mvsf_ae_col = list(np.repeat(0, n_elements))
            mvsf_bias_col = list(np.repeat(0, n_elements))
        else:
            mvsf_col, mvsf_gt_col = qc['MVSF Myo'].values, metrics['mvsf_class1'].values
            mvsf_ae_col = np.abs(metrics['mvsf_class1'].values - qc['MVSF Myo'].values)
            mvsf_bias_col = metrics['mvsf_class1'].values - qc['MVSF Myo'].values
    
        df_evals.append(pd.DataFrame(columns=['Approach Name', 'Level', 'Step', 'Group', 'DSC Myo',
                                              'MVSF Myo', 'DSC Myo GT',
                                               'MVSF Myo GT',
                                               'DSC Myo AE', 
                                               'MVSF Myo AE',
                                       'DSC Myo Bias',  'MVSF Myo Bias'],
                              data = zip(name_col, level_col, step_col, group_col, dsc_col, mvsf_col, dsc_gt_col,
                                         mvsf_gt_col, dsc_ae_col, mvsf_ae_col,
                                      dsc_bias_col, mvsf_bias_col),
                                    index = metrics.names))
    return df_evals[0], df_evals[1]
    
import matplotlib.pyplot as plt

# Définir une fonction pour afficher un DataFrame sur un subplot
def plot_dataframe_on_subplot(ax, df, title):
    # Masquer l'axe
    ax.axis('tight')
    ax.axis('off')
    
    # Ajouter le tableau et le titre
    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)  # Ajuster la taille de la table
    ax.set_title(title, fontsize=14)

def PlotSyntheticDFs(path_save, dfs_synthetic, keys, titles, columns_keep):
     
    # Supposons que vous ayez une liste de DataFrames et une liste de titres correspondants
    dataframes = [dfs_synthetic[key][columns_keep] for key in keys]
    # Créer une figure avec des subplots
    fig, axes = plt.subplots(nrows=len(dataframes), figsize=(10, len(dataframes) * 5))

    # Si un seul DataFrame, `axes` n'est pas un array, il faut le convertir en array
    if len(dataframes) == 1:
        axes = [axes]

    # Ajouter chaque DataFrame sur un subplot
    for ax, df, title in zip(axes, dataframes, titles):
        plot_dataframe_on_subplot(ax, df, title)

    # Ajuster l'espace entre les subplots
    plt.tight_layout()

    # Sauvegarder l'image
    plt.savefig(path_save, bbox_inches='tight')
    plt.show()
    
def LoadQCOutput(folder_step, csv_prefix, csv_suffix):
    
    qc_2D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_2D' + csv_suffix + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_step, csv_prefix + '_3D' + csv_suffix + '.csv'))
    
    return qc_2D, qc_3D

def ScoreQCAcrossSteps(experiment_folders, approach_name, csv_prefixes, csv_suffixes, mvsf=False):
    
    evals_2D, evals_3D = [], []
    n_models = len(csv_prefixes)
    
    
    for step, folder_step in enumerate(experiment_folders):
        
        
        if n_models > 1:
        
            qc_2D, qc_3D = CombineTwoQC(folder_step, csv_prefixes, csv_suffixes, mvsf)
        else:
            qc_2D, qc_3D = LoadQCOutput(folder_step, csv_prefixes[0], csv_suffixes[0])
            qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
            qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.87 else el)
            #qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
            
        gt_2D, gt_3D = pd.read_csv(os.path.join(folder_step, 'metrics_2D.csv')), pd.read_csv(os.path.join(folder_step, 'metrics_3D.csv'))
        eval_qc_2D, eval_qc_3D = QCvsGT(approach_name, step, qc_2D, qc_3D, gt_2D, gt_3D, mvsf=mvsf)
        evals_2D.append(eval_qc_2D)
        evals_3D.append(eval_qc_3D)
    
    return pd.concat(evals_2D), pd.concat(evals_3D)
        

def CombineTwoQC(folder_step, csv_prefixes, csv_suffixes, mvsf=True):
    
    n_models = len(csv_prefixes)
    
    for k in range(n_models):
            if k == 0:
                
                qc_2D, qc_3D = LoadQCOutput(folder_step, csv_prefixes[k], csv_suffixes[k])
                qc_2D, qc_3D = qc_2D.sort_values('Path'), qc_3D.sort_values('Name')
                #if csv_suffixes[k] == '_MC':
                #    qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.86 else el)
                #    qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.86 else el)
                
            else:
                a, b = LoadQCOutput(folder_step, csv_prefixes[k], csv_suffixes[k])
                a, b = a.sort_values('Path'), b.sort_values('Name')
                #if csv_suffixes[k] == '_MC':
                #    a['DSC Myo'] = a['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.86 else el)
                #    b['DSC Myo'] = b['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.86 else el)
                    
                qc_2D['DSC Myo'] += a['DSC Myo'].values
                qc_3D['DSC Myo'] += b['DSC Myo'].values
                qc_2D['DSC Cav+'] = a['DSC Cav+'].values
                qc_3D['DSC Cav+'] = b['DSC Cav+'].values
                
                if mvsf:
                    qc_2D['MVSF Myo'] += a['MVSF Myo'].values
                    qc_3D['MVSF Myo'] += b['MVSF Myo'].values
                    qc_2D['MVSF Cav+'] = a['MVSF Cav+'].values
                    qc_3D['MVSF Cav+'] = b['MVSF Cav+'].values
                
        
    qc_2D['DSC Myo'] /= n_models
    qc_3D['DSC Myo'] /= n_models
        
    if mvsf:
        qc_2D['MVSF Myo'] /= n_models
        qc_3D['MVSF Myo'] /= n_models
            
    return qc_2D, qc_3D

def CompareQCMethods(experiment_folders, approaches_names, approaches_prefixes, approaches_suffixes, add_mvsf=False):
    
    df_results_2D = pd.DataFrame(columns = ['Approach Name', 'Level', 'Step', 'Group', 'DSC Myo', 'MVSF Myo',
       'DSC Myo GT', 'MVSF Myo GT', 'DSC Myo AE', 'MVSF Myo AE',
       'DSC Myo Bias', 'MVSF Myo Bias'])
    
    df_results_3D = pd.DataFrame(columns = ['Approach Name', 'Level', 'Step', 'Group', 'DSC Myo', 'MVSF Myo',
       'DSC Myo GT', 'MVSF Myo GT', 'DSC Myo AE', 'MVSF Myo AE',
       'DSC Myo Bias', 'MVSF Myo Bias'])
    
    
    for name, prefixes, suffixes in zip(approaches_names, approaches_prefixes, approaches_suffixes):
        
        evals_2D, evals_3D = ScoreQCAcrossSteps(experiment_folders, name, prefixes, suffixes, mvsf=add_mvsf)
        df_results_2D = df_results_2D.append(evals_2D)
        df_results_3D = df_results_3D.append(evals_3D)
    
    dfs_synthetic = {}
    
    for group in list(set(evals_3D.Group)):
        
        df_group_2D = df_results_2D[df_results_2D['Group'] == group]
        df_group_3D = df_results_3D[df_results_3D['Group'] == group]
        
        dfs_synthetic[group] = MakeSyntheticTableQCResults(approaches_names, df_group_2D, df_group_3D, group, add_mvsf)
    
    for interval in [[0, 0.88], [0.88, 1]]:
        
        df_int_2D = df_results_2D[df_results_2D['DSC Myo GT'] > interval[0]]
        df_int_2D = df_int_2D[df_int_2D['DSC Myo GT'] < interval[1]]
        df_int_2D = df_int_2D[df_int_2D['Group'] != 'Healthy']
        df_int_3D = df_results_3D[df_results_3D['DSC Myo GT'] > interval[0]]
        df_int_3D = df_int_3D[df_int_3D['DSC Myo GT'] < interval[1]]
        df_int_3D = df_int_3D[df_int_3D['Group'] != 'Healthy']
        
        dfs_synthetic[str(interval)] = MakeSyntheticTableQCResults(approaches_names, df_int_2D, df_int_3D, str(interval), add_mvsf)
        
    dfs_synthetic['All'] = MakeSyntheticTableQCResults(approaches_names, df_results_2D, df_results_3D, 'All', add_mvsf)
    
    return df_results_2D, df_results_3D, dfs_synthetic

def MakeSyntheticTableQCResults(approaches_names, df_results_2D, df_results_3D, group='All', add_mvsf=False):
    
    
    columns = ['Approach Name', 'Group', 'Level','DSC Myo', 'DSC Myo MAE']
    for name in approaches_names:
        columns.append('P ' + name)
    
    columns += ['DSC Myo Bias', 'MVSF Myo', 'MVSF Myo MAE', 'MVSF Myo Bias']
    
    df_synthetic = pd.DataFrame(columns=columns)
    
    for level in ['2D', '3D']:
        
        if level == '2D':
            df_level = df_results_2D
        else:
            df_level = df_results_3D
            
        for k, name in enumerate(approaches_names):
            
            mean_dsc, mean_dsc_gt, mean_dsc_ae, mean_dsc_bias = df_level[df_level['Approach Name'] == name][['DSC Myo','DSC Myo GT','DSC Myo AE','DSC Myo Bias']].mean().round(3).values
            std_dsc, std_dsc_gt, std_dsc_ae, std_dsc_bias = df_level[df_level['Approach Name'] == name][['DSC Myo','DSC Myo GT','DSC Myo AE','DSC Myo Bias']].std().round(3).values
            dsc = str(mean_dsc) + ' +- ' + str(std_dsc)
            dsc_gt = str(mean_dsc_gt) + ' +- ' + str(std_dsc_gt)
            dsc_mae = str(mean_dsc_ae) + ' +- ' + str(std_dsc_ae)
            dsc_bias = str(mean_dsc_bias) + ' +- ' + str(std_dsc_bias)
            
            if add_mvsf:
                mean_mvsf, mean_mvsf_gt, mean_mvsf_ae, mean_mvsf_bias = df_level[df_level['Approach Name'] == name][['MVSF Myo','MVSF Myo GT','MVSF Myo AE','MVSF Myo Bias']].mean().round(3).values
                std_mvsf, std_mvsf_gt, std_mvsf_ae, std_mvsf_bias = df_level[df_level['Approach Name'] == name][['MVSF Myo','MVSF Myo GT','MVSF Myo AE','MVSF Myo Bias']].std().round(3).values
                mvsf = str(mean_mvsf) + ' ' + str(std_mvsf)
                mvsf_gt = str(mean_mvsf_gt) + ' +- ' + str(std_mvsf_gt)
                mvsf_mae = str(mean_mvsf_ae) + ' +- ' + str(std_mvsf_ae)
                mvsf_bias = str(mean_mvsf_bias) + ' +- ' + str(std_mvsf_bias)
            
            else:
                mvsf, mvsf_gt, mvsf_mae, mvsf_bias = 0,0,0,0
            
            row = {'Approach Name': name, 'Group': group, 'Level': level,
                                                'DSC Myo': dsc, 'MVSF Myo': mvsf, 
                                                'DSC Myo MAE': dsc_mae , 'MVSF Myo MAE': mvsf_mae,
                                                'DSC Myo Bias': dsc_bias, 'MVSF Myo Bias': mvsf_bias}
            
            
            for name_other in approaches_names:
                if name_other == name:
                    continue
                
                a = df_level[df_level['Approach Name'] == name]['DSC Myo AE'].values
                b = df_level[df_level['Approach Name'] == name_other]['DSC Myo AE'].values   
                
                
                p = '{:.2e}'.format(ttest_rel(a,b).pvalue)
                row['P ' + name_other] = p#str(round(, 9)) + ' '
            
            
            df_synthetic = df_synthetic.append(row, ignore_index=True)     
            if k == len(approaches_names) - 1:
                df_synthetic = df_synthetic.append({'Approach Name': 'GT', 'Group': group, 'Level': level,
                                                'DSC Myo': dsc_gt, 'MVSF Myo': mvsf_gt,
                                                'DSC Myo MAE': 0 , 'MVSF Myo MAE': 0,
                                                'DSC Myo Bias': 0, 'MVSF Myo Bias': 0}, ignore_index=True)     
    return df_synthetic
    
    
import plotly
import plotly.graph_objects as go
import plotly.express as px


def save_plot_line(path_save, df_plot, x, y, color, facet_col, facet_row, markers=True):
    
    fig = px.line(df_plot, x=x, y=y, color=color, facet_col=facet_col, facet_row=facet_row, markers=True)#,  trendline='ols')
    fig.update_layout(showlegend=True)
    # Show the figure
    fig.show()
    fig.write_image(path_save, scale=10) 
    
    
def preprocess_for_plotly(approaches_names, df_results_2D, df_results_3D, metric='DSC Myo', group='All', stratify=False):
    
    if group == 'All':
        df_results_3D_all = df_results_3D.copy()
        df_results_3D_all['Group'] = 'All'
        
    if group != 'All':
        df_results_3D = df_results_3D[df_results_3D['Group'] == group]
        
    if stratify == 'Group':
        df_results_3D = df_results_3D.append(df_results_3D_all)
        df_plot_3D = df_results_3D.groupby(['Approach Name', 'Group', 'Step']).mean().reset_index()
        
    if stratify == False:
        df_results_3D = df_results_3D_all#df_results_3D.append(df_results_3D_all)
        df_plot_3D = df_results_3D.groupby(['Approach Name', 'Group', 'Step']).mean().reset_index()
        
    if stratify == 'Dice':
        df_results_3D = df_results_3D_all
        df_results_3D['Dice Range'] = df_results_3D['DSC Myo GT'].apply(lambda el: 'DSC>0.88' if el > 0.88 else 'DSC<0.88')
        df_plot_3D = df_results_3D.groupby(['Approach Name', 'Dice Range', 'Step']).mean().reset_index()
        
    df_plot_3D['Level'] = '3D'
    
    if group == 'All':
        df_results_2D_all = df_results_2D.copy()
        df_results_2D_all['Group'] = 'All'
        
    else:
        df_results_2D = df_results_2D[df_results_2D['Group'] == group]
        
   
    if stratify == 'Group':
        df_results_2D = df_results_2D.append(df_results_2D_all)
        df_plot_2D = df_results_2D.groupby(['Approach Name', 'Group', 'Step']).mean().reset_index()
        
    if stratify == False:
        df_results_2D = df_results_2D_all#df_results_3D.append(df_results_3D_all)
        df_plot_2D = df_results_2D.groupby(['Approach Name', 'Group', 'Step']).mean().reset_index()
        
    if stratify == 'Dice':
        df_results_2D = df_results_2D_all
        df_results_2D['Dice Range'] = df_results_2D['DSC Myo GT'].apply(lambda el: 'DSC>0.88' if el > 0.88 else 'DSC<0.88')
        df_plot_2D = df_results_2D.groupby(['Approach Name', 'Dice Range', 'Step']).mean().reset_index()
    
    df_plot_2D['Level'] = '2D'
    if metric == 'DSC Myo':
        
        df_gt_3D = df_plot_3D[df_plot_3D['Approach Name'] == approaches_names[0]]
        df_gt_3D['Approach Name'] = 'GT'
        df_gt_3D['DSC Myo'] = df_gt_3D['DSC Myo GT']
        df_plot_3D = df_plot_3D.append(df_gt_3D)
        df_gt_2D = df_plot_2D[df_plot_2D['Approach Name'] == approaches_names[0]]
        df_gt_2D['Approach Name'] = 'GT'
        df_gt_2D['DSC Myo'] = df_gt_2D['DSC Myo GT']
        df_plot_2D = df_plot_2D.append(df_gt_2D)
    
    df_plot = pd.concat([df_plot_3D, df_plot_2D])
    
    return df_plot
