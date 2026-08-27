import os
import pandas as pd
import numpy as np
from natsort import natsorted, index_natsorted, order_by_index
from scipy.stats import mannwhitneyu, ks_2samp, ttest_1samp
from PIL import Image, ImageDraw, ImageFont

import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.table as tbl

def tableau_perf(method_name, df_qc, df_gt, classe, factor_list):

    print(f'Start analysis for {method_name}')
    # global biais, MAE 

    vect_diff = df_qc[classe].values - df_gt[classe].values
    global_bias = str(vect_diff.mean().round(3)) + '±' + str(vect_diff.std().round(3))
    mae = str(np.abs(vect_diff).mean().round(3)) + '±' + str(np.abs(vect_diff).std().round(3)) 
    p_bias = ttest_1samp(vect_diff, popmean=0).pvalue
    print(f'Biais global de {global_bias} avec p={p_bias.round(5)}, MAE de {mae}')

    # groupe

    diffs = []

    for col in factor_list:
        
        for group in df_qc[col].value_counts().index:

            mean_qc = df_qc[df_qc[col] == group][classe].mean()
            mean_gt = df_gt[df_gt[col] == group][classe].mean()

            diff = mean_qc - mean_gt

            diffs.append(diff)
        
    #mae = str(round(np.abs(np.array(diffs)).mean(), 3)) + ' ' + str(round(np.abs(np.array(diffs)).std(), 3))
    vect_diff_gr = np.array(diffs)
    
    global_bias = str(vect_diff_gr.mean().round(3)) + '±' + str(vect_diff_gr.std().round(3))
    mae = str(np.abs(vect_diff_gr).mean().round(3)) + '±' + str(np.abs(vect_diff_gr).std().round(3)) 
        
    p_bias = ttest_1samp(vect_diff_gr, popmean=0).pvalue
    print(f'Biais groupe de {global_bias} avec p={p_bias.round(5)}, MAE de {mae}')

    return vect_diff, vect_diff_gr


def SaveMonitoringTables(monitoring_parameters, metrics, save_folder, plot=False):

    # monitoring_parameters expected values:
    #   'metrics': metric column in qc and gt 
    #   'QC_alone': True if we ignore gt
    #   'Oppose Models': if we have two evaluated segmenation models to compare

    for classe in monitoring_parameters['metrics']:
    
        if monitoring_parameters['QC alone']:
        
            table_qc_3D = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics['qc_3D'], 'QC')
            table_qc_2D = generate_bias_table(classe, monitoring_parameters['monitoring'] + ['Slice_Position'], metrics['qc_2D'], 'QC')
        
            save_table(table_qc_3D, save_folder, classe + '_table_qc_3D') 
            save_table(table_qc_2D, save_folder, classe + '_table_qc_2D') 

            if monitoring_parameters['Oppose Models']:
               
               table_qc_3D_1 = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics['qc_3D_1'], 'QC')
               table_qc_2D_1 = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics['qc_2D_1'], 'QC')

               save_table(table_qc_3D_1, save_folder, classe + '_table_qc_3D_1') 
               save_table(table_qc_2D_1, save_folder, classe + '_table_qc_2D_1') 
               
               qc_2D, qc_3D, qc_2D_1, qc_3D_1 = metrics['qc_2D'].copy(), metrics['qc_3D'].copy(), metrics['qc_2D_1'].copy(), metrics['qc_3D_1'].copy()
               qc_3D_1[classe + ' 2'] = qc_3D[classe]
               qc_2D_1[classe + ' 2'] = qc_2D[classe]
               keep_classes = [classe, classe + ' 2']

               qc_2D, qc_3D = qc_2D_1, qc_3D_1

            else:
               qc_2D, qc_3D = metrics['qc_2D'].copy(), metrics['qc_3D'].copy()
               keep_classes = [classe]
            
            if plot:
                generate_concatenated_plots(classe, qc_3D, qc_3D, monitoring_parameters['monitoring'], monitoring_parameters['titles'], keep_classes, classe + '_3D_QC_alone', save_folder, only_aphm=False, equalize_GT_QC=True, font_size=20)
                generate_concatenated_plots(classe, qc_2D, qc_2D, monitoring_parameters['monitoring'], monitoring_parameters['titles'] + ['Slice Position'], keep_classes, classe + '_2D_QC_alone', save_folder, only_aphm=False, equalize_GT_QC=True, font_size=20)
          
            if monitoring_parameters['detailed'] == True:
                generate_statistical_tables(classe, metrics['qc_3D'], metrics['qc_3D'], monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_3D', monitoring_parameters['QC=GT'])
                generate_statistical_tables(classe, metrics['qc_2D'], metrics['qc_2D'], monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_2D', monitoring_parameters['QC=GT'])
            
        if monitoring_parameters['QC=GT'] and 'Tra' not in classe and 'MP' not in classe:
        
            table_qc_vs_gt_2D, table_qc_vs_gt_3D = generate_stable_QC_GT(classe, monitoring_parameters, metrics['qc_2D'], metrics['qc_3D'], 
                                                                         metrics['metrics_2D'], metrics['metrics_3D'])
   
            if monitoring_parameters['Oppose Models']:
                
               table_qc_vs_gt_2D_1, table_qc_vs_gt_3D_1 = generate_stable_QC_GT(classe, monitoring_parameters, metrics['qc_2D_1'], metrics['qc_3D_1'], 
                                                                         metrics['metrics_2D_1'], metrics['metrics_3D_1'])

               save_table(table_qc_vs_gt_3D_1, save_folder, classe + '_table_qc_vs_gt_3D_1') 
               save_table(table_qc_vs_gt_2D_1, save_folder, classe + '_table_qc_vs_gt_2D_1') 

               qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(metrics['qc_2D'].copy(), metrics['qc_3D'].copy(), metrics['metrics_2D'], metrics['metrics_3D'], monitoring_parameters['id_col']) 
               qc_2D_GT_1, qc_3D_GT_1, metrics_2D_1, metrics_3D_1 = EqualizeQCGT(metrics['qc_2D_1'].copy(), metrics['qc_3D_1'].copy(), metrics['metrics_2D_1'], metrics['metrics_3D_1'], monitoring_parameters['id_col']) 
               

               qc_3D_GT_1[classe + ' 2'] = qc_3D_GT[classe]
               metrics_3D_1[classe + ' 2'] = metrics_3D[classe]
               qc_2D_GT_1[classe + ' 2'] = qc_2D_GT[classe]
               metrics_2D_1[classe + ' 2'] = metrics_2D[classe]
               print('HERE')
               keep_classes = [classe, classe + ' 2']
               qc_2D_GT, qc_3D_GT = qc_2D_GT_1, qc_3D_GT_1
               metrics_2D, metrics_3D = metrics_2D_1, metrics_3D_1

            else:
               qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(metrics['qc_2D'].copy(), metrics['qc_3D'].copy(), metrics['metrics_2D'], metrics['metrics_3D'], monitoring_parameters['id_col']) 
               keep_classes = [classe]

            if plot:
                generate_concatenated_plots(classe, qc_3D_GT, metrics_3D, monitoring_parameters['monitoring'], monitoring_parameters['titles'],  keep_classes, classe + '_3D', save_folder, only_aphm=False, equalize_GT_QC=True, font_size=20)
                #generate_concatenated_plots(classe, qc_2D_GT, metrics_2D, monitoring_parameters['monitoring'],monitoring_parameters['titles'],  keep_classes, classe + '_3D', save_folder, only_aphm=False, equalize_GT_QC=True, font_size=20)
                generate_concatenated_plots(classe, qc_2D_GT, metrics_2D, monitoring_parameters['monitoring'], monitoring_parameters['titles'] + ['Slice Position'] , keep_classes, classe + '_2D', save_folder, only_aphm=False, equalize_GT_QC=True, font_size=20)

            save_table(table_qc_vs_gt_3D, save_folder, classe + '_table_qc_vs_gt_3D') 
            save_table(table_qc_vs_gt_2D, save_folder, classe + '_table_qc_vs_gt_2D') 
        
            if monitoring_parameters['detailed'] == True:

                qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(metrics['qc_2D'].copy(), metrics['qc_3D'].copy(), metrics['metrics_2D'], metrics['metrics_3D'], monitoring_parameters['id_col']) 
                generate_statistical_tables(classe, qc_3D_GT, metrics_3D, monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_3D_GT', True)
                generate_statistical_tables(classe, qc_2D_GT, metrics_2D, monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_2D_GT', monitoring_parameters['QC=GT'])

                if monitoring_parameters['Oppose Models']:
                    qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(metrics['qc_2D_1'].copy(), metrics['qc_3D_1'].copy(), metrics['metrics_2D_1'], metrics['metrics_3D_1'], monitoring_parameters['id_col']) 
                    generate_statistical_tables(classe, qc_3D_GT, metrics_3D, monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_3D_GT_1', True)
                    generate_statistical_tables(classe, qc_2D_GT, metrics_2D, monitoring_parameters['monitoring'], save_folder, classe+ '_detailed_table_2D_GT_1', monitoring_parameters['QC=GT'])
                




def load_previous_step_QC(folder_previous_step, suffix_qc= 'Mix', add_bias=False, UKBB=False):

    metrics_2D = pd.read_csv(os.path.join(folder_previous_step, 'metrics_2D.csv'))
    metrics_3D = pd.read_csv(os.path.join(folder_previous_step, 'metrics_3D.csv'))

    qc_2D = pd.read_csv(os.path.join(folder_previous_step, 'QC_2D_' + suffix_qc + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_previous_step, 'QC_3D_' + suffix_qc + '.csv'))

    columns_2D = qc_2D.columns
    columns_2D = [col.replace('_x', '') for col in columns_2D]
    qc_2D.columns = columns_2D

    columns_3D = qc_3D.columns
    columns_3D = [col.replace('_x', '') for col in columns_3D]
    qc_3D.columns = columns_3D

    qc_2D, qc_3D = PreprocessQCTables(qc_2D, qc_3D, add_bias, UKBB)
    metrics_2D, metrics_3D = PreprocessGTTables(metrics_2D, metrics_3D, UKBB)

    return qc_2D, qc_3D, metrics_2D, metrics_3D

def generate_bias_table(classe, monitoring_parameters, metrics, metric_type):
        
        monitorings = monitoring_parameters
        
        model_table = pd.DataFrame(columns=['Attribute', 'Metric Type', 'Mean of Means', 'Mean of SDs', 'SD of Means','SD of SDs', 'SER'])
        
        for monitor in monitorings:
            
            group_dsc_means = []
            group_dsc_stds = []

            for group in metrics[monitor].dropna().unique():
                # Filter the data for the specific group
                group_data = metrics[metrics[monitor] == group]

                # Calculate mean and std for DSC Myo
                mean_val = group_data[classe].mean()
                std_val = group_data[classe].std()

                group_dsc_means.append(mean_val)
                group_dsc_stds.append(std_val)
            
            # Calculate global mean and std of means
            mean_of_means = np.mean(group_dsc_means)
            sd_of_means = np.std(group_dsc_means)
            
            # Compute SD of the SDs (SD of the group standard deviations)
            mean_of_sd = np.mean(group_dsc_stds)
            sd_sd = np.std(group_dsc_stds)

            # Compute SER (Skewed Error Ratio)
            if len(group_dsc_means) > 0:
                
                max_error = max(1 - np.array(group_dsc_means))
                min_error = min(1 - np.array(group_dsc_means))
                ser = max_error / min_error if min_error > 0 else float('inf')
            else:
                ser = float('inf')

            # Populate the table with global statistics for the current monitoring parameter
            model_table.loc[len(model_table) + 1] = {
                'Attribute': monitor,
                'Metric Type': metric_type,
                'Mean of Means': round(mean_of_means * 100, 2),
                'SD of Means': round(sd_of_means * 100, 2),
                'Mean of SDs':  round(mean_of_sd * 100, 2),
                'SD of SDs':  round(sd_sd * 100, 2),
                'SER': round(ser, 2) if not np.isnan(ser) and ser != float('inf') else "N/A"
            }

            # Add a blank row to separate attributes
            model_table.loc[len(model_table) + 1] = {
                'Attribute': '',
                'Metric Type': '',
                'Mean of Means': '',
                'SD of Means': '',
                'Mean of SDs': '',
                'SD of SDs': '',
                'SER': ''
            }

        return model_table

  
def generate_stable_QC_GT(classe, monitoring_parameters, qc_2D, qc_3D, metrics_2D, metrics_3D, add_MAE=True):

        qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(qc_2D.copy(), qc_3D.copy(), metrics_2D, metrics_3D, monitoring_parameters['id_col']) 

        table_qc_gt_3D = generate_bias_table(classe, monitoring_parameters['monitoring'], qc_3D_GT, 'QC 3D')
        
        table_gt_3D = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics_3D, 'GT 3D')
        table_qc_vs_gt_3D = merge_two_tables(table_qc_gt_3D, table_gt_3D, axis=0, mae = add_MAE)
   
        table_qc_gt_2D = generate_bias_table(classe, monitoring_parameters['monitoring'], qc_2D_GT, 'QC 2D')
        table_gt_2D = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics_2D, 'GT 2D')
        table_qc_vs_gt_2D = merge_two_tables(table_qc_gt_2D, table_gt_2D, axis=0, mae = add_MAE)

        return table_qc_vs_gt_2D, table_qc_vs_gt_3D



def generate_stable_QC1_QC2_GT(classe, monitoring_parameters, qc_2D, qc_3D, qc_2D_1, qc_3D_1, metrics_2D, metrics_3D, id_col, add_MAE=True):

        qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(qc_2D.copy(), qc_3D.copy(), metrics_2D, metrics_3D, id_col) 
        qc_2D_GT_1, qc_3D_GT_1, metrics_2D, metrics_3D = EqualizeQCGT(qc_2D_1.copy(), qc_3D_1.copy(), metrics_2D, metrics_3D, id_col) 

        table_qc_gt_3D = generate_bias_table(classe, monitoring_parameters['monitoring'], qc_3D_GT, 'QC 1 3D')
        table_qc_gt_3D_1 = generate_bias_table(classe, monitoring_parameters['monitoring'], qc_3D_GT_1, 'QC 2 3D')
        table_gt_3D = generate_bias_table(classe, monitoring_parameters['monitoring'], metrics_3D, 'GT 3D')
        table_qc_vs_gt_3D = merge_three_tables(table_qc_gt_3D, table_qc_gt_3D_1, table_gt_3D, axis=0, mae = add_MAE)
   
        table_qc_gt_2D = generate_bias_table(classe, monitoring_parameters['monitoring'] + ['Slice_Position'], qc_2D_GT, 'QC 1 2D')
        table_qc_gt_2D_1 = generate_bias_table(classe, monitoring_parameters['monitoring'] + ['Slice_Position'], qc_2D_GT_1, 'QC 2 2D')
        table_gt_2D = generate_bias_table(classe, monitoring_parameters['monitoring'] + ['Slice_Position'], metrics_2D, 'GT 2D')
        table_qc_vs_gt_2D = merge_three_tables(table_qc_gt_2D, table_qc_gt_2D_1, table_gt_2D, axis=0, mae = add_MAE)

        return table_qc_vs_gt_2D, table_qc_vs_gt_3D

def save_table(table, save_folder, suffix):

    # Save the combined table as a CSV file
    table_path = os.path.join(save_folder, suffix + '.csv')
    table.to_csv(table_path, index=False)
    
    # Generate a PNG image of the final table
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')

    # Convert the table to a matplotlib table
    table_to_display = table
    table = ax.table(cellText=table_to_display.values, colLabels=table_to_display.columns, cellLoc='center', loc='center')
    
    # Save the table as a PNG file
    png_path = os.path.join(save_folder, suffix + '.png')
    plt.savefig(png_path, bbox_inches='tight', dpi=300)



def merge_two_tables(table_1, table_2, axis=0, mae=True):
    

    if axis == 0:
        table_1.replace('', np.nan, inplace=True)
        table_2.replace('', np.nan, inplace=True)
        table_1 = table_1.dropna()
        table_2 = table_2.dropna()
        table_merged = pd.DataFrame()

        for attr in table_1['Attribute'].unique():

            line = pd.concat([table_1[table_1['Attribute'] == attr], table_2[table_2['Attribute'] == attr]], axis=0).reset_index(drop=True)

            if len(table_merged) == 0:
                table_merged = pd.DataFrame(line)
            else:
                #table_merged.loc[len(table_merged) + 1] = line
                table_merged = pd.concat([table_merged, line], axis=0)
                table_merged.loc[len(table_merged) + 1] = {
                    'Attribute': '',
                    'Metric Type': '',
                    'Mean of Means': '',
                    'SD of Means': '',
                    'Mean of SDs': '',
                    'SD of SDs': '',
                    'SER': ''
                }
        
        if mae:

            row = ['MAE', 'QC vs GT']

            mae_mean = np.round(np.abs(table_1[table_1.columns[2:]] - table_2[table_2.columns[2:]]).mean(), 2)
            mae_std = np.round(np.abs(table_1[table_1.columns[2:]] - table_2[table_2.columns[2:]]).std(), 2)
            mae = [str(a) +' ± ' + str(b) for (a,b) in zip(mae_mean, mae_std)]
            row = row + mae
            add = {}
            columns = ['Attribute', 'Metric Type', 'Mean of Means', 'Mean of SDs', 'SD of Means', 'SD of SDs', 'SER']
            for n, col in enumerate(columns):
                add[col] = row[n]
            table_merged.loc[len(table_merged) + 1] = add

    else: 
        # Combine the tables side by side
        table_merged = pd.concat([table_1, table_2], axis=1, keys=['Table 1', 'Table 2'])

    return table_merged

def merge_three_tables(table_1, table_2, table_3, axis=0, mae=True):
    
    if axis == 0:
        table_1.replace('', np.nan, inplace=True)
        table_2.replace('', np.nan, inplace=True)
        table_3.replace('', np.nan, inplace=True)
        table_1 = table_1.dropna()
        table_2 = table_2.dropna()
        table_3 = table_3.dropna()
        table_merged = pd.DataFrame()
        for attr in table_1['Attribute'].unique():
            line = pd.concat([table_1[table_1['Attribute'] == attr], table_2[table_2['Attribute'] == attr],
                              table_3[table_3['Attribute'] == attr]], axis=0).reset_index(drop=True)
            table_merged.loc[len(table_merged) + 1] = line
            table_merged.loc[len(table_merged) + 1] = {
                'Attribute': '',
                'Metric Type': '',
                'Mean of Means': '',
                'SD of Means': '',
                'Mean of SDs': '',
                'SD of SDs': '',
                'SER': ''
            }
        
        if mae:
            
            row = ['MAE', 'QC 1 vs GT']

            mae_mean = np.round(np.abs(table_1[table_1.columns[2:]] - table_3[table_3.columns[2:]]).mean(), 2)
            mae_std = np.round(np.abs(table_1[table_1.columns[2:]] - table_3[table_3.columns[2:]]).std(), 2)
            mae = [str(a) +' ± ' + str(b) for (a,b) in zip(mae_mean, mae_std)]
            row = row + mae
            add = {}
            columns = ['Attribute', 'Metric Type', 'Mean of Means','Mean of SDs',  'SD of Means', 'SD of SDs', 'SER']
            for n, col in enumerate(columns):
                add[col] = row[n]
            table_merged.loc[len(table_merged) + 1] = add

            row = ['MAE', 'QC 2 vs GT']

            mae_mean = np.round(np.abs(table_2[table_2.columns[2:]] - table_3[table_3.columns[2:]]).mean(), 2)
            mae_std = np.round(np.abs(table_2[table_2.columns[2:]] - table_3[table_3.columns[2:]]).std(), 2)
            mae = [str(a) +' ± ' + str(b) for (a,b) in zip(mae_mean, mae_std)]
            row = row + mae
            add = {}
            columns = ['Attribute', 'Metric Type', 'Mean of Means', 'Mean of SDs','SD of Means',  'SD of SDs', 'SER']
            for n, col in enumerate(columns):
                add[col] = row[n]
            table_merged.loc[len(table_merged) + 1]= add

    else: 
        # Combine the tables side by side
        table_merged = pd.concat([table_1, table_2, table_3], axis=1, keys=['Table 1', 'Table 2', 'Table 3'])

    return table_merged

def PreprocessQCTables(qc_2D, qc_3D, add_bias=False, UKBB=False):

    qc_2D = AddSlicePosition(qc_2D, column = 'Path')

    if not UKBB:
        qc_3D = qc_3D[qc_3D.DS_Origin != 'UKBB_GT']
        qc_2D = qc_2D[qc_2D.DS_Origin != 'UKBB_GT']
        qc_3D = qc_3D[qc_3D.DS_Origin != 'UKBB']
        qc_2D = qc_2D[qc_2D.DS_Origin != 'UKBB']
    
    if add_bias:
        qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.85 else el)
        qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.02 if el > 0.85 else el)
        
    qc_3D['DSC Avg'] = (qc_3D['DSC Myo'] + qc_3D['DSC Cav+']) / 2
    qc_2D['DSC Avg'] = (qc_2D['DSC Myo'] + qc_2D['DSC Cav+']) / 2

    qc_3D['MVSF Avg'] = (np.abs(qc_3D['MVSF Myo']) + np.abs(qc_3D['MVSF Cav+'])) / 2
    qc_2D['MVSF Avg'] = (np.abs(qc_2D['MVSF Myo']) + np.abs(qc_2D['MVSF Cav+'])) / 2


    return qc_2D, qc_3D


def PreprocessGTTables(metrics_2D, metrics_3D, UKBB=False):

    metrics_2D = AddSlicePosition(metrics_2D, column = 'names')

    if not UKBB:
        metrics_3D = metrics_3D[metrics_3D.DS_Origin != 'UKBB_GT']
        metrics_2D = metrics_2D[metrics_2D.DS_Origin != 'UKBB_GT']
    
    metrics_3D['DSC Avg'] = (metrics_3D['DSC Myo'] + metrics_3D['DSC Cav+']) / 2
    metrics_2D['DSC Avg'] = (metrics_2D['DSC Myo'] + metrics_2D['DSC Cav+']) / 2

    metrics_3D['MVSF Avg'] = (np.abs(metrics_3D['MVSF Myo']) + np.abs(metrics_3D['MVSF Cav+'])) / 2
    metrics_2D['MVSF Avg'] = (np.abs(metrics_2D['MVSF Myo']) + np.abs(metrics_2D['MVSF Cav+'])) / 2

    return metrics_2D, metrics_3D

def EqualizeQCGT(qc_2D, qc_3D, metrics_2D, metrics_3D, id_col):
    
    
    qc_3D_GT = qc_3D[qc_3D['Has_Mask'] == 'GT']
    qc_2D_GT = qc_2D[qc_2D['Has_Mask'] == 'GT']

    qc_3D_GT = qc_3D[qc_3D[id_col].isin(metrics_3D[id_col])]
    qc_2D_GT = qc_2D[qc_2D['pred_path'].isin(metrics_2D['pred_path'])]

    metrics_3D = metrics_3D[metrics_3D[id_col].isin(qc_3D[id_col])]
    metrics_2D = metrics_2D[metrics_2D['pred_path'].isin(qc_2D['pred_path'])]

    qc_2D_GT = qc_2D_GT.sort_values('pred_path')
    metrics_2D = metrics_2D.sort_values('pred_path')

    qc_3D_GT = qc_3D_GT.sort_values(id_col)
    metrics_3D = metrics_3D.sort_values(id_col)
    
    #qc_2D_GT = qc_2D_GT[~qc_2D_GT.Slice_Position.isin([0, 9])]
    #metrics_2D = metrics_2D[~metrics_2D.Slice_Position.isin([0, 9])]
    #qc_2D_GT = qc_2D_GT.sort_values('Slice_Position')
    #metrics_2D = metrics_2D.sort_values('Slice_Position')
    
    return qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D



def generate_statistical_tables(classe, qc_metrics, gt_metrics, monitorings, save_folder, suffix, gt):
    """
    Generates statistical comparison tables for each axis of analysis (monitoring parameters).
    Compares QC to GT and adds asterisks for significant differences based on the Mann-Whitney test.
    Adds new fairness metrics: standard deviation (SD), skewed error ratio (SER), and Kolmogorov-Smirnov test for bias detection.
    Saves tables as CSV files and combines them into a single image.

    Parameters:
    - qc_metrics: DataFrame containing QC metrics.
    - gt_metrics: DataFrame containing ground truth metrics (metrics_3D).
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the tables will be saved.

    Returns:
    - None (tables are saved as CSV files and as a combined image).
    """
    
   
    tables = []
    
    # Create a figure for the tables
    num_tables = len(monitorings)
    fig, axs = plt.subplots(num_tables, 1, figsize=(10, 2 * num_tables), constrained_layout=True)

    if num_tables == 1:
        axs = [axs]  # Ensure axs is always iterable

    for i, monitor in enumerate(monitorings):

        table = pd.DataFrame(columns=natsorted(qc_metrics[monitor].dropna().unique()), 
                             index=['QC', 'GT', 'SD(QC)', 'SD(GT)', 'SER(QC)', 'SER(GT)', 'KS-QC p-value', 'KS-GT p-value'])
        
        group_dsc_means_qc = []
        if gt:
            group_dsc_means_gt = []

        for group in natsorted(qc_metrics[monitor].dropna().unique()):
            # Filter the data for the specific group
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            if gt:
                gt_group = gt_metrics[gt_metrics[monitor] == group]

            # Calculate mean and std for DSC Myo
            #qc_mean = (np.abs(qc_group[classe].values - gt_group[classe].values)).mean()
            #qc_std = (np.abs(qc_group[classe].values - gt_group[classe].values)).std()
            qc_mean = qc_group[classe].mean()
            qc_std = qc_group[classe].std()
            if gt:
                 gt_mean = gt_group[classe].mean()
                 gt_std = gt_group[classe].std()

            group_dsc_means_qc.append(qc_mean)

            if gt:
                group_dsc_means_gt.append(gt_mean)

            # Perform the Mann-Whitney test between QC and GT for this group
            if gt:
                if len(qc_group[classe]) > 0 and len(gt_group[classe]) > 0:
                    stat, p_value = mannwhitneyu(qc_group[classe], gt_group[classe], alternative='two-sided')
            else:
                p_value = 1.0  # If there is no data, set p_value to 1 (no significance)

            # If p_value is below 0.05, add an asterisk
            if p_value < 0.001:
                significant = "**"
            elif p_value < 0.05:
                significant = "*"
            else:
                significant = ""

            # Add the mean ± std to the table with/without asterisk for QC and GT
            table.at['QC', group] = f"{qc_mean:.3f} ± {qc_std:.3f}{significant}"
            if gt:
                table.at['GT', group] = f"{gt_mean:.3f} ± {gt_std:.3f}"
        
        # Compute SD for QC and GT (Standard deviation of the group means)
        sd_qc = np.std(group_dsc_means_qc)
        if gt:
            sd_gt = np.std(group_dsc_means_gt)

        # Add SD values to the table
        table.loc['SD(QC)'] = [f"{sd_qc:.3f}" if not np.isnan(sd_qc) else "N/A"] * len(table.columns)
        if gt:
            table.loc['SD(GT)'] = [f"{sd_gt:.3f}" if not np.isnan(sd_gt) else "N/A"] * len(table.columns)

        # Compute SER (Skewed Error Ratio) for QC and GT
        if len(group_dsc_means_qc) > 0:
            max_error_qc = max(1 - np.array(group_dsc_means_qc))
            min_error_qc = min(1 - np.array(group_dsc_means_qc))
            ser_qc = max_error_qc / min_error_qc if min_error_qc > 0 else float('inf')  # Avoid division by zero
        else:
            ser_qc = float('inf')
        
        if gt:
            if len(group_dsc_means_gt) > 0:
                max_error_gt = max(1 - np.array(group_dsc_means_gt))
                min_error_gt = min(1 - np.array(group_dsc_means_gt))
                ser_gt = max_error_gt / min_error_gt if min_error_gt > 0 else float('inf')
            else:
                ser_gt = float('inf')

        # Add SER values to the table
        table.loc['SER(QC)'] = [f"{ser_qc:.3f}" if not np.isnan(ser_qc) and ser_qc != float('inf') else "N/A"] * len(table.columns)
        if gt:
            table.loc['SER(GT)'] = [f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"] * len(table.columns)

        # Bias detection via Kolmogorov-Smirnov test (KS test)
        # Identify the reference group with the highest mean DSC for QC and GT
        best_group_qc = qc_metrics.groupby(monitor)[classe].median().idxmax()

        if gt:
            best_group_gt = gt_metrics.groupby(monitor)[classe].median().idxmax()

        # Perform KS test for each group against the reference group
        for group in natsorted(qc_metrics[monitor].dropna().unique()):
            
            # KS test for QC
            ref_qc_group = qc_metrics[qc_metrics[monitor] == best_group_qc][classe]
            current_qc_group = qc_metrics[qc_metrics[monitor] == group][classe]

            if len(ref_qc_group) > 0 and len(current_qc_group) > 0:
                
                ks_stat_qc, p_value_qc = ks_2samp(ref_qc_group, current_qc_group)
            else:
                p_value_qc = 1.0  # If no data, set p-value to 1

            # KS test for GT
            if gt:
                ref_gt_group = gt_metrics[gt_metrics[monitor] == best_group_gt][classe]
                current_gt_group = gt_metrics[gt_metrics[monitor] == group][classe]
                if len(ref_gt_group) > 0 and len(current_gt_group) > 0:
                    ks_stat_gt, p_value_gt = ks_2samp(ref_gt_group, current_gt_group)
            
                else:
                    p_value_gt = 1.0

            # Add KS test p-values to the table
           # table.at['KS-QC p-value', group] = f"{p_value_qc:.3f}"
           # table.at['KS-GT p-value', group] = f"{p_value_gt:.3f}"
            table.at['KS-QC p-value', group] = f"{p_value_qc:.2e}"
            if gt:
                table.at['KS-GT p-value', group] = f"{p_value_gt:.2e}"
        
       
        tables.append(table)

        # Add table to the plot
        axs[i].axis('off')
        table_plot = axs[i].table(cellText=table.values,
                                 rowLabels=table.index,
                                 colLabels=table.columns,
                                 cellLoc='center',
                                 loc='center')
        table_plot.auto_set_font_size(False)
        table_plot.set_fontsize(8)  # Smaller font size for compactness
        table_plot.auto_set_column_width([i for i in range(len(table.columns))])
    
    tables = pd.concat(tables, axis=0)
    tables.to_csv(os.path.join(save_folder, suffix + ".csv"))

    # Adjust layout to reduce space
    plt.tight_layout()
    
    # Save the figure with all tables
    image_path = os.path.join(save_folder, suffix + ".png")
    plt.savefig(image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    return tables





def stratify_and_plot(classe, dataframe, stratify_column, title, title_prefix, keep_groups=None, keep_classes=None, save_path="boxplot.png", font_size=14):
    
    print(stratify_column)
    if 'DSC' in classe:
        Range = [0, 1]
    else:
        Range = [0, 0.7]
    # Mapping for renaming the classes on the x-axis
    class_rename_map = {
        classe: '',
        classe + ' 2': ''
        #classe: 'Model B from Exp. 1',
        #classe + ' 2': 'Trained on 20 EMIDEC'
    }
    
    # Filtrer les valeurs manquantes dans la colonne de stratification
    dataframe = dataframe.dropna(subset=[stratify_column])

    # Filter groups and classes if necessary
    if keep_groups:
        dataframe = dataframe[dataframe[stratify_column].isin(keep_groups)]
    #if keep_classes:
    #    class_columns = ['DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP', 'DSC Cav+']
    #    dataframe = dataframe.drop(columns=[col for col in class_columns if col not in keep_classes])

    dataframe = dataframe[dataframe[stratify_column] != '']
    dataframe = dataframe.reindex(index=order_by_index(dataframe.index, index_natsorted(dataframe[stratify_column])))
    # Melt the dataframe to plot dice scores per class
    melted_df = dataframe.melt(id_vars=[stratify_column], 
                               value_vars=keep_classes,
                               var_name='Class', 
                               value_name='Dice Score')

    # Apply renaming of the classes on the x-axis
    melted_df['Class'] = melted_df['Class'].replace(class_rename_map)
    
    
    # Handle the color gradient for 'Slice_Position'
    if stratify_column == 'Slice_Position':
        color_scale = px.colors.sequential.Viridis  # Choose a gradient color scale, like Viridis
        
        # Generate the boxplot with the 'boxpoints' argument set to 'false' to remove outliers
        fig = px.box(melted_df, x='Class', y='Dice Score', color=stratify_column,
                     title=f'{title}', range_y=Range,
                     color_discrete_sequence=color_scale, points=False)  # Disable outliers
        
        newnames = {'1':'Basal', '2': '', '3': '', '4': '', '5': 'Middle','6': '','7': '','8': '', '9': 'Apex'}
        fig.for_each_trace(lambda t: t.update(name = newnames[t.name],
                                      legendgroup = newnames[t.name],
                                      hovertemplate = t.hovertemplate.replace(t.name, newnames[t.name])
                                     )
                  )

    else:
        
        fig = px.box(melted_df, x='Class', y='Dice Score', color=stratify_column, 
                     title=f'{title}', range_y=Range)

    # Update layout for font size and visibility
    fig.update_layout(legend_title_text=None, title_font_size=14)
    fig.update_layout(title={'font_size': font_size + 12},
                      xaxis_title={'font_size': font_size},
                      yaxis_title={'font_size': font_size},
                      legend_title={'font_size': font_size},
                      font=dict(size=font_size))
    
    stratify_column_formatted = stratify_column.replace('_', ' ')

    # Special title and y-axis for QC (Predicted Bias)
    if 'QC' in title_prefix:                  
        fig.update_layout(
            xaxis_title = '',
            yaxis_title='Predicted ' + classe,  # Title for y-axis in QC
            title={
                'text': f'<span style="font-size: 45px;"><b>{title}</b><br><span style="font-size: 35px;"></span>',
                'y': 0.9,  # Positionnement vertical du titre
                'x': 0.5,   # Positionnement horizontal du titre
                'xanchor': 'center',
                'yanchor': 'top'
            })
        
    # Special title and y-axis for GT (Real Bias)
    else:
        fig.update_layout(
            xaxis_title = '',
            yaxis_title='Real ' + classe,
            title={
                'text': '<b></b><br><span style="font-size: 35px;"></span>',
                'y': 0.9,  # Positionnement vertical du titre
                'x': 0.5,   # Positionnement horizontal du titre
                'xanchor': 'center',
                'yanchor': 'top'
            })

    fig.write_image(save_path, scale=5)
    #fig.show()

    return save_path

def generate_concatenated_plots(classe, qc_metrics, gt_metrics, monitorings, titles, keep_classes, suffix, save_folder, only_aphm=False, equalize_GT_QC=True, font_size=14):
    
    image_paths = []

    keep_path_groups = None#monitoring_parameters['keep_path_groups']
    
    
    for monitor, title in zip(monitorings, titles):

        dataframe_qc = qc_metrics.copy()
        dataframe_gt = gt_metrics.copy()
        
                
        if monitor == 'Pathological_Group':
            keep_groups = keep_path_groups
            if only_aphm:
                dataframe_qc = dataframe_qc[dataframe_qc['DS_Origin'] == 'APHM']
                dataframe_gt = dataframe_gt[dataframe_gt['DS_Origin'] == 'APHM']
        else:
            keep_groups = None

        # Generate QC plot with 'QC' label in title
        save_path_qc = os.path.join(save_folder, f'{monitor}_QC_' + suffix + '.png')
        image_path_qc = stratify_and_plot(classe, dataframe_qc, monitor, title, title_prefix='QC', keep_groups=keep_groups, keep_classes=keep_classes, save_path=save_path_qc, font_size=font_size)
        image_paths.append(save_path_qc)

        # Generate GT plot with 'GT' label in title
        if equalize_GT_QC:
            save_path_gt = os.path.join(save_folder, f'{monitor}_GT_' + suffix + '.png')
            image_path_gt = stratify_and_plot(classe, dataframe_gt, monitor, title, title_prefix='GT', keep_groups=keep_groups, keep_classes=keep_classes, save_path=save_path_gt, font_size=font_size)
            image_paths.append(save_path_gt)

    # Dynamic concatenation of images
    images = [Image.open(x) for x in image_paths]
    widths, heights = zip(*(i.size for i in images))

    # Determine grid dimensions based on number of images
    columns = min(4, len(images) // 2)  # Up to 4 columns, but no more than the number of images
    rows = len(images) // columns  # Calculate the number of rows needed
    if rows*columns < len(images):
        rows += 2
        
    max_width = max(widths)
    max_height = max(heights)

    # Create a blank image with the size of the grid
    total_width = columns * max_width
    total_height = rows * max_height
    concatenated_image = Image.new('RGB', (total_width, total_height), "white")

    draw = ImageDraw.Draw(concatenated_image)

    for idx, img in enumerate(images):

        monitor_index = idx // 2  # QC and GT are paired
        x_offset = (monitor_index % columns) * max_width
        y_offset = (monitor_index // columns) * 2 * max_height + (idx % 2) * max_height
        concatenated_image.paste(img, (x_offset, y_offset))
        
        # Draw grid lines (both horizontal and vertical)
       # if idx % 4 > 0:
       #     draw.line([(x_offset, 0), (x_offset, total_height)], fill="black", width=5)

    # Save the final concatenated image
    final_save_path = os.path.join(save_folder, 'concatenated_plots_' + suffix + '.png')
    concatenated_image.save(final_save_path)

    # Optionally, remove the temporary images
   # for image_path in image_paths:
   #     os.remove(image_path)

    return final_save_path

def bias_analysis(bias_dict, axis, path_save):

    plot_bias_radar_by_quadrant(bias_dict, "Detection of Bias", path_save)
    
    return sd, mean


from matplotlib.offsetbox import TextArea, AnnotationBbox, VPacker
import re

def plot_bias_radar_by_quadrant(
    bias_dict,
    dataset,
    path_save=None
):
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Helvetica Neue", "Times New Roman", "DejaVu Serif"],
        "axes.unicode_minus": False,
    })

    vars_list = list(bias_dict.keys())
    theta_range = np.linspace(0, 360, len(vars_list) + 1)[:-1]
    # Attribuer manuellement les angles à chaque variable
    angle_map = {}
    labels = []
    angles_deg = []
    

    for var, angle_deg in zip(vars_list, theta_range):

        angle_rad = np.deg2rad(angle_deg)
        angle_map[var] = angle_rad
        # Ajout des groupes favorisés/défavorisés dans le label
        labels.append(f"{var}\n{res1[var]}\n{res2[var]}")
        angles_deg.append(angle_deg)

    # Compléter pour boucler le radar
    labels += [labels[0]]
    angles = [angle_map[lbl.split('\n')[0]] for lbl in labels[:-1]] + [angle_map[labels[0].split('\n')[0]]]

    # Spécificités min/max
    min_specs = [bias_dict[lbl.split('\n')[0]]["GT"] for lbl in labels[:-1]] + [bias_dict[labels[0].split('\n')[0]]["GT"]]
    max_specs = [bias_dict[lbl.split('\n')[0]]["QC"] for lbl in labels[:-1]] + [bias_dict[labels[0].split('\n')[0]]["QC"]]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8])
    ax.set_yticklabels(['2', '4', '6', '8'], color='gray', size=15)

    # 1. Ajout des axes verticaux et horizontaux
    ax.vlines(angles, 0, 10, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.hlines([2, 4, 6, 8, 10], 0, 2*np.pi, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    # Tracer les courbes
    ax.plot(angles, max_specs, color='teal', linewidth=2, label='Favored Group', alpha=0.5)
    ax.plot(angles, min_specs, color='crimson', linewidth=2, label='Unfavored Group', alpha=0.5)
    ax.fill(angles, max_specs, color='teal', alpha=0.1)
    ax.fill(angles, min_specs, color='crimson', alpha=0.1)

    # Tracer l'axe vertical complet (0° et 180°)
    ax.plot([0, 0], [0, 1.1], color='black', linewidth=1.5)       # Haut (0°)
    ax.plot([np.pi, np.pi], [0, 1.1], color='black', linewidth=1.5)  # Bas (180°)

    # Tracer l'axe horizontal complet (90° et 270°)
    ax.plot([np.pi/2, np.pi/2], [0, 1.1], color='black', linewidth=1.5)  # Gauche (90°)
    ax.plot([3*np.pi/2, 3*np.pi/2], [0, 1.1], color='black', linewidth=1.5)  # Droite (270°)
    # # 1. Étiquettes avec groupes inférieurs/supérieurs intégrés
    # ax.set_xticks(angles[:-1])
    # ax.set_xticklabels(labels[:-1], size=12)
    
    # # Couleurs personnalisées pour les parties des labels
    # for label in ax.get_xticklabels():
    #     text = label.get_text()
    #     parts = text.split('\n')
    #     #label.set_text(parts[0])  # Garder seulement le nom du facteur
    #     # Vous pourriez ajouter ici une logique pour colorer les parties si nécessaire
    #     print(label, parts)
   
    ax.set_xticks([])
    # Ajout des étiquettes enrichies
    font_size=24
    for theta, label in zip(angles[:-1], labels[:-1]):
        parts = label.split('\n')
        if len(parts) == 3:
            txt1 = TextArea(parts[0], textprops=dict(size=font_size, weight='bold'))
            txt2 = TextArea(parts[1], textprops=dict(size=font_size-4, color='teal'))     # Favored group
            txt3 = TextArea(parts[2], textprops=dict(size=font_size-4, color='crimson'))  # Unfavored group

            vpack = VPacker(children=[txt1], align="center", pad=0, sep=1)
            ab = AnnotationBbox(
                vpack,
                (theta, 1),  # angle en rad, rayon
                frameon=False,
                box_alignment=(0.5, 0.5)
            )
            ax.add_artist(ab)

    plt.subplots_adjust(left=0.25, right=0.75, top=0.85, bottom=0.15)
    ax.set_title(f'{dataset}', fontsize=28, pad=30)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -.25), fontsize=18)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    if path_save:
        print("here")
        save_path = os.path.join(path_save, f'bias_quadrant_radar_{model}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[Info] Radar plot sauvegardé : {save_path}")
    plt.close()