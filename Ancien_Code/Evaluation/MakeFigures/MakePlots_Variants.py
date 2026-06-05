import os
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.table as tbl
from scipy.stats import mannwhitneyu
from PIL import Image, ImageDraw, ImageFont

from scipy.stats import ks_2samp

# Sans détail pour deux tableaux

def generate_combined_statistical_table_separate_rows(level, classe, qc_metrics, gt_metrics, monitoring_parameters, save_folder):
    """
    Generates a combined statistical comparison table for all monitoring parameters with separate rows for QC and GT.
    Computes overall mean of group means (with standard deviation) for QC and GT metrics.
    Adds a blank row between different monitoring attributes.
    Saves the table as a CSV file and as a single image.

    Parameters:
    - qc_metrics: DataFrame containing QC metrics.
    - gt_metrics: DataFrame containing ground truth metrics (metrics_3D).
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the table will be saved.

    Returns:
    - None (table is saved as a CSV file and as a combined image).
    """
    
    monitorings = monitoring_parameters['monitoring']
    combined_table = pd.DataFrame(columns=['Attribute', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])

    for monitor in monitorings:
        # Temporary lists to store group means and standard deviations
        group_dsc_means_qc = []
        group_dsc_means_gt = []
        group_dsc_stds_qc = []
        group_dsc_stds_gt = []

        for group in qc_metrics[monitor].dropna().unique():
            # Filter the data for the specific group
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            gt_group = gt_metrics[gt_metrics[monitor] == group]

            # Calculate mean and std for DSC Myo
            qc_mean = qc_group[classe].median()
            qc_std = qc_group[classe].std()
            gt_mean = gt_group[classe].median()
            gt_std = gt_group[classe].std()

            group_dsc_means_qc.append(qc_mean)
            group_dsc_means_gt.append(gt_mean)
            group_dsc_stds_qc.append(qc_std)
            group_dsc_stds_gt.append(gt_std)

        # Calculate global mean and std of means for QC and GT
        mean_of_means_qc = np.mean(group_dsc_means_qc)
        mean_of_means_gt = np.mean(group_dsc_means_gt)
        sd_of_means_qc = np.std(group_dsc_means_qc)
        sd_of_means_gt = np.std(group_dsc_means_gt)
        
        # Compute SD of the SDs for QC and GT (SD of the group standard deviations)
        mean_of_sd_qc = np.mean(group_dsc_stds_qc)
        mean_of_sd_gt = np.mean(group_dsc_stds_gt)
        sd_sd_qc = np.std(group_dsc_stds_qc)
        sd_sd_gt = np.std(group_dsc_stds_gt)

        # Compute SER (Skewed Error Ratio) for QC and GT
        if len(group_dsc_means_qc) > 0:
            max_error_qc = max(1 - np.array(group_dsc_means_qc))
            min_error_qc = min(1 - np.array(group_dsc_means_qc))
            ser_qc = max_error_qc / min_error_qc if min_error_qc > 0 else float('inf')  # Avoid division by zero
        else:
            ser_qc = float('inf')

        if len(group_dsc_means_gt) > 0:
            max_error_gt = max(1 - np.array(group_dsc_means_gt))
            min_error_gt = min(1 - np.array(group_dsc_means_gt))
            ser_gt = max_error_gt / min_error_gt if min_error_gt > 0 else float('inf')
        else:
            ser_gt = float('inf')

        # Populate the table with global statistics for the current monitoring parameter
        # First, add QC row
        combined_table = combined_table.append({
            'Attribute': monitor,
            'Metric Type': 'QC',
            'Mean of Means': f"{mean_of_means_qc:.3f}",
            'SD of Means': f"{sd_of_means_qc:.3f}",
            'Mean of SDs': f"{mean_of_sd_qc:.3f}",
            'SD of SDs': f"{sd_sd_qc:.3f}",
            'SER': f"{ser_qc:.3f}" if not np.isnan(ser_qc) and ser_qc != float('inf') else "N/A"
        }, ignore_index=True)

        # Then, add GT row
        combined_table = combined_table.append({
            'Attribute': monitor,
            'Metric Type': 'GT',
            'Mean of Means': f"{mean_of_means_gt:.3f}",
            'SD of Means': f"{sd_of_means_gt:.3f}",
            'Mean of SDs': f"{mean_of_sd_gt:.3f}",
            'SD of SDs': f"{sd_sd_gt:.3f}",
            'SER': f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"
        }, ignore_index=True)

        # Add a blank row to separate attributes
        combined_table = combined_table.append({
            'Attribute': '',
            'Metric Type': '',
            'Mean of Means': '',
            'SD of Means': '',
            'Mean of SDs': '',
            'SD of SDs': '',
            'SER': ''
        }, ignore_index=True)

    # Save the combined table as a CSV file
    combined_table_path = os.path.join(save_folder, f"{level}_combined_stat_table_separate_rows.csv")
    combined_table.to_csv(combined_table_path, index=False)

    # Create a plot for the combined table
    fig, ax = plt.subplots(figsize=(12, len(combined_table) * 0.4 + 1))  # Adjust the height based on number of rows
    ax.axis('off')
    table_plot = ax.table(cellText=combined_table.values,
                          colLabels=combined_table.columns,
                          cellLoc='center',
                          loc='center')

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(10)  # Adjust font size for better visibility
    table_plot.auto_set_column_width([i for i in range(len(combined_table.columns))])

    # Save the figure with the combined table
    combined_image_path = os.path.join(save_folder, f"{level}_combined_statistical_table_separate_rows.png")
    plt.savefig(combined_image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    return combined_table


# MAE Avec détail pour un tableau

def generate_statistical_tables(level, classe, qc_metrics, gt_metrics, monitoring_parameters, save_folder):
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
    
    monitorings = monitoring_parameters['monitoring']
    tables = {}
    
    # Create a figure for the tables
    num_tables = len(monitorings)
    fig, axs = plt.subplots(num_tables, 1, figsize=(10, 2 * num_tables), constrained_layout=True)

    if num_tables == 1:
        axs = [axs]  # Ensure axs is always iterable

    for i, monitor in enumerate(monitorings):
        table = pd.DataFrame(columns=qc_metrics[monitor].dropna().unique(), 
                             index=['QC', 'GT', 'SD(QC)', 'SD(GT)', 'SER(QC)', 'SER(GT)', 'KS-QC p-value', 'KS-GT p-value'])
        
        group_dsc_means_qc = []
        group_dsc_means_gt = []

        for group in qc_metrics[monitor].dropna().unique():
            # Filter the data for the specific group
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            gt_group = gt_metrics[gt_metrics[monitor] == group]

            # Calculate mean and std for DSC Myo
            #qc_mean = (np.abs(qc_group[classe].values - gt_group[classe].values)).mean()
            #qc_std = (np.abs(qc_group[classe].values - gt_group[classe].values)).std()
            qc_mean = qc_group[classe].mean()
            qc_std = qc_group[classe].std()
            gt_mean = gt_group[classe].mean()
            gt_std = gt_group[classe].std()

            group_dsc_means_qc.append(qc_mean)
            group_dsc_means_gt.append(gt_mean)

            # Perform the Mann-Whitney test between QC and GT for this group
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
            table.at['GT', group] = f"{gt_mean:.3f} ± {gt_std:.3f}"
        
        # Compute SD for QC and GT (Standard deviation of the group means)
        sd_qc = np.std(group_dsc_means_qc)
        sd_gt = np.std(group_dsc_means_gt)

        # Add SD values to the table
        table.loc['SD(QC)'] = [f"{sd_qc:.3f}" if not np.isnan(sd_qc) else "N/A"] * len(table.columns)
        table.loc['SD(GT)'] = [f"{sd_gt:.3f}" if not np.isnan(sd_gt) else "N/A"] * len(table.columns)

        # Compute SER (Skewed Error Ratio) for QC and GT
        if len(group_dsc_means_qc) > 0:
            max_error_qc = max(1 - np.array(group_dsc_means_qc))
            min_error_qc = min(1 - np.array(group_dsc_means_qc))
            ser_qc = max_error_qc / min_error_qc if min_error_qc > 0 else float('inf')  # Avoid division by zero
        else:
            ser_qc = float('inf')

        if len(group_dsc_means_gt) > 0:
            max_error_gt = max(1 - np.array(group_dsc_means_gt))
            min_error_gt = min(1 - np.array(group_dsc_means_gt))
            ser_gt = max_error_gt / min_error_gt if min_error_gt > 0 else float('inf')
        else:
            ser_gt = float('inf')

        # Add SER values to the table
        table.loc['SER(QC)'] = [f"{ser_qc:.3f}" if not np.isnan(ser_qc) and ser_qc != float('inf') else "N/A"] * len(table.columns)
        table.loc['SER(GT)'] = [f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"] * len(table.columns)

        # Bias detection via Kolmogorov-Smirnov test (KS test)
        # Identify the reference group with the highest mean DSC for QC and GT
        best_group_qc = qc_metrics.groupby(monitor)[classe].median().idxmax()
        best_group_gt = gt_metrics.groupby(monitor)[classe].median().idxmax()

        # Perform KS test for each group against the reference group
        for group in qc_metrics[monitor].dropna().unique():
            
            # KS test for QC
            ref_qc_group = qc_metrics[qc_metrics[monitor] == best_group_qc][classe]
            current_qc_group = qc_metrics[qc_metrics[monitor] == group][classe]

            if len(ref_qc_group) > 0 and len(current_qc_group) > 0:
                
                ks_stat_qc, p_value_qc = ks_2samp(ref_qc_group, current_qc_group)
                print(p_value_qc, group, ref_qc_group.mean(), current_qc_group.mean())
            else:
                p_value_qc = 1.0  # If no data, set p-value to 1

            # KS test for GT
            ref_gt_group = gt_metrics[gt_metrics[monitor] == best_group_gt][classe]
            current_gt_group = gt_metrics[gt_metrics[monitor] == group][classe]
            if len(ref_gt_group) > 0 and len(current_gt_group) > 0:
                ks_stat_gt, p_value_gt = ks_2samp(ref_gt_group, current_gt_group)
                print(p_value_gt, group, ref_gt_group.mean(), current_gt_group.mean())
            else:
                p_value_gt = 1.0

            # Add KS test p-values to the table
           # table.at['KS-QC p-value', group] = f"{p_value_qc:.3f}"
           # table.at['KS-GT p-value', group] = f"{p_value_gt:.3f}"
            table.at['KS-QC p-value', group] = f"{p_value_qc:.2e}"
            table.at['KS-GT p-value', group] = f"{p_value_gt:.2e}"
        
        # Save each table as a CSV file
        table_path = os.path.join(save_folder, f"stat_table_{monitor}.csv")
        table.to_csv(table_path)
        tables[monitor] = table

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

    # Adjust layout to reduce space
    plt.tight_layout()
    
    # Save the figure with all tables
    image_path = os.path.join(save_folder, level + "_statistical_tables_combined.png")
    plt.savefig(image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    return tables


# MVSF Avec détail pour un tableau

def generate_statistical_tables(level, classe, qc_metrics, gt_metrics, monitoring_parameters, save_folder):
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
    
    monitorings = monitoring_parameters['monitoring']
    tables = {}
    
    # Create a figure for the tables
    num_tables = len(monitorings)
    fig, axs = plt.subplots(num_tables, 1, figsize=(10, 2 * num_tables), constrained_layout=True)

    if num_tables == 1:
        axs = [axs]  # Ensure axs is always iterable

    for i, monitor in enumerate(monitorings):
        table = pd.DataFrame(columns=qc_metrics[monitor].dropna().unique(), 
                             index=['QC', 'GT', 'SD(QC)', 'SD(GT)', 'SER(QC)', 'SER(GT)', 'KS-QC p-value', 'KS-GT p-value'])
        
        group_MVSF_means_qc = []
        group_MVSF_means_gt = []

        for group in qc_metrics[monitor].dropna().unique():
            # Filter the data for the specific group
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            gt_group = gt_metrics[gt_metrics[monitor] == group]

            # Calculate mean and std for MVSF Myo
            #qc_mean = (np.abs(qc_group[classe] - gt_group[classe])).mean()
            #qc_std = (np.abs(qc_group[classe] - gt_group[classe])).std()
            qc_mean = qc_group[classe].median()
            qc_std = qc_group[classe].std()
            gt_mean = gt_group[classe].median()
            gt_std = gt_group[classe].std()

            group_MVSF_means_qc.append(qc_mean)
            group_MVSF_means_gt.append(gt_mean)

            # Perform the Mann-Whitney test between QC and GT for this group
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
            table.at['GT', group] = f"{gt_mean:.3f} ± {gt_std:.3f}"
        
        # Compute SD for QC and GT (Standard deviation of the group means)
        sd_qc = np.std(group_MVSF_means_qc)
        sd_gt = np.std(group_MVSF_means_gt)

        # Add SD values to the table
        table.loc['SD(QC)'] = [f"{sd_qc:.3f}" if not np.isnan(sd_qc) else "N/A"] * len(table.columns)
        table.loc['SD(GT)'] = [f"{sd_gt:.3f}" if not np.isnan(sd_gt) else "N/A"] * len(table.columns)

        # Compute SER (Skewed Error Ratio) for QC and GT
        if len(group_MVSF_means_qc) > 0:
            max_error_qc = max(1 - np.array(group_MVSF_means_qc))
            min_error_qc = min(1 - np.array(group_MVSF_means_qc))
            ser_qc = max_error_qc / min_error_qc if min_error_qc > 0 else float('inf')  # Avoid division by zero
        else:
            ser_qc = float('inf')

        if len(group_MVSF_means_gt) > 0:
            max_error_gt = max(1 - np.array(group_MVSF_means_gt))
            min_error_gt = min(1 - np.array(group_MVSF_means_gt))
            ser_gt = max_error_gt / min_error_gt if min_error_gt > 0 else float('inf')
        else:
            ser_gt = float('inf')

        # Add SER values to the table
        table.loc['SER(QC)'] = [f"{ser_qc:.3f}" if not np.isnan(ser_qc) and ser_qc != float('inf') else "N/A"] * len(table.columns)
        table.loc['SER(GT)'] = [f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"] * len(table.columns)

        # Bias detection via Kolmogorov-Smirnov test (KS test)
        # Identify the reference group with the highest mean MVSF for QC and GT
        best_group_qc = qc_metrics.groupby(monitor)[classe].median().idxmax()
        best_group_gt = gt_metrics.groupby(monitor)[classe].median().idxmax()

        # Perform KS test for each group against the reference group
        for group in qc_metrics[monitor].dropna().unique():
            
            # KS test for QC
            ref_qc_group = qc_metrics[qc_metrics[monitor] == best_group_qc][classe]
            current_qc_group = qc_metrics[qc_metrics[monitor] == group][classe]

            if len(ref_qc_group) > 0 and len(current_qc_group) > 0:
                
                ks_stat_qc, p_value_qc = ks_2samp(ref_qc_group, current_qc_group)
                print(p_value_qc, group, ref_qc_group.mean(), current_qc_group.mean())
            else:
                p_value_qc = 1.0  # If no data, set p-value to 1

            # KS test for GT
            ref_gt_group = gt_metrics[gt_metrics[monitor] == best_group_gt][classe]
            current_gt_group = gt_metrics[gt_metrics[monitor] == group][classe]
            if len(ref_gt_group) > 0 and len(current_gt_group) > 0:
                ks_stat_gt, p_value_gt = ks_2samp(ref_gt_group, current_gt_group)
                print(p_value_gt, group, ref_gt_group.mean(), current_gt_group.mean())
            else:
                p_value_gt = 1.0

            # Add KS test p-values to the table
           # table.at['KS-QC p-value', group] = f"{p_value_qc:.3f}"
           # table.at['KS-GT p-value', group] = f"{p_value_gt:.3f}"
            table.at['KS-QC p-value', group] = f"{p_value_qc:.2e}"
            table.at['KS-GT p-value', group] = f"{p_value_gt:.2e}"
        
        # Save each table as a CSV file
        table_path = os.path.join(save_folder, f"stat_table_{monitor}.csv")
        table.to_csv(table_path)
        tables[monitor] = table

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

    # Adjust layout to reduce space
    plt.tight_layout()
    
    # Save the figure with all tables
    image_path = os.path.join(save_folder, level + "_statistical_tables_combined.png")
    plt.savefig(image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    return tables

import os
import pandas as pd
import numpy as np

def generate_combined_statistical_table_side_by_side(level, classe, qc_metrics_1, gt_metrics_1, qc_metrics_2, gt_metrics_2, monitoring_parameters, save_folder):
    """
    Generates two combined statistical comparison tables for two models (Model 1 and Model 2) and displays them side by side.
    Computes overall mean of group means (with standard deviation) for QC and GT metrics for both models.
    Adds a blank row between different monitoring attributes.
    Saves the combined table as a CSV file and returns a LaTeX representation of the table.

    Parameters:
    - qc_metrics_1: DataFrame containing QC metrics for Model 1.
    - gt_metrics_1: DataFrame containing ground truth metrics for Model 1.
    - qc_metrics_2: DataFrame containing QC metrics for Model 2.
    - gt_metrics_2: DataFrame containing ground truth metrics for Model 2.
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the table will be saved.

    Returns:
    - LaTeX representation of the table.
    """
    
    monitorings = monitoring_parameters['monitoring']
    combined_table = pd.DataFrame(columns=['Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])

    def process_model(metrics, model_name, metric_type):
        model_table = pd.DataFrame(columns=['Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])
        
        for monitor in monitorings:
            group_dsc_means = []
            group_dsc_stds = []

            for group in metrics[monitor].dropna().unique():
                # Filter the data for the specific group
                group_data = metrics[metrics[monitor] == group] 

                # Calculate mean and std for DSC Myo
                mean_val = group_data[classe].median()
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
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': metric_type,
                'Mean of Means': f"{mean_of_means:.3f}",
                'SD of Means': f"{sd_of_means:.3f}",
                'Mean of SDs': f"{mean_of_sd:.3f}",
                'SD of SDs': f"{sd_sd:.3f}",
                'SER': f"{ser:.3f}" if not np.isnan(ser) and ser != float('inf') else "N/A"
            }, ignore_index=True)

            # Add a blank row to separate attributes
            model_table = model_table.append({
                'Attribute': '',
                'Model': '',
                'Metric Type': '',
                'Mean of Means': '',
                'SD of Means': '',
                'Mean of SDs': '',
                'SD of SDs': '',
                'SER': ''
            }, ignore_index=True)

        return model_table

    # Process QC and GT metrics separately for each model
    qc_table_1 = process_model(qc_metrics_1, "Model 1", "QC")
    gt_table_1 = process_model(gt_metrics_1, "Model 1", "GT")
    qc_table_2 = process_model(qc_metrics_2, "Model 2", "QC")
    gt_table_2 = process_model(gt_metrics_2, "Model 2", "GT")

    # Combine QC and GT tables for each model
    table_1 = pd.concat([qc_table_1, gt_table_1], axis=0).reset_index(drop=True)
    table_2 = pd.concat([qc_table_2, gt_table_2], axis=0).reset_index(drop=True)

    # Combine the tables side by side
    combined_table = pd.concat([table_1, table_2], axis=1, keys=['Model 1', 'Model 2'])

    # Save the combined table as a CSV file
    combined_table_path = os.path.join(save_folder, f"{level}_combined_stat_table_side_by_side.csv")
    combined_table.to_csv(combined_table_path, index=False)

    return combined_table

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Sans détail, un couple de tableaux pour voir évolution
def generate_combined_statistical_table_side_by_side(level, classe, qc_metrics_1, gt_metrics_1, qc_metrics_2, gt_metrics_2, monitoring_parameters, save_folder):
    """
    Generates two combined statistical comparison tables for two models (Model 1 and Model 2) and displays them side by side.
    Computes overall mean of group means (with standard deviation) for QC and GT metrics for both models.
    Adds a blank row between different monitoring attributes.
    Saves the combined table as a CSV file and returns a LaTeX representation of the table.

    Parameters:
    - qc_metrics_1: DataFrame containing QC metrics for Model 1.
    - gt_metrics_1: DataFrame containing ground truth metrics for Model 1.
    - qc_metrics_2: DataFrame containing QC metrics for Model 2.
    - gt_metrics_2: DataFrame containing ground truth metrics for Model 2.
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the table will be saved.

    Returns:
    - LaTeX representation of the table.
    """
    
    monitorings = monitoring_parameters['monitoring']
    combined_table = pd.DataFrame(columns=['Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])

    def process_model(qc_metrics, gt_metrics, model_name):
        model_table = pd.DataFrame(columns=['Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])
        
        for monitor in monitorings:
            group_dsc_means_qc = []
            group_dsc_means_gt = []
            group_dsc_stds_qc = []
            group_dsc_stds_gt = []

            for group in qc_metrics[monitor].dropna().unique():
                # Filter the data for the specific group
                qc_group = qc_metrics[qc_metrics[monitor] == group] 
                gt_group = gt_metrics[gt_metrics[monitor] == group] 
                # Calculate mean and std for DSC Myo
                qc_mean = qc_group[classe].median()
                qc_std = qc_group[classe].std()
                gt_mean = gt_group[classe].median()
                gt_std = gt_group[classe].std()

                group_dsc_means_qc.append(qc_mean)
                group_dsc_means_gt.append(gt_mean)
                group_dsc_stds_qc.append(qc_std)
                group_dsc_stds_gt.append(gt_std)

            # Calculate global mean and std of means for QC and GT
            mean_of_means_qc = np.mean(group_dsc_means_qc)
            mean_of_means_gt = np.mean(group_dsc_means_gt)
            sd_of_means_qc = np.std(group_dsc_means_qc)
            sd_of_means_gt = np.std(group_dsc_means_gt)
            
            # Compute SD of the SDs for QC and GT (SD of the group standard deviations)
            mean_of_sd_qc = np.mean(group_dsc_stds_qc)
            mean_of_sd_gt = np.mean(group_dsc_stds_gt)
            sd_sd_qc = np.std(group_dsc_stds_qc)
            sd_sd_gt = np.std(group_dsc_stds_gt)

            # Compute SER (Skewed Error Ratio) for QC and GT
            if len(group_dsc_means_qc) > 0:
                max_error_qc = max(1 - np.array(group_dsc_means_qc))
                min_error_qc = min(1 - np.array(group_dsc_means_qc))
                ser_qc = max_error_qc / min_error_qc if min_error_qc > 0 else float('inf')
            else:
                ser_qc = float('inf')

            if len(group_dsc_means_gt) > 0:
                max_error_gt = max(1 - np.array(group_dsc_means_gt))
                min_error_gt = min(1 - np.array(group_dsc_means_gt))
                ser_gt = max_error_gt / min_error_gt if min_error_gt > 0 else float('inf')
            else:
                ser_gt = float('inf')

            # Populate the table with global statistics for the current monitoring parameter
            # First, add QC row
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': 'QC',
                'Mean of Means': f"{mean_of_means_qc:.3f}",
                'SD of Means': f"{sd_of_means_qc:.3f}",
                'Mean of SDs': f"{mean_of_sd_qc:.3f}",
                'SD of SDs': f"{sd_sd_qc:.3f}",
                'SER': f"{ser_qc:.3f}" if not np.isnan(ser_qc) and ser_qc != float('inf') else "N/A"
            }, ignore_index=True)

            # Then, add GT row
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': 'GT',
                'Mean of Means': f"{mean_of_means_gt:.3f}",
                'SD of Means': f"{sd_of_means_gt:.3f}",
                'Mean of SDs': f"{mean_of_sd_gt:.3f}",
                'SD of SDs': f"{sd_sd_gt:.3f}",
                'SER': f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"
            }, ignore_index=True)

            # Add a blank row to separate attributes
            model_table = model_table.append({
                'Attribute': '',
                'Model': '',
                'Metric Type': '',
                'Mean of Means': '',
                'SD of Means': '',
                'Mean of SDs': '',
                'SD of SDs': '',
                'SER': ''
            }, ignore_index=True)

        return model_table

    # Process both models
    table_1 = process_model(qc_metrics_1, gt_metrics_1, "Model 1")
    table_2 = process_model(qc_metrics_2, gt_metrics_2, "Model 2")

    # Combine the tables side by side
    combined_table = pd.concat([table_1, table_2], axis=1, keys=['Model 1', 'Model 2'])

    # Save the combined table as a CSV file
    combined_table_path = os.path.join(save_folder, f"{level}_combined_stat_table_side_by_side.csv")
    combined_table.to_csv(combined_table_path, index=False)

    
    return combined_table

# Sans détail, deux couples de tableaux pour voir évolution

def generate_double_combined_statistical_table_side_by_side(level, classe, qc_metrics_1, qc_metrics_2_1, gt_metrics_1, qc_metrics_2, 
                                                     qc_metrics_2_2, gt_metrics_2, monitoring_parameters, save_folder):
    """
    Generates two combined statistical comparison tables for two models (Model 1 and Model 2) and displays them side by side.
    Computes overall mean of group means (with standard deviation) for QC and GT metrics for both models.
    Adds a blank row between different monitoring attributes.
    Saves the combined table as a CSV file and returns a LaTeX representation of the table.

    Parameters:
    - qc_metrics_1: DataFrame containing QC metrics for Model 1.
    - gt_metrics_1: DataFrame containing ground truth metrics for Model 1.
    - qc_metrics_2: DataFrame containing QC metrics for Model 2.
    - gt_metrics_2: DataFrame containing ground truth metrics for Model 2.
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the table will be saved.

    Returns:
    - LaTeX representation of the table.
    """
    
    monitorings = monitoring_parameters['monitoring']
    combined_table = pd.DataFrame(columns=['Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])

    def process_model(qc_metrics_1, qc_metrics_3, gt_metrics, model_name):
        """
        Process the metrics for a given model, including two QC metric series and GT metrics, and return the results in a DataFrame.
        """
        model_table = pd.DataFrame(columns=[
            'Attribute', 'Model', 'Metric Type', 'Mean of Means', 'SD of Means', 'Mean of SDs', 'SD of SDs', 'SER'])
        
        for monitor in monitorings:
            group_dsc_means_qc1 = []
            group_dsc_means_qc2 = []
            group_dsc_means_gt = []
            group_dsc_stds_qc1 = []
            group_dsc_stds_qc2 = []
            group_dsc_stds_gt = []

            for group in qc_metrics_1[monitor].dropna().unique():

                # Filter the data for the specific group in both QC1, QC2, and GT
                qc_group_1 = qc_metrics_1[qc_metrics_1[monitor] == group]
                qc_group_3 = qc_metrics_3[qc_metrics_3[monitor] == group]
                gt_group = gt_metrics[gt_metrics[monitor] == group]

                # Calculate mean and std for DSC Myo for QC1, QC2, and GT
                qc_mean_1 = qc_group_1[classe].median()
                qc_std_1 = qc_group_1[classe].std()
                qc_mean_3 = qc_group_3[classe].median()
                qc_std_3 = qc_group_3[classe].std()
                gt_mean = gt_group[classe].median()
                gt_std = gt_group[classe].std()

                group_dsc_means_qc1.append(qc_mean_1)
                group_dsc_means_qc2.append(qc_mean_3)
                group_dsc_means_gt.append(gt_mean)
                group_dsc_stds_qc1.append(qc_std_1)
                group_dsc_stds_qc2.append(qc_std_3)
                group_dsc_stds_gt.append(gt_std)

            # Calculate global mean and std of means for QC1, QC2, and GT
            mean_of_means_qc1 = np.mean(group_dsc_means_qc1)
            mean_of_means_qc2 = np.mean(group_dsc_means_qc2)
            mean_of_means_gt = np.mean(group_dsc_means_gt)
            sd_of_means_qc1 = np.std(group_dsc_means_qc1)
            sd_of_means_qc2 = np.std(group_dsc_means_qc2)
            sd_of_means_gt = np.std(group_dsc_means_gt)
            
            # Compute SD of the SDs for QC1, QC2, and GT (SD of the group standard deviations)
            mean_of_sd_qc1 = np.mean(group_dsc_stds_qc1)
            mean_of_sd_qc2 = np.mean(group_dsc_stds_qc2)
            mean_of_sd_gt = np.mean(group_dsc_stds_gt)
            sd_sd_qc1 = np.std(group_dsc_stds_qc1)
            sd_sd_qc2 = np.std(group_dsc_stds_qc2)
            sd_sd_gt = np.std(group_dsc_stds_gt)

            # Compute SER (Skewed Error Ratio) for QC1, QC2, and GT
            def compute_ser(group_means):
                if len(group_means) > 0:
                    max_error = max(1 - np.array(group_means))
                    min_error = min(1 - np.array(group_means))
                    return max_error / min_error if min_error > 0 else float('inf')
                return float('inf')

            ser_qc1 = compute_ser(group_dsc_means_qc1)
            ser_qc2 = compute_ser(group_dsc_means_qc2)
            ser_gt = compute_ser(group_dsc_means_gt)

            # Populate the table with global statistics for the current monitoring parameter
            # Add QC1 row
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': 'QC',
                'Mean of Means': f"{mean_of_means_qc1*100:.2f}",
                'SD of Means': f"{sd_of_means_qc1*100:.2f}",
                'Mean of SDs': f"{mean_of_sd_qc1*100:.2f}",
                'SD of SDs': f"{sd_sd_qc1*100:.2f}",
                'SER': f"{ser_qc1:.3f}" if not np.isnan(ser_qc1) and ser_qc1 != float('inf') else "N/A"
            }, ignore_index=True)

            # Add QC2 row
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': 'QC 2',
                'Mean of Means': f"{mean_of_means_qc2*100:.2f}",
                'SD of Means': f"{sd_of_means_qc2*100:.2f}",
                'Mean of SDs': f"{mean_of_sd_qc2*100:.2f}",
                'SD of SDs': f"{sd_sd_qc2*100:.2f}",
                'SER': f"{ser_qc2:.3f}" if not np.isnan(ser_qc2) and ser_qc2 != float('inf') else "N/A"
            }, ignore_index=True)

            # Add GT row
            model_table = model_table.append({
                'Attribute': monitor,
                'Model': model_name,
                'Metric Type': 'GT',
                'Mean of Means': f"{mean_of_means_gt*100:.2f}",
                'SD of Means': f"{sd_of_means_gt*100:.2f}",
                'Mean of SDs': f"{mean_of_sd_gt*100:.2f}",
                'SD of SDs': f"{sd_sd_gt*100:.2f}",
                'SER': f"{ser_gt:.3f}" if not np.isnan(ser_gt) and ser_gt != float('inf') else "N/A"
            }, ignore_index=True)

            # Add a blank row to separate attributes
            model_table = model_table.append({
                'Attribute': '',
                'Model': '',
                'Metric Type': '',
                'Mean of Means': '',
                'SD of Means': '',
                'Mean of SDs': '',
                'SD of SDs': '',
                'SER': ''
            }, ignore_index=True)

        return model_table

    # Process both models
    table_1 = process_model(qc_metrics_1, qc_metrics_2_1, gt_metrics_1, "Model 1")
    table_2 = process_model(qc_metrics_2, qc_metrics_2_2, gt_metrics_2, "Model 2")

    # Combine the tables side by side
    combined_table = pd.concat([table_1, table_2], axis=1, keys=['Model 1', 'Model 2'])

    # Save the combined table as a CSV file
    combined_table_path = os.path.join(save_folder, f"{level}_combined_stat_table_side_by_side.csv")
    combined_table.to_csv(combined_table_path, index=False)

    
    return combined_table





def SaveMonitoringBoxplots(qc_2D, qc_3D, metrics_2D, metrics_3D, monitoring_parameters, folder_save, equalize_GT_QC=True, font_size=14):
    
    # Recalibrate the high DSC
    qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
    qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.87 else el)
    
    # If commanded, the bias analysis is only displayed for images with GT 
    if equalize_GT_QC:
        qc_3D_GT = qc_3D[qc_3D['Has_Mask'] == 'GT']
        qc_2D_GT = qc_2D[qc_2D['Has_Mask'] == 'GT']
    
    

    # We 
    qc_2D_GT = qc_2D_GT.sort_values('Path')
    metrics_2D = metrics_2D.sort_values('names')
    qc_3D_GT = qc_3D_GT.sort_values('Patient_Name')
    metrics_3D = metrics_3D.sort_values('Patient_Name')
    
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1']
    final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_1', folder_save, only_aphm=False, font_size=font_size)
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1']
    final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_1_APHM', folder_save, only_aphm=True, font_size=font_size)
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_2']
    final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_2', folder_save, only_aphm=False, font_size=font_size)
   
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2']
    generate_statistical_tables('3D', qc_3D_GT, metrics_3D, monitoring_parameters, save_folder=folder_save)

    monitoring_parameters['monitoring'] = ['Slice_Position']
    qc_2D_GT = qc_2D_GT.sort_values('Slice_Position')
    metrics_2D = metrics_2D.sort_values('Slice_Position')

    final_image_path = generate_concatenated_plots(qc_2D_GT, metrics_2D, monitoring_parameters, '2D_QC_DB_GT', folder_save, only_aphm=False, font_size=font_size)
    generate_statistical_tables('2D', qc_2D_GT, metrics_2D, monitoring_parameters, save_folder=folder_save)

def stratify_and_plot(dataframe, stratify_column, title_prefix, keep_groups=None, keep_classes=None, save_path="boxplot.png", font_size=14):
    # Mapping for renaming the classes on the x-axis
    class_rename_map = {
        'DSC Myo': 'Left-Ventricle Myocardium',
        'DSC Cav+': 'Left-Ventricle Blood Cavity'
    }
    
    # Filtrer les valeurs manquantes dans la colonne de stratification
    dataframe = dataframe.dropna(subset=[stratify_column])

    # Filter groups and classes if necessary
    if keep_groups:
        dataframe = dataframe[dataframe[stratify_column].isin(keep_groups)]
    if keep_classes:
        class_columns = ['DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP', 'DSC Cav+']
        dataframe = dataframe.drop(columns=[col for col in class_columns if col not in keep_classes])

    dataframe = dataframe[dataframe[stratify_column] != '']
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
                     title=f'{stratify_column} - {title_prefix}', range_y=[0, 1],
                     color_discrete_sequence=color_scale, points=False)  # Disable outliers
        
        newnames = {'1':'Basal', '2': '', '3': '', '4': '', '5': 'Middle','6': '','7': '','8': '', '9': 'Apex'}
        fig.for_each_trace(lambda t: t.update(name = newnames[t.name],
                                      legendgroup = newnames[t.name],
                                      hovertemplate = t.hovertemplate.replace(t.name, newnames[t.name])
                                     )
                  )

    else:
        print(stratify_column)
        fig = px.box(melted_df, x='Class', y='Dice Score', color=stratify_column, 
                     title=f'{stratify_column} - {title_prefix}', range_y=[0.4, 1])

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
            xaxis_title = 'Anatomical Region',
            yaxis_title='Predicted Dice Score',  # Title for y-axis in QC
            title={
                'text': f'<b>{stratify_column_formatted}</b><br><span style="font-size: 25px;">Predicted Bias</span>',
                'y': 0.95,  # Positionnement vertical du titre
                'x': 0.5,   # Positionnement horizontal du titre
                'xanchor': 'center',
                'yanchor': 'top'
            })

    # Special title and y-axis for GT (Real Bias)
    else:
        fig.update_layout(
            xaxis_title = 'Anatomical Region',
            yaxis_title='Real Dice Score',
            title={
                'text': '<b></b><br><span style="font-size: 25px;">Real Bias</span>',
                'y': 0.95,  # Positionnement vertical du titre
                'x': 0.5,   # Positionnement horizontal du titre
                'xanchor': 'center',
                'yanchor': 'top'
            })

    fig.write_image(save_path, scale=5)
    #fig.show()

    return save_path

def generate_concatenated_plots(qc_metrics, gt_metrics, monitoring_parameters, suffix, save_folder, only_aphm=False, equalize_GT_QC=True, font_size=14):
    
    

    image_paths = []
    monitorings = monitoring_parameters['monitoring']

    keep_path_groups = monitoring_parameters['keep_path_groups']
    keep_classes = monitoring_parameters['keep_classes']

    for monitor in monitorings:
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
        image_path_qc = stratify_and_plot(dataframe_qc, monitor, title_prefix='QC', keep_groups=keep_groups, keep_classes=keep_classes, save_path=save_path_qc, font_size=font_size)
        image_paths.append(save_path_qc)

        # Generate GT plot with 'GT' label in title
        if equalize_GT_QC:
            save_path_gt = os.path.join(save_folder, f'{monitor}_GT_' + suffix + '.png')
            image_path_gt = stratify_and_plot(dataframe_gt, monitor, title_prefix='GT', keep_groups=keep_groups, keep_classes=keep_classes, save_path=save_path_gt, font_size=font_size)
            image_paths.append(save_path_gt)

    # Dynamic concatenation of images
    images = [Image.open(x) for x in image_paths]
    widths, heights = zip(*(i.size for i in images))

    # Determine grid dimensions based on number of images
    columns = min(4, len(images) // 2)  # Up to 4 columns, but no more than the number of images
    rows = (len(images) + columns - 1) // columns  # Calculate the number of rows needed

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
        draw.line([(x_offset, 0), (x_offset, total_height)], fill="black", width=5)

    # Save the final concatenated image
    final_save_path = os.path.join(save_folder, 'concatenated_plots_' + suffix + '.png')
    concatenated_image.save(final_save_path)

    # Optionally, remove the temporary images
    for image_path in image_paths:
        os.remove(image_path)

    return final_save_path

def generate_statistical_tables(level, qc_metrics, gt_metrics, monitoring_parameters, save_folder):
    """
    Generates statistical comparison tables for each axis of analysis (monitoring parameters).
    Compares QC to GT and adds asterisks for significant differences based on the Mann-Whitney test.
    Saves tables as CSV files and combines them into a single image.

    Parameters:
    - qc_metrics: DataFrame containing QC metrics.
    - gt_metrics: DataFrame containing ground truth metrics (metrics_3D).
    - monitoring_parameters: Dictionary containing 'monitoring' columns and other parameters.
    - save_folder: The folder path where the tables will be saved.

    Returns:
    - None (tables are saved as CSV files and as a combined image).
    """
    
    monitorings = monitoring_parameters['monitoring']
    tables = {}
    
    # Create a figure for the tables
    num_tables = len(monitorings)
    fig, axs = plt.subplots(num_tables, 1, figsize=(10, 2 * num_tables), constrained_layout=True)

    if num_tables == 1:
        axs = [axs]  # Ensure axs is always iterable

    for i, monitor in enumerate(monitorings):
        table = pd.DataFrame(columns=qc_metrics[monitor].unique(), index=['QC', 'GT'])
        
        for group in qc_metrics[monitor].unique():
            # Filter the data for the specific group
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            gt_group = gt_metrics[gt_metrics[monitor] == group]

            # Calculate mean and std for DSC Myo
            qc_mean = qc_group[classe].mean()
            qc_std = qc_group[classe].std()
            gt_mean = gt_group[classe].mean()
            gt_std = gt_group[classe].std()

            # Perform the Mann-Whitney test between QC and GT for this group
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
            table.at['GT', group] = f"{gt_mean:.3f} ± {gt_std:.3f}"
        
        # Save each table as a CSV file
        table_path = os.path.join(save_folder, f"stat_table_{monitor}.csv")
        table.to_csv(table_path)
        tables[monitor] = table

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

    # Adjust layout to reduce space
    plt.tight_layout()
    
    # Save the figure with all tables
    image_path = os.path.join(save_folder, level + "_statistical_tables_combined.png")
    plt.savefig(image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    return tables