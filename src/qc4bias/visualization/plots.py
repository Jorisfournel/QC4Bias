import os
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.table as tbl
from scipy.stats import mannwhitneyu
from PIL import Image, ImageDraw, ImageFont


#metrics_2D = pd.read_csv('Experiments/XP15/XP15_Training_1_GT_894_PL_0/Quality/metrics_2D.csv')
#metrics_3D = pd.read_csv('Experiments/XP15/XP15_Training_1_GT_894_PL_0/Quality/metrics_3D.csv')
#qc_2D = pd.read_csv('Experiments/XP15/XP15_Training_1_GT_894_PL_0/Quality/QC_2D_Mix.csv')
#qc_3D = pd.read_csv('Experiments/XP15/XP15_Training_1_GT_894_PL_0/Quality/QC_3D_Mix.csv') 

def EqualizeQCGT(qc_2D, qc_3D, metrics_2D, metrics_3D):
    
    qc_3D_GT = qc_3D[qc_3D['Has_Mask'] == 'GT']
    qc_2D_GT = qc_2D[qc_2D['Has_Mask'] == 'GT']

    qc_3D_GT = qc_3D[qc_3D.Patient_Name.isin(metrics_3D.Patient_Name)]
    qc_2D_GT = qc_2D[qc_2D.Path.isin(metrics_2D.names)]

    metrics_3D = metrics_3D[metrics_3D.Patient_Name.isin(qc_3D.Patient_Name)]
    metrics_2D = metrics_2D[metrics_2D.names.isin(qc_2D.Path)]

    qc_2D_GT = qc_2D_GT.sort_values('Path')
    metrics_2D = metrics_2D.sort_values('names')

    qc_3D_GT = qc_3D_GT.sort_values('Patient_Name')
    metrics_3D = metrics_3D.sort_values('Patient_Name')

    #qc_2D_GT = qc_2D_GT[~qc_2D_GT.Slice_Position.isin([0, 9])]
    #metrics_2D = metrics_2D[~metrics_2D.Slice_Position.isin([0, 9])]
    #qc_2D_GT = qc_2D_GT.sort_values('Slice_Position')
    #metrics_2D = metrics_2D.sort_values('Slice_Position')
    
    return qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D

def SaveMonitoringBoxplots(qc_2D, qc_3D, metrics_2D, metrics_3D, monitoring_parameters, folder_save, equalize_GT_QC=True, font_size=14):
    
   
    if equalize_GT_QC:
        qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(qc_2D, qc_3D, metrics_2D, metrics_3D)
    else:
        qc_2D_GT, qc_3D_GT = qc_2D, qc_3D
    
    
    print(metrics_3D.columns, qc_3D.columns)
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2']
    final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_1', folder_save, only_aphm=False, font_size=font_size)
    #monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1']
    #final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_1_APHM', folder_save, only_aphm=True, font_size=font_size)
    #monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_2']
    #final_image_path = generate_concatenated_plots(qc_3D_GT, metrics_3D, monitoring_parameters, '3D_biases_2', folder_save, only_aphm=False, font_size=font_size)
   
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2']
    table = generate_statistical_tables('3D', qc_3D_GT, metrics_3D, monitoring_parameters, save_folder=folder_save)
    # print(table)
    # monitoring_parameters['monitoring'] = ['Slice_Position']

    # qc_2D_GT = qc_2D_GT.sort_values('Slice_Position')
    # metrics_2D = metrics_2D.sort_values('Slice_Position')

    # final_image_path = generate_concatenated_plots(qc_2D_GT, metrics_2D, monitoring_parameters, '2D_QC_DB_GT', folder_save, only_aphm=False, font_size=font_size)
    # table = generate_statistical_tables('2D', qc_2D_GT, metrics_2D, monitoring_parameters, save_folder=folder_save)

def detect_column_type(df, col, unique_threshold=10):

    n_unique = df[col].nunique(dropna=True)
    try:
        is_all_integer = pd.api.types.is_integer_dtype(df[col]) or \
                         all(df[col].dropna() == df[col].dropna().astype(int))
    except (ValueError, TypeError):
        is_all_integer = False

    if n_unique <= unique_threshold:
        return 'categorical'
    elif pd.api.types.is_bool_dtype(df[col]) and n_unique <= unique_threshold:
        return 'categorical_bool'
    elif (
            pd.api.types.is_object_dtype(df[col]) or
            pd.api.types.is_categorical_dtype(df[col])):
        return 'categorical_object'
    else:
        return 'numeric'


def categorize_numeric_column(df, col, n_bins=3, method='quantile', new_col_name=None, unit='', dropna=True):
    """
    Catégorise une colonne numérique en groupes avec intervalles entiers et unité,
    en générant des labels personnalisés selon la variable (col).

    Args:
        df (pd.DataFrame): DataFrame source
        col (str): nom de la colonne numérique à catégoriser
        n_bins (int): nombre de catégories désirées
        method (str): 'quantile' ou 'uniform'
        new_col_name (str): nom de la nouvelle colonne (par défaut col+'_group')
        unit (str): unité à afficher à la fin de l'intervalle, ex. 'kg'
        dropna (bool): si True, les NaN seront ignorés dans les bins

    Returns:
        pd.Series: nouvelle colonne catégorisée avec labels texte
    """

    import pandas as pd
    import numpy as np

    if new_col_name is None:
        new_col_name = col + '_group'

    if method not in ['quantile', 'uniform']:
        raise ValueError("method must be 'quantile' or 'uniform'")

    # Supprimer les NaN temporairement pour construire les intervalles
    data = df[col].dropna() if dropna else df[col]

    # Crée les bins
    if method == 'quantile':
        bins = pd.qcut(data, q=n_bins, duplicates='drop')
    else:  # uniform
        bins = pd.cut(data, bins=n_bins)

    intervals = bins.cat.categories
    
    # Fonction pour générer labels personnalisés selon la variable
    def get_labels_for_col(col, intervals):
        labels = []
        # Labels standard pour certains variables
        simple_labels = ["Very Low", "Low", "Medium", "High", "Very High"]

        #if col in ["Pixel Spacing Class"]:
            # Utiliser les labels simples, adapter selon le nb de bins
        #    labels = simple_labels[:len(intervals)]

        if col in ["Birth Weight"]:
            # kg typiquement, afficher <x kg, x-y kg, >z kg
            for i, interval in enumerate(intervals):
                left = round(interval.left, 1)
                right = round(interval.right, 1)
                if i == 0:
                    labels.append(f"<{right}{unit}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}{unit}")
                else:
                    labels.append(f"{left}-{right}{unit}")


        elif col in ["GA", "CL", "Mother Age", "Pixel Spacing", "Pixel Spacing Class"]:#, "BMI", "Pixel Spacing"]:   # Gestational Age en semaines
            for i, interval in enumerate(intervals):
                left = round(interval.left)
                right = round(interval.right)
                if i == 0:
                    labels.append(f"<{right}{unit}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}{unit}")
                else:
                    labels.append(f"{left}-{right}{unit}")


        elif col == "Device Name":
            # C'est une variable catégorielle probablement, juste garder intervals textuels
            labels = [str(interval) for interval in intervals]

        elif col in ["Birth Year"]:
            # Année de naissance, labels avec années
            for i, interval in enumerate(intervals):
                left = int(interval.left)
                right = int(interval.right)
                if i == 0:
                    labels.append(f"≤{right}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}")
                else:
                    labels.append(f"{left}-{right}")

        elif col == "Birth Place":
            # Probablement catégoriel, labels textuels simples
            labels = [str(interval) for interval in intervals]

        else:
            # Par défaut, labels avec intervalles arrondis
            for interval in intervals:
                left = int(round(interval.left))
                right = int(round(interval.right))
                labels.append(f"{left}-{right}{unit}".strip())

        return labels

    labels = get_labels_for_col(col, intervals)
    
    # Applique les nouveaux labels
    if method == 'quantile':
        categorized = pd.qcut(df[col], q=n_bins, labels=labels, duplicates='drop')
    else:
        categorized = pd.cut(df[col], bins=n_bins, labels=labels)

    return categorized
    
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
        class_columns = [col for col in dataframe.columns if 'DSC' in col]#['DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP', 'DSC Cav+']
        dataframe = dataframe.drop(columns=[col for col in class_columns if col not in keep_classes])

      
    dataframe = dataframe[dataframe[stratify_column] != '']
    dataframe = dataframe.sort_values(stratify_column)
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
        
        if detect_column_type(dataframe_qc, monitor) == 'numeric':
            
            dataframe_qc[monitor] = categorize_numeric_column(dataframe_qc, monitor, n_bins=5, method='quantile',
                                                    unit="", dropna=True)
            dataframe_gt[monitor] = categorize_numeric_column(dataframe_gt, monitor, n_bins=5, method='quantile',
                                                    unit="", dropna=True)
            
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
            qc_mean = qc_group[monitoring_parameters['keep_classes'][0]].median()
            qc_std = qc_group[monitoring_parameters['keep_classes'][0]].std()
            gt_mean = gt_group[monitoring_parameters['keep_classes'][0]].median()
            gt_std = gt_group[monitoring_parameters['keep_classes'][0]].std()

            # Perform the Mann-Whitney test between QC and GT for this group
            if len(qc_group[monitoring_parameters['keep_classes'][0]]) > 0 and len(gt_group[monitoring_parameters['keep_classes'][0]]) > 0:
                stat, p_value = mannwhitneyu(qc_group[monitoring_parameters['keep_classes'][0]], gt_group[monitoring_parameters['keep_classes'][0]], alternative='two-sided')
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