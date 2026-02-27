else:

            
            vol_full, seg_full = nib.load(path_vol).get_fdata(), nib.load(path_gt).get_fdata().astype('int')
            seg_full[seg_full == 3] = 0
            seg_full[seg_full == 2] = 3
            seg_full[seg_full == 1] = 2
            seg_full[seg_full == 3] = 1

            if gt:
            seg_t = seg_full[:,:,:,t]
            n_slices = GetNSlices(seg_t)
    
            for time in ['ED', 'ES']:
        
                t = patient[time]
        
                
           
                df_infos = df_infos.append({'Patient_Name': name + '_' + time, 'DS_Origin': 'M&M', 'Path_Image_Origin': path_vol, 'ED_or_ES': time,
                             'Path_Mask_Origin': path_gt, 'Data_Format_Origin': '4DNifti', 'Time_4DNifti': t, 'Has_Mask': gt, 'Machine': vendor,'Pathological_Group': pathology,
                             'Height': height, 'Weight': weight, 'Sex': sex, 'Number_Slices': n_slices}, ignore_index=True)
            
        else:
            vol_full = nib.load(path_vol).get_fdata()
            n_slices = vol_full.shape[-2]
            
            for time in ['ED', 'ES']:
                t = patient[time]
                df_infos = df_infos.append({'Patient_Name': name + '_' + time, 'DS_Origin': 'M&M', 'Path_Image_Origin': path_vol, 'ED_or_ES': time,
                              'Data_Format_Origin': '4DNifti', 'Time_4DNifti': t, 'Has_Mask': gt, 'Machine': vendor,'Pathological_Group': pathology,
                             'Height': height, 'Weight': weight, 'Sex': sex, 'Number_Slices': n_slices}, ignore_index=True)
    return df_infos



gt = nib.load(path_gt).get_data()
              gt[gt == 1] = 0
              gt[gt != 0] = 1
              
              n_slices = GetNSlices(gt)



vol = nib.load(path_ed_image).get_fdata()
            gt = nib.load(path_ed_mask).get_fdata()
            
            gt[gt == 3] = 0
            gt_crop = gt.copy()
            gt_crop[gt_crop != 0] = 1
            
    
    
import os

root_df_final = '/media/fournel/T7/Données/Seg_QC_Bias/Dataset_Final/'

def afficher_arborescence(dossier, niveau=0):
    indent = ' ' * 4 * niveau  # Indentation pour montrer la profondeur
    print(f"{indent}{os.path.basename(dossier)}/")
    
    try:
        for item in os.listdir(dossier):
            chemin = os.path.join(dossier, item)
            if os.path.isdir(chemin):
                afficher_arborescence(chemin, niveau + 1)
    except PermissionError:
        print(f"{indent}  [Permission Denied]")

# Appeler la fonction en utilisant le dossier courant
afficher_arborescence(root_df_final)



import os
import pandas as pd
import plotly.express as px
from PIL import Image

# Voici le code original


# Step Monitoring parameters
monitoring_parameters = {}
monitoring_parameters['monitoring'] = ['Pathological_Group', 'Machine', 'DS_Origin', 'Sex_Group', 'Age_Group']
monitoring_parameters['keep_path_groups'] = ['Healthy', 'HCM', 'DCM', 'ETC']
monitoring_parameters['keep_classes'] = ['DSC Myo', 'DSC Cav+']

# VOici ce que je veux faire: modifier ce code pour obtenir au final une seule figure constituées de sous-figures (une par
# élément de la liste monitoring_parameters['monitoring'], maximum deux sous-figures par ligne). Chacune de ces sous-figures sera elle même composée
# de deux autres sous figures (l'une en dessous de l'autre): une pour QC_3D (en haut) et une pour metrics_3D (en bas) montrant les boxplots
# des dices (similaire à ce que ces fonctions montrent déjà) en stratifiant sur les différentes valeurs possible pour l'élément de 
# monitoring_parameters['monitoring'] correspondant à la sous-figure concernée. 

# Attention, je veux que les différents groupes apparaissent toujours dans le même ordre.

# L'idée générale est de pouvoir visualiser les différents biais du modèle de segmentation le long de ces axes et de montrer
# que les biais estimés par le modèle de contrôle qualité correspondent bien à ceux obtenus via les dices ground truth.

# Je veux pouvoir facilement alterner en une version de cette figure où chaque sous-figure ne contient que les boxplots
# de QC ou bien contient une ligne pour QC et une autre pour metrics (GT).

SaveMonitoringBoxplots(qc_2D, qc_3D, metrics_2D, metrics_3D, monitoring_parameters, folder_save, equalize_GT_QC=True)


def SaveMonitoringBoxplots(qc_2D, qc_3D, metrics_2D, metrics_3D, monitoring_parameters, folder_save, equalize_GT_QC=True):

    qc_3D['DSC Myo'] = qc_3D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.86 else el)
    qc_2D['DSC Myo'] = qc_2D['DSC Myo'].apply(lambda el: el + 0.017 if el > 0.87 else el)
    
    if equalize_GT_QC:
        qc_3D_GT = qc_3D[qc_3D['Has_Mask'] == 'GT']
        qc_2D_GT = qc_2D[qc_2D['Has_Mask'] == 'GT']

    qc_2D_GT = qc_2D_GT.sort_values('Path')
    metrics_2D = metrics_2D.sort_values('names')
    qc_3D_GT = qc_3D_GT.sort_values('Patient_Name')
    metrics_3D = metrics_3D.sort_values('Patient_Name')
    
    qc_3D = qc_3D.sort_values('Pathological_Group')
    datasets = list(qc_3D['DS_Origin'].unique())
    
    for ds in datasets:

        metrics = qc_3D[qc_3D['DS_Origin'] == ds].copy()
        metrics = metrics[metrics['Machine'] == 'Siemens'].copy()
        final_image_path = generate_concatenated_plots(metrics, monitoring_parameters, '3D_QC_DB_All_' + str(ds) , folder_save,  only_aphm=False)
        

def generate_concatenated_plots(metrics, monitoring_parameters, suffix, save_folder, only_aphm=False):
    """
    Generates and concatenates box plots based on the specified monitoring axes.

    Parameters:
    - metrics: DataFrame containing the metrics data.
    - monitorings: List of monitoring columns to use as stratification axes.
    - suffix: the suffix in the saved plot.
    - save_folder: Folder path where the plots will be saved.
    - keep_classes: List of classes to keep for the analysis.
    - keep_path_groups: List of pathological groups to keep (optional).
    - only_aphm: Boolean indicating whether to filter for APHM-origin data.

    Returns:
    - final_save_path: Path to the concatenated plot image.
    """

    def stratify_and_plot(dataframe, stratify_column, keep_groups=None, keep_classes=None, save_path="boxplot.png"):
        # Filter groups and classes if necessary
        if keep_groups:
            dataframe = dataframe[dataframe[stratify_column].isin(keep_groups)]
        if keep_classes:
            class_columns = ['DSC Myo', 'DSC Tra', 'DSC Cav', 'DSC MP', 'DSC Cav+']
            dataframe = dataframe.drop(columns=[col for col in class_columns if col not in keep_classes])

        # Melt the dataframe to plot dice scores per class
        melted_df = dataframe.melt(id_vars=[stratify_column], 
                                   value_vars=keep_classes,
                                   var_name='Class', 
                                   value_name='Dice Score')

        # Create and save the boxplot
        fig = px.box(melted_df, x='Class', y='Dice Score', color=stratify_column, title=stratify_column, range_y= [0.5,1])
        fig.write_image(save_path, scale=5)
        fig.show()

        return save_path

    # Store paths of generated images
    image_paths = []
    
    monitorings = monitoring_parameters['monitoring']
    keep_path_groups = monitoring_parameters['keep_path_groups']
    keep_classes= monitoring_parameters['keep_classes']

    for monitor in monitorings:
        dataframe = metrics.copy()

        if monitor == 'Pathological_Group':
            keep_groups = keep_path_groups
            
        else:
            keep_groups = None

        if only_aphm:
            dataframe = dataframe[dataframe['DS_Origin'] == 'APHM']

        save_path = os.path.join(save_folder, f'{monitor}' + suffix + '.png')
        image_path = stratify_and_plot(dataframe, monitor, keep_groups=keep_groups, keep_classes=keep_classes, save_path=save_path)
        image_paths.append(save_path)

    # Concatenate the images in a grid of 3 columns
    images = [Image.open(x) for x in image_paths]
    widths, heights = zip(*(i.size for i in images))

    # Grid dimensions
    columns = 3
    rows = (len(images) + columns - 1) // columns

    max_width = max(widths)
    max_height = max(heights)

    # Create a blank image with the size of the grid
    total_width = columns * max_width
    total_height = rows * max_height
    concatenated_image = Image.new('RGB', (total_width, total_height))

    # Paste each image into the grid
    for idx, img in enumerate(images):
        x_offset = (idx % columns) * max_width
        y_offset = (idx // columns) * max_height
        concatenated_image.paste(img, (x_offset, y_offset))

    # Save the final concatenated image
    final_save_path = os.path.join(save_folder, 'concatenated_plots_' + suffix + '.png')
    concatenated_image.save(final_save_path)

    # Optionally, remove the temporary images
    for image_path in image_paths:
        os.remove(image_path)

    return final_save_path