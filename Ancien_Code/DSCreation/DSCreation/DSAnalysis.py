## Here we find function to analyze a created dataset: number of patients, meta-informations,
## file location, etc...

import os
import pandas as pd
from natsort import natsorted
from glob import glob
import shutil
import numpy as np
import cv2

def clean_columns(df):
    
    columns = df.columns
    delete_columns = [col for col in columns if 'Unnamed' in col]
    df = df.drop(delete_columns, axis=1)
    
    return df

def Combine_DA_PL(df_A, df_pl, dataset_visualization_parameters):

    if df_pl.empty:
        return df_A

    df_A_adjusted = pd.DataFrame()

    for n, row in df_A.iterrows():
        
        n_slices = row['Number_Slices']

        for slice in range(n_slices):
             df_A_adjusted = df_A_adjusted.append(row, ignore_index=True)

    if not df_pl.empty:
        
        columns_to_plot = dataset_visualization_parameters['columns_to_plot']

        df_step = pd.concat([df_pl[columns_to_plot], df_A_adjusted[columns_to_plot]])
    
    return df_step

    
def get_paths_from_dataset_DF(df, pseudo=False):
    # Beware to give patients with existing GT if to use for segmentation training generator
    # I

    x_alls = []
    x_adas = []
    ys = []
    
    if not pseudo:

        for _, row in df.iterrows():

            root = row['Path_Patient_DS']
        #has_gt = True if row['Has_Mask'] == 'GT'
            x_alls += natsorted(glob(os.path.join(root, 'images_3ch', '*')))
            x_adas += natsorted(glob(os.path.join(root, 'images_ada', '*')))
            ys += natsorted(glob(os.path.join(root, 'segmentations', '*')))
    
    else:
        
        for _, row in df.iterrows():

            root_im = row['Path_Patient_DS']

            root_pred = os.path.join(row['Root_Pred'], '/'.join(root_im.split('/')[-2:]))
            
            path_mask_pseudo = row['Path']
            path_suffix = path_mask_pseudo.split('/')[-1]

        #has_gt = True if row['Has_Mask'] == 'GT'
            x_alls.append(os.path.join(root_im, 'images_3ch', path_suffix))
            x_adas.append(os.path.join(root_im, 'images_ada', path_suffix))
            ys.append(os.path.join(root_pred, 'segmentations', path_mask_pseudo))

    return x_alls, x_adas, ys




def names_from_folder(PATH_TO_DATA):

    """ Récupère sous forme de dictionnaire et de liste le nom des patients d'un dossier
        avec le nombre d'images par patient.
    
    Args:
        PATH_TO_DATA: chemin vers le dossier contenant les images des patients
    
    Returns:
        n_file: dictionnaire avec les noms de patients en clé et le nombre d'images associé
        names: liste des patients par ordre alphabétique
    """
    
    n_file = {}
    paths = sorted(glob(PATH_TO_DATA + '*.png'))
    df = pd.DataFrame({"names" : paths})
    
    if 'Healthy' in PATH_TO_DATA:
        l = 33
    elif 'NCVG' in PATH_TO_DATA:
        l = 6
    else: 
        l = 12
        
    df["count"] = np.ones(len(paths))
    df["names"] = df["names"].apply(lambda el: el[len(PATH_TO_DATA):])
    df["names"] = df["names"].apply(lambda el: '_'.join(el.split('_')[:-1]))
   
    
    names = df["names"].unique()
    
    
    for name in names:
        k = np.random.randint(len(paths))
        while name not in paths[k]:
              k = np.random.randint(len(paths))
        img = cv2.imread(paths[k])
        width, height = img.shape[0], img.shape[1]
        n_file[name] = df[df['names'] == name]["count"].value_counts()[1]#, width, height]
        
    return n_file, sorted(names)
    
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



import pandas as pd
from natsort import natsorted


def PreprocessTableExperiment(df):

    # Modifier les lignes où 'DS_Origin' est 'ACDC' et la machine est 'Siemens'
    df.loc[(df['DS_Origin'] == 'M&M') & (df['Machine'] == 'Siemens 1.5T'), 'Machine'] = 'Siemens 3T'
    df['DS_Origin'] = df['DS_Origin'].replace('Pheno', 'APHM')
    df = df[~df['DS_Origin'].isin(['UKBB', 'UKBB_GT'])]
    df.loc[(df['Sex'] == '0.0'), 'Sex'] = 'F'

    # Create some categorical groups for continuous variables with quantiles
    df['Age_group'], age_bins = pd.qcut(df['Age'], q=4, retbins=True)
    df['Age_group'] = df['Age_group'].apply(lambda x: f"[{int(x.left)} - {int(x.right)}]")

    df['Weight_group'], weight_bins = pd.qcut(df['Weight'], q=4, retbins=True)
    df['Weight_group'] = df['Weight_group'].apply(lambda x: f"[{int(x.left)} - {int(x.right)}]")

    df['Height_group'], height_bins = pd.qcut(df['Height'], q=4, retbins=True)
    df['Height_group'] = df['Height_group'].apply(lambda x: f"[{int(x.left)} - {int(x.right)}]")
    
    df = replace_rare_categories(df, ['Pathological_Group'], threshold=0.01)

    return df


def PreprocessTableExperiment_UK(df):
    
    df.loc[(df['Sex'] == 0), 'Sex'] = 'F'
    df.loc[(df['Sex'] == 1), 'Sex'] = 'M'

    df.loc[(df['Age'] < 0), 'Age'] = np.nan
    # Create some categorical groups for continuous variables with quantiles
    df['Age_group'], age_bins = pd.qcut(df['Age'], q=5, retbins=True)
    df['Age_group'] = df['Age_group'].apply(lambda x: f"[{int(x.left)} - {int(x.right)}]")

    return df

def boundaries_from_group(group):

    group = group.replace(' ', '')
    boundaries = group.split('-')
    boundaries = [float(val) for val in boundaries]

    return boundaries

def assign_group(element, boundaries, groups):
    
    for n, boundary in enumerate(boundaries[1:]):
        if element < boundary:
            break
    
    group = groups[n]
    return group


def replace_rare_categories(df, columns, threshold=0.01):
    """
    Replace categories in specified columns that occur less than the threshold (percentage) with 'Other'.
    
    Parameters:
    - df: Pandas DataFrame containing the data.
    - columns: List of column names to apply the replacement on.
    - threshold: Float, frequency threshold below which categories are replaced with 'Other'. Default is 0.02 (2%).
    
    Returns:
    - df: The modified DataFrame with rare categories replaced by 'Other'.
    """
    for col in columns:
        # Calculate the frequency of each category in the column
        
        value_counts = df[col].value_counts(normalize=True)
        
        # Identify categories to replace (those with frequency less than the threshold)
        rare_categories = value_counts[value_counts < threshold].index
        
        # Replace these categories with 'Other'
        df[col] = df[col].apply(lambda x: 'Other' if x in rare_categories else x)
    
    return df


# Charger les données
def extract_DS_stats(df, filter_UK=True):
    # Fusionner "Pheno" avec "APHM" dans la colonne DS_Origin
    df['DS_Origin'] = df['DS_Origin'].replace('Pheno', 'APHM')

    # Filtrer pour exclure UKBB et UKBB_GT
    if filter_UK:
        df_filtered = df[~df['DS_Origin'].isin(['UKBB', 'UKBB_GT'])]
        df_filtered = df_filtered[~df_filtered['ED_or_ES'].isin(['ES'])]
    else:
        df_filtered = df.copy()

    # Initialiser les catégories et paramètres à afficher
    demographics_params = ['Sex', 'Age', 'Weight', 'Height']
    pathological_groups = natsorted(df_filtered['Pathological_Group'].unique())
    machine_types = natsorted(df_filtered['Machine'].unique())
    races = natsorted(df_filtered['Race'].unique())
    
    # Créer un dictionnaire pour stocker les statistiques
    stats = {}

    # Fonction pour calculer la moyenne et l'écart-type
    def mean_sd(series):
        return f"{series.mean():.2f} ± {series.std():.2f}"

    # 1. Calculer les statistiques démographiques
    stats['Demographics'] = {}
    for param in demographics_params:
        stats['Demographics'][param] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_data = df_filtered[df_filtered['DS_Origin'] == origin][param]
            if param == 'Sex':  # Compter le nombre de Males
                male_count = (group_data == 'M').sum()
                stats['Demographics'][param][origin] = male_count
            else:  # Calculer moyenne ± SD pour les autres
                stats['Demographics'][param][origin] = mean_sd(group_data)
        # Calculer pour le total
        if param == 'Sex':
            total_male = (df_filtered['Sex'] == 'M').sum()
            stats['Demographics'][param]['Total'] = total_male
        else:
            stats['Demographics'][param]['Total'] = mean_sd(df_filtered[param])

    # 2. Calculer les statistiques des groupes pathologiques
    stats['Pathological Groups'] = {}
    for group in pathological_groups:
        stats['Pathological Groups'][group] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                    (df_filtered['Pathological_Group'] == group)]).shape[0]
            stats['Pathological Groups'][group][origin] = group_count
        # Calculer le total
        total_count = df_filtered[df_filtered['Pathological_Group'] == group].shape[0]
        stats['Pathological Groups'][group]['Total'] = total_count

    # 3. Calculer les statistiques des machines
    stats['Imaging'] = {}
    for machine in machine_types:
        stats['Imaging'][machine] = {}
        for origin in df_filtered['DS_Origin'].unique():
            machine_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                        (df_filtered['Machine'] == machine)]).shape[0]
            stats['Imaging'][machine][origin] = machine_count
        # Calculer le total
        total_machine = df_filtered[df_filtered['Machine'] == machine].shape[0]
        stats['Imaging'][machine]['Total'] = total_machine

    # 4. Calculer les statistiques raciales
    stats['Race'] = {}
    for race in races:
        stats['Race'][race] = {}
        for origin in df_filtered['DS_Origin'].unique():
            race_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                        (df_filtered['Race'] == race)]).shape[0]
            stats['Race'][race][origin] = race_count
        # Calculer le total
        total_race = df_filtered[df_filtered['Race'] == race].shape[0]
        stats['Race'][race]['Total'] = total_race

    # Calculer les occurrences de ED et ES
    stats['Imaging']['ED_or_ES'] = {}
    for origin in df_filtered['DS_Origin'].unique():
        ed_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ED')].shape[0]
        es_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ES')].shape[0]
        stats['Imaging']['ED_or_ES'][origin] = f"ED: {ed_count} / ES: {es_count}"

    # Calculer pour le total
    total_ed_count = df_filtered[df_filtered['ED_or_ES'] == 'ED'].shape[0]
    total_es_count = df_filtered[df_filtered['ED_or_ES'] == 'ES'].shape[0]
    stats['Imaging']['ED_or_ES']['Total'] = f"ED: {total_ed_count} / ES: {total_es_count}"

    return stats



def extract_DS_stats_uk(df, filter_UK=True):
    # Fusionner "Pheno" avec "APHM" dans la colonne DS_Origin
    df['DS_Origin'] = df['DS_Origin'].replace('Pheno', 'APHM')

    # Filtrer pour exclure UKBB et UKBB_GT
    if filter_UK:
        df_filtered = df[~df['DS_Origin'].isin(['UKBB', 'UKBB_GT'])]
        df_filtered = df_filtered[~df_filtered['ED_or_ES'].isin(['ES'])]
    else:
        df_filtered = df.copy()

    # Initialiser les catégories et paramètres à afficher
    demographics_params = ['Sex', 'Age', 'Weight', 'Height']
    pathological_groups = natsorted(df_filtered['Pathological_Group'].unique())
    machine_types = natsorted(df_filtered['Machine'].unique())
    races = natsorted(df_filtered['Race'].unique())
    risk_factors = ['All death', 'Cardiac death',
       'HDLcholesterol', 'Cholesterol',  'Systolicbloodpressureautomatedreading',
       'Diastolicbloodpressureautomatedreading', 'hypertension',
       'Hypercholesterolemia', 'Diabetes', 'HR']
    categorical = ['All death', 'Cardiac death', 'hypertension',
       'Hypercholesterolemia', 'Diabetes']
    # Créer un dictionnaire pour stocker les statistiques
    stats = {}

    # Fonction pour calculer la moyenne et l'écart-type
    def mean_sd(series):
        return f"{series.mean():.2f} ± {series.std():.2f}"

    # 1. Calculer les statistiques démographiques
    stats['Demographics'] = {}
    for param in demographics_params:
        stats['Demographics'][param] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_data = df_filtered[df_filtered['DS_Origin'] == origin][param]
            if param == 'Sex':  # Compter le nombre de Males
                male_count = (group_data == 'M').sum()
                stats['Demographics'][param][origin] = male_count
            else:  # Calculer moyenne ± SD pour les autres
                stats['Demographics'][param][origin] = mean_sd(group_data)
        # Calculer pour le total
        if param == 'Sex':
            total_male = (df_filtered['Sex'] == 'M').sum()
            stats['Demographics'][param]['Total'] = total_male
        else:
            stats['Demographics'][param]['Total'] = mean_sd(df_filtered[param])

    # 2. Calculer les statistiques des groupes pathologiques
    stats['Pathological Groups'] = {}
    for group in pathological_groups:
        stats['Pathological Groups'][group] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                    (df_filtered['Pathological_Group'] == group)]).shape[0]
            stats['Pathological Groups'][group][origin] = group_count
        # Calculer le total
        total_count = df_filtered[df_filtered['Pathological_Group'] == group].shape[0]
        stats['Pathological Groups'][group]['Total'] = total_count

    # 3. Calculer les statistiques des machines
    stats['Imaging'] = {}
    for machine in machine_types:
        stats['Imaging'][machine] = {}
        for origin in df_filtered['DS_Origin'].unique():
            machine_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                        (df_filtered['Machine'] == machine)]).shape[0]
            stats['Imaging'][machine][origin] = machine_count
        # Calculer le total
        total_machine = df_filtered[df_filtered['Machine'] == machine].shape[0]
        stats['Imaging'][machine]['Total'] = total_machine

    # 4. Calculer les statistiques raciales
    stats['Race'] = {}
    for race in races:
        stats['Race'][race] = {}
        for origin in df_filtered['DS_Origin'].unique():
            race_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                        (df_filtered['Race'] == race)]).shape[0]
            stats['Race'][race][origin] = race_count
        # Calculer le total
        total_race = df_filtered[df_filtered['Race'] == race].shape[0]
        stats['Race'][race]['Total'] = total_race

    # 4. Calculer les statistiques raciales
    stats['Risk factors'] = {}
    for param in risk_factors:
        stats['Risk factors'][param] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_data = df_filtered[df_filtered['DS_Origin'] == origin][param].apply(lambda el: np.nan if el == '#NULL!' else el).dropna()
            if param in categorical:  # Compter le nombre de Males
                count = (group_data == 1).sum()
                stats['Risk factors'][param][origin] = count
            else:  # Calculer moyenne ± SD pour les autres
                stats['Risk factors'][param][origin] = mean_sd(group_data.astype(float))
        # Calculer pour le total
        if param in categorical:
            total = (df_filtered[param] == 1).sum()
            stats['Risk factors'][param]['Total'] = total
        else:
            stats['Risk factors'][param]['Total'] = mean_sd(df_filtered[param].apply(lambda el: np.nan if el == '#NULL!' else el).dropna().astype(float))

    # Calculer les occurrences de ED et ES
    stats['Imaging']['ED_or_ES'] = {}
    for origin in df_filtered['DS_Origin'].unique():
        ed_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ED')].shape[0]
        es_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ES')].shape[0]
        stats['Imaging']['ED_or_ES'][origin] = f"ED: {ed_count} / ES: {es_count}"

    # Calculer pour le total
    total_ed_count = df_filtered[df_filtered['ED_or_ES'] == 'ED'].shape[0]
    total_es_count = df_filtered[df_filtered['ED_or_ES'] == 'ES'].shape[0]
    stats['Imaging']['ED_or_ES']['Total'] = f"ED: {total_ed_count} / ES: {total_es_count}"

    return stats


def extract_DS_stats_em(df, filter_UK=True):
    # Fusionner "Pheno" avec "APHM" dans la colonne DS_Origin
    df['DS_Origin'] = df['DS_Origin'].replace('Pheno', 'APHM')

    # Filtrer pour exclure UKBB et UKBB_GT
    if filter_UK:
        df_filtered = df[~df['DS_Origin'].isin(['UKBB', 'UKBB_GT'])]
        df_filtered = df_filtered[~df_filtered['ED_or_ES'].isin(['ES'])]
    else:
        df_filtered = df.copy()

    # Initialiser les catégories et paramètres à afficher
    demographics_params = ['Sex', 'Age', 'Weight', 'Height']
    pathological_groups = natsorted(df_filtered['Pathological_Group'].unique())
    machine_types = natsorted(df_filtered['Machine'].unique())
    races = natsorted(df_filtered['Race'].unique())
    risk_factors = ['Arterial hypertension', 'Diabetes', 
        'Familial history of coronary artery disease',
        'Overweight', 'Tobacco','NTProBNP','Killip Max', 'ECG (ST +)', 'LVEF',
        'Troponin']

    categorical = ['Arterial hypertension', 'Diabetes', 
        'Familial history of coronary artery disease',
        'Overweight', 'Tobacco', 'ECG (ST +)']
    # Créer un dictionnaire pour stocker les statistiques
    stats = {}

    # Fonction pour calculer la moyenne et l'écart-type
    def mean_sd(series):
        return f"{series.mean():.2f} ± {series.std():.2f}"

    # 1. Calculer les statistiques démographiques
    stats['Demographics'] = {}
    for param in demographics_params:
        stats['Demographics'][param] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_data = df_filtered[df_filtered['DS_Origin'] == origin][param]
            if param == 'Sex':  # Compter le nombre de Males
                male_count = (group_data == 'M').sum()
                stats['Demographics'][param][origin] = male_count
            else:  # Calculer moyenne ± SD pour les autres
                stats['Demographics'][param][origin] = mean_sd(group_data)
        # Calculer pour le total
        if param == 'Sex':
            total_male = (df_filtered['Sex'] == 'M').sum()
            stats['Demographics'][param]['Total'] = total_male
        else:
            stats['Demographics'][param]['Total'] = mean_sd(df_filtered[param])

    # 2. Calculer les statistiques des groupes pathologiques
    stats['Pathological Groups'] = {}
    for group in pathological_groups:
        stats['Pathological Groups'][group] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                    (df_filtered['Pathological_Group'] == group)]).shape[0]
            stats['Pathological Groups'][group][origin] = group_count
        # Calculer le total
        total_count = df_filtered[df_filtered['Pathological_Group'] == group].shape[0]
        stats['Pathological Groups'][group]['Total'] = total_count

    # 3. Calculer les statistiques des machines
    stats['Imaging'] = {}
    for machine in machine_types:
        stats['Imaging'][machine] = {}
        for origin in df_filtered['DS_Origin'].unique():
            machine_count = (df_filtered[(df_filtered['DS_Origin'] == origin) & 
                                        (df_filtered['Machine'] == machine)]).shape[0]
            stats['Imaging'][machine][origin] = machine_count
        # Calculer le total
        total_machine = df_filtered[df_filtered['Machine'] == machine].shape[0]
        stats['Imaging'][machine]['Total'] = total_machine

    

    # 4. Calculer les statistiques raciales
    stats['Risk factors'] = {}
    for param in risk_factors:
        stats['Risk factors'][param] = {}
        for origin in df_filtered['DS_Origin'].unique():
            group_data = df_filtered[df_filtered['DS_Origin'] == origin][param].apply(lambda el: np.nan if el == '#NULL!' else el).dropna()
            if param in categorical:  # Compter le nombre de Males
                count = (group_data == ' Y').sum()
                stats['Risk factors'][param][origin] = count
            else:  # Calculer moyenne ± SD pour les autres
                stats['Risk factors'][param][origin] = mean_sd(group_data.astype(float))
        # Calculer pour le total
        if param in categorical:
            total = (df_filtered[param] == 1).sum()
            stats['Risk factors'][param]['Total'] = total
        else:
            stats['Risk factors'][param]['Total'] = mean_sd(df_filtered[param].apply(lambda el: np.nan if el == '#NULL!' else el).dropna().astype(float))

    # Calculer les occurrences de ED et ES
    stats['Imaging']['ED_or_ES'] = {}
    for origin in df_filtered['DS_Origin'].unique():
        ed_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ED')].shape[0]
        es_count = df_filtered[(df_filtered['DS_Origin'] == origin) & (df_filtered['ED_or_ES'] == 'ES')].shape[0]
        stats['Imaging']['ED_or_ES'][origin] = f"ED: {ed_count} / ES: {es_count}"

    # Calculer pour le total
    total_ed_count = df_filtered[df_filtered['ED_or_ES'] == 'ED'].shape[0]
    total_es_count = df_filtered[df_filtered['ED_or_ES'] == 'ES'].shape[0]
    stats['Imaging']['ED_or_ES']['Total'] = f"ED: {total_ed_count} / ES: {total_es_count}"

    return stats


# 4. Génération du tableau LaTeX
def generate_latex_table(stats):

    latex_str = "\\begin{table}[ht]\n\\centering\n\\begin{tabular}{lccc|c}\n"
    latex_str += "\\hline\n"
    latex_str += "Parameter & APHM & ACDC & M\&M & Total \\\\\n"
    latex_str += "\\hline\n"

    # Démographie
    latex_str += "\\multicolumn{5}{c}{\\textbf{Demographics}} \\\\\n"
    for param in stats['Demographics']:
        latex_str += f"{param} & "
        latex_str += " & ".join([str(stats['Demographics'][param].get(origin, '-')) 
                                 for origin in ['APHM', 'ACDC', 'M&M']])
        latex_str += f" & {stats['Demographics'][param]['Total']} \\\\\n"

    # Groupes pathologiques
    latex_str += "\\hline\n"
    latex_str += "\\multicolumn{5}{c}{\\textbf{Pathological Groups}} \\\\\n"
    for group in stats['Pathological Groups']:
        latex_str += f"{group} & "
        latex_str += " & ".join([str(stats['Pathological Groups'][group].get(origin, '-')) 
                                 for origin in ['APHM', 'ACDC', 'M&M']])
        latex_str += f" & {stats['Pathological Groups'][group]['Total']} \\\\\n"

    # Machine
    latex_str += "\\hline\n"
    latex_str += "\\multicolumn{5}{c}{\\textbf{Imaging}} \\\\\n"
    for machine in stats['Imaging']:
        latex_str += f"{machine} & "
        latex_str += " & ".join([str(stats['Imaging'][machine].get(origin, '-')) 
                                 for origin in ['APHM', 'ACDC', 'M&M']])
        latex_str += f" & {stats['Imaging'][machine]['Total']} \\\\\n"
    
    latex_str += f"ED/ES & "
    latex_str += " & ".join([str(stats['Imaging']['ED_or_ES'].get(origin, '-')) 
                         for origin in ['APHM', 'ACDC', 'M&M']])
    latex_str += f" & {stats['Imaging']['ED_or_ES']['Total']} \\\\\n"


    latex_str += "\\hline\n"
    latex_str += "\\end{tabular}\n\\caption{Population statistics for different datasets.}\n\\end{table}"
    return latex_str


def generate_latex_table_uk(stats,  origins=['UKBB', 'UKBB_GT']):

    latex_str = "\\begin{table}[ht]\n\\centering\n\\begin{tabular}{lccc|c}\n"
    latex_str += "\\hline\n"
    latex_str += "Parameter & UK Biobank & UK Biobank GT \\\\\n"
    latex_str += "\\hline\n"

    # Démographie
    latex_str += "\\multicolumn{5}{c}{\\textbf{Demographics}} \\\\\n"
    for param in stats['Demographics']:
        latex_str += f"{param} & "
        latex_str += " & ".join([str(stats['Demographics'][param].get(origin, '-')) 
                                 for origin in origins])
        latex_str += f" & {stats['Demographics'][param]['Total']} \\\\\n"

    # Race
    latex_str += "\\hline\n"
    latex_str += "\\multicolumn{5}{c}{\\textbf{Race}} \\\\\n"
    for group in stats['Race']:
        latex_str += f"{group} & "
        latex_str += " & ".join([str(stats['Race'][group].get(origin, '-')) 
                                 for origin in origins])
        latex_str += f" & {stats['Race'][group]['Total']} \\\\\n"

     # Risk factors
    latex_str += "\\hline\n"
    latex_str += "\\multicolumn{5}{c}{\\textbf{Cardiovascular risk factors}} \\\\\n"
    for group in stats['Risk factors']:
        latex_str += f"{group} & "
        latex_str += " & ".join([str(stats['Risk factors'][group].get(origin, '-')) 
                                 for origin in origins])
        #latex_str += f" & {stats['Risk factors'][group]['Total']} \\\\\n"
    
    latex_str += f"ED/ES & "
    latex_str += " & ".join([str(stats['Imaging']['ED_or_ES'].get(origin, '-')) 
                         for origin in origins])
    latex_str += f" & {stats['Imaging']['ED_or_ES']['Total']} \\\\\n"


    latex_str += "\\hline\n"
    latex_str += "\\end{tabular}\n\\caption{Population statistics for different datasets.}\n\\end{table}"
    return latex_str


def generate_latex_table_em(stats,  origins=['Emidec']):

    latex_str = "\\begin{table}[ht]\n\\centering\n\\begin{tabular}{lccc|c}\n"
    latex_str += "\\hline\n"
    latex_str += "Parameter & EMIDEC \\\\\n"
    latex_str += "\\hline\n"

    # Démographie
    latex_str += "\\multicolumn{5}{c}{\\textbf{Demographics}} \\\\\n"
    for param in stats['Demographics']:
        latex_str += f"{param} & "
        latex_str += " & ".join([str(stats['Demographics'][param].get(origin, '-')) 
                                 for origin in origins])
        latex_str += f" & {stats['Demographics'][param]['Total']} \\\\\n"


     # Risk factors
    latex_str += "\\hline\n"
    latex_str += "\\multicolumn{5}{c}{\\textbf{Cardiovascular risk factors}} \\\\\n"
    for group in stats['Risk factors']:
        latex_str += f"{group} & "
        latex_str += " & ".join([str(stats['Risk factors'][group].get(origin, '-')) 
                                 for origin in origins])
        latex_str += f" & {stats['Risk factors'][group]['Total']} \\\\\n"
    
    latex_str += f"ED/ES & "
    latex_str += " & ".join([str(stats['Imaging']['ED_or_ES'].get(origin, '-')) 
                         for origin in origins])
    latex_str += f" & {stats['Imaging']['ED_or_ES']['Total']} \\\\\n"


    latex_str += "\\hline\n"
    latex_str += "\\end{tabular}\n\\caption{Population statistics for different datasets.}\n\\end{table}"
    return latex_str
