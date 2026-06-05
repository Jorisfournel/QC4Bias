## In this file, we find functions to analyse the content of 
## a basis dataset (e.g. raw ACDC or M&M folder): name of patients, path to image and mask,
## informations on patients for bias analysis, format of imaging input (nifti, dicom..), 
## time for ED and ES if 4D data.

## From those collected informations, QC4Bias can (1) preprocess accordingly to data format
## for png saving in folders named IM and SEG ; (2) set an experiment by separating the preprocessed images (saved together in IM and SEG)
## into dataset A and B given an attribute, associated group definition if continuous,
## the group to train with, the number of GT in training to start with. Then segmentation model
## is trained on A at step 0, and bias is evaluated by QC models on patients of dataset B where the attribute value is known,
## then QC-based bias evaluation can be itself evaluated by comparing with dataset B patients with known attribute for which
## GT segmentations are available in SEG; finally pseudo-annotations from B's predictions can be added to the training set
## and validation set (from all or particular groups, or even from patients where it is unknown). 


## Fonctions to code: ExtractInfosACDC (Yes), ExtractInfosMM (Yes), ExtractInfosUKBB_GT (Yes), ExtractInfosUKBB (Yes)
## ExtractInfosPheno (Yes), ExtractInfosAPHM (Yes)

import os

import pandas as pd
from glob import iglob, glob
from natsort import natsorted
import nibabel as nib
from time import time as clock

from DSCreation.InformationExtraction.UtilsInfoExtraction import GetCFG, find_patient_path
from DSCreation.DSCreation.DSAnalysis import PathsFromDatasetBasis


def ExtractInfosACDC(root_acdc):
    
    # ACDC dataset only provides patient height, weight and pathological state
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                    'Data_Format_Origin', 'Time_4DNifti', 'ED_or_ES', 'Has_Mask', 'Machine', 'Pathological_Group',
                                    'Age', 'Sex', 'Weight', 'Height', 'Race', 'Number_Slices'])
     
    # Load fields info
    acdc_fields = pd.read_csv(os.path.join(root_acdc, 'Base_100_Magnet.txt'), sep='\t').dropna()


    # Load demographic infos
    meta_acdc = pd.read_excel(os.path.join(root_acdc, 'MICCAI_Poids_Taille_VOK.xlsx')).dropna()
    meta_acdc.loc[(meta_acdc['Sexe (H/F)'] == 'H'), 'Sexe (H/F)'] = 'M'
    meta_acdc.loc[(meta_acdc['Maqgnetic field'] == 1.5), 'Maqgnetic field'] = 'Siemens 1.5T'
    meta_acdc.loc[(meta_acdc['Maqgnetic field'] == 3), 'Maqgnetic field'] = 'Siemens 3T'
    meta_acdc.sort_values('Code MICCAI')

    # We load the folder path of every patient
    sujets = []

    for filename in iglob(root_acdc + '**/patient*/', recursive=True): 
        sujets.append(filename) 
    
    sujets_test, sujets_train = natsorted(sujets)[:50], natsorted(sujets)[50:]
    sujets_ordered = sujets_train + sujets_test

    # We loop over the folder paths, collect infos from cfg file and create one line for ED and another for ES    
    for n, folder_patient in enumerate(sujets_ordered):
       
        
        sex, age, machine = meta_acdc.iloc[n][['Sexe (H/F)', 'Age', 'Maqgnetic field']]

        name = folder_patient.split('/')[-2]
        files = glob(folder_patient + '*')
        cfg = [f for f in files if '.cfg' in f][0]
        cfg = GetCFG(cfg)
        
        frames = [f for f in files if 'frame' in f and '_gt' not in f]
        frames = natsorted([f.split('/')[-1].split('_')[-1].split('.')[0] for f in frames])
        
        for n, frame in enumerate(frames):
              
              if n == 0:
                  time = 'ED'
              else:
                  time = 'ES'
                  
              path_vol = folder_patient + name + '_' + frame 
              path_gt = path_vol + '_gt.nii.gz'
              path_vol = path_vol + '.nii.gz'
              
                           
              df_infos = df_infos.append({'Patient_Name': name + '_' + time, 'DS_Origin': 'ACDC', 'Path_Image_Origin': path_vol, 'ED_or_ES': time,
                             'Path_Mask_Origin': path_gt, 'Data_Format_Origin': '3DNifti', 'Has_Mask': 'GT', 'Machine': machine,'Pathological_Group': cfg['Group'],
                             'Height': cfg['Height'], 'Weight': cfg['Weight'], 'Sex': sex, 'Age': age}, ignore_index=True)
                             
    return df_infos
   

def ExtractInfosMM(root_mm, collect_n_slices=False):
    
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                    'Data_Format_Origin', 'Time_4DNifti', 'ED_or_ES', 'Has_Mask', 'Machine', 'Pathological_Group',
                                    'Age', 'Sex', 'Weight', 'Height', 'Race', 'Number_Slices'])

    df_infos_basis = pd.read_csv(os.path.join(root_mm, 'Updated_Dataset_information.csv')) 
    #hour = clock()

    for i in range(len(df_infos_basis)):
        
        #if i%20 == 0:
        #    print(clock() - hour)
        #    hour = clock()

        patient = df_infos_basis.iloc[i]
        name, group, centre, vendor, pathology, ed, es, sex, height, weight, age, gt = patient[['External code', 'Group', 'Centre', 'VendorName', 'Pathology',
                                                        'ED', 'ES', 'Sex', 'Height', 'Weight', 'Age', 'GT']]
        
        if centre == 6 and vendor == 'Siemens':
            vendor = 'Siemens 1.5T'
        elif centre == 1 and vendor == 'Siemens':
            vendor = 'Siemens 3T'

        paths_patient = glob(root_mm + os.path.join('**', name, '*'), recursive=True)
        
        path_vol = [nii for nii in paths_patient if 'gt' not in nii][0]
        
        if gt:
            path_gt = [nii for nii in paths_patient if 'gt' in nii][0]
        
        for time in ['ED', 'ES']:
        
                t = patient[time]
        
                df_infos = df_infos.append({'Patient_Name': name + '_' + time, 'DS_Origin': 'M&M', 'Path_Image_Origin': path_vol, 'ED_or_ES': time,
                             'Path_Mask_Origin': path_gt, 'Data_Format_Origin': '4DNifti', 'Time_4DNifti': t, 'Has_Mask': 'GT' if gt else None, 'Machine': vendor,'Pathological_Group': pathology, 'Age': age,
                             'Height': height, 'Weight': weight, 'Sex': sex}, ignore_index=True)

    return df_infos


def ExtractInfosUKBB_GT(root_ukbb, metadata_csv_path):

   
    # Charger les métadonnées depuis le fichier CSV
    df_metadata = pd.read_csv(metadata_csv_path)
    df_metadata = df_metadata.dropna()
    df_metadata['eid'] = df_metadata['eid (segmentations)'].astype(int)
    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])
    
    # Boucle sur les lignes du CSV
    for _, row in df_metadata.iterrows():
        
        eid = str(row['eid'])
        sex = row['Sex (0=female,1=male)']
        ethnicity = row['Ethnicity']
        age = row['Age at MRI scanner']
        seg_eid = str(row['eid (segmentations)']) if pd.notnull(row['eid (segmentations)']) else None
        
        # Chemin pour les images ED et ES
        path_ed_image = os.path.join(root_ukbb, 'images', f'SiemensUKBB_{eid}_fr_ED_0000.nii.gz')
        path_es_image = os.path.join(root_ukbb, 'images', f'SiemensUKBB_{eid}_fr_ES_0000.nii.gz')
        path_ed_mask = os.path.join(root_ukbb, 'segmentations', f'SiemensUKBB_{eid}_fr_ED.nii.gz')
        path_es_mask = os.path.join(root_ukbb, 'segmentations', f'SiemensUKBB_{eid}_fr_ES.nii.gz')
        
        # Vérifier l'existence des fichiers
        if os.path.exists(path_ed_image):
            
            # Ajouter les informations pour ED et ES
            for time, path_image, path_mask in zip(['ED', 'ES'], [path_ed_image, path_es_image], [path_ed_mask, path_es_mask]):
                has_mask = os.path.exists(path_ed_mask)
                df_infos = df_infos.append({
                    'Patient_Name': f'{eid}_{time}',
                    'DS_Origin': 'UKBB_GT',
                    'Path_Image_Origin': path_image if os.path.exists(path_image) else None,
                    'Path_Mask_Origin': path_mask if has_mask else None,
                    'Data_Format_Origin': '3DNifti',
                    'ED_or_ES': time,
                    'Has_Mask': 'GT' if has_mask else None,
                    'Machine': 'Siemens',
                    'Pathological_Group': None,  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': age,
                    'Sex': sex,
                    'Weight': None,  # Pas d'information de poids
                    'Height': None,  # Pas d'information de taille
                    'Race': ethnicity,
                }, ignore_index=True)
    
    return df_infos  

def ExtractInfosUKBB_GT(root_ukbb_gt, metadata_csv_path):

   
    # Charger les métadonnées depuis le fichier CSV
    df_metadata = pd.read_csv(metadata_csv_path)
    df_metadata = df_metadata.dropna()
    df_metadata['eid'] = df_metadata['eid (segmentations)'].astype(int)
    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])
    
    # Boucle sur les lignes du CSV
    for _, row in df_metadata.iterrows():
        
        eid = str(row['eid'])
        sex = row['Sex (0=female,1=male)']
        ethnicity = row['Ethnicity']
        age = row['Age at MRI scanner']
        seg_eid = str(row['eid (segmentations)']) if pd.notnull(row['eid (segmentations)']) else None
        
        # Chemin pour les images ED et ES
        path_ed_image = os.path.join(root_ukbb_gt, 'images', f'SiemensUKBB_{eid}_fr_ED_0000.nii.gz')
        path_es_image = os.path.join(root_ukbb_gt, 'images', f'SiemensUKBB_{eid}_fr_ES_0000.nii.gz')
        path_ed_mask = os.path.join(root_ukbb_gt, 'segmentations', f'SiemensUKBB_{eid}_fr_ED.nii.gz')
        path_es_mask = os.path.join(root_ukbb_gt, 'segmentations', f'SiemensUKBB_{eid}_fr_ES.nii.gz')
        
        # Vérifier l'existence des fichiers
        if os.path.exists(path_ed_image):
            
            # Ajouter les informations pour ED et ES
            for time, path_image, path_mask in zip(['ED', 'ES'], [path_ed_image, path_es_image], [path_ed_mask, path_es_mask]):
                has_mask = os.path.exists(path_ed_mask)
                df_infos = df_infos.append({
                    'Patient_Name': f'{eid}_{time}',
                    'DS_Origin': 'UKBB_GT',
                    'Path_Image_Origin': path_image if os.path.exists(path_image) else None,
                    'Path_Mask_Origin': path_mask if has_mask else None,
                    'Data_Format_Origin': '3DNifti',
                    'ED_or_ES': time,
                    'Has_Mask': 'GT' if has_mask else None,
                    'Machine': 'Siemens 1.5T',
                    'Pathological_Group': None,  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': age,
                    'Sex': sex,
                    'Weight': None,  # Pas d'information de poids
                    'Height': None,  # Pas d'information de taille
                    'Race': ethnicity,
                }, ignore_index=True)
    
    return df_infos     

   # ExtractInfosM&M(dataset_path, df_infos)
   # ExtractInfosAPHM(dataset_path, df_infos)                                 
   # ExtractInfosPheno(dataset_path, df_infos) 

def ExtractInfosUKBB(root_ukbb, metadata_csv_path):
    
    # Charger les métadonnées depuis le fichier CSV
    df_metadata = pd.read_csv(metadata_csv_path)
    #df_metadata = df_metadata[df_metadata.iloc[:, -1].isna()]
    
    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])
    
    # Boucle sur les lignes du CSV
    for _, row in df_metadata.iterrows():
        
        eid = str(row['eid'])
        start_eid = eid[:2]
        sex = row['Sex (0=female,1=male)']
        ethnicity = row['Ethnicity']
        age = row['Age at MRI scanner']
        
        patient_path = find_patient_path(root_ukbb, eid)
        
        if not patient_path:
            continue
        
        # Chemin pour les images ED et ES
        path_image = os.path.join(patient_path, "sa.nii.gz")
        path_mask = os.path.join(patient_path, "sa_seg_nnUnet.nii.gz")
        
        # Vérifier l'existence des fichiers
        if os.path.exists(path_image):
            
            time = 'ED'
            has_mask = os.path.exists(path_mask)
            df_infos = df_infos.append({
                    'Patient_Name': f'{eid}_{time}',
                    'DS_Origin': 'UKBB',
                    'Path_Image_Origin': path_image if os.path.exists(path_image) else None,
                    'Path_Mask_Origin': path_mask if has_mask else None,
                    'Data_Format_Origin': '4DNifti',
                    'Time_4DNifti': 0,
                    'ED_or_ES': time,
                    'Has_Mask': 'NN' if has_mask else None,
                    'Machine': 'Siemens 1.5T',
                    'Pathological_Group': None,  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': age,
                    'Sex': sex,
                    'Weight': None,  # Pas d'information de poids
                    'Height': None,  # Pas d'information de taille
                    'Race': ethnicity
                }, ignore_index=True)
    
    return df_infos

def ExtractInfosPheno(root_pheno):
    
    df_metadata = pd.read_csv(os.path.join(root_pheno, 'meta_with_pathology.csv'))
    
    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])
    
    for _, row in df_metadata.iterrows():
        
        name = row['Code Patient']
        age = row["Age à l'inclusion"]
        sex = 'F' if row['SEXE'] == '0.femme' else 'M'
        pathology = row['Pathology']
        ds = 'Pheno'
        data_format = 'PNG Preprocessed'
        time = 'ED'
        
        df_infos = df_infos.append({
                    'Patient_Name': name,
                    'DS_Origin': ds,
                    'Path_Image_Origin': root_pheno,
                    'Data_Format_Origin': data_format,
                    'ED_or_ES': time,
                    'Has_Mask': None,
                    'Machine': 'Siemens 1.5T',
                    'Pathological_Group': pathology,  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': age,
                    'Sex': sex,
                }, ignore_index=True)
        
    return df_infos


    
def ExtractInfosAPHM(root_aphm):
    
    df_groups = pd.read_csv(os.path.join(root_aphm, 'Groups.csv'))
    df_meta = pd.read_excel(os.path.join(root_aphm, 'tableaux-caracteristiques-pargroupe2.xlsx'), sheet_name='OVERALL')
    df_paths = PathsFromDatasetBasis(root_aphm)
    
    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])
    
    for _, row in df_groups.iterrows():
        
        name = row['Name']
        
        if len(name) == 3:
            name = '0' + name
        
        row_meta = df_meta[df_meta['OVERALL (449)'] == name]
        age = row_meta["Age"].values[0]
        sex = row_meta["Male"].values[0]
        weight = row_meta["Poids"].values[0]
        height = row_meta["Taille"].values[0]
        pathology = row['Group']
        ds = 'APHM'
        data_format = 'PNG Preprocessed'
        path_im = '/'.join(df_paths[df_paths['Name'] == name]["path_all"].values[0].split('/')[:-2])
        path_mask = '/'.join(df_paths[df_paths['Name'] == name]["path_seg"].values[0].split('/')[:-2])
        time = 'ED'
        machine = 'Siemens 1.5T'
        
        has_mask = True
        
        df_infos = df_infos.append({
                    'Patient_Name': name,
                    'DS_Origin': ds,
                    'Path_Image_Origin': path_im,
                    'Path_Mask_Origin': path_mask,
                    'Data_Format_Origin': data_format,
                    'ED_or_ES': time,
                    'Has_Mask': 'GT' if has_mask else None,
                    'Machine': machine,
                    'Pathological_Group': pathology,  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': age,
                    'Sex': sex,
                    'Weight': weight, 
                    'Height': height
                }, ignore_index=True)
        
    return df_infos


def ExtractInfosEmidec(root_emidec):

    files_info = natsorted(glob(root_emidec + '*.txt'))[:-1]

    # Créer un DataFrame vide avec les colonnes désirées
    df_infos = pd.DataFrame(columns=['Patient_Name', 'DS_Origin', 'Path_Image_Origin', 'Path_Mask_Origin', 
                                     'Data_Format_Origin', 'ED_or_ES', 'Has_Mask', 'Machine', 
                                     'Pathological_Group', 'Age', 'Sex', 'Weight', 'Height', 
                                     'Race', 'Number_Slices'])

   

    for file in files_info:

        df = pd.read_csv(file, sep=':', encoding='unicode_escape')
        df.index = [col.replace("\xa0", "") for col in list(df.index)]
        df.index = [col[:-1] if col[-1] == ' ' else col for col in list(df.index)]
        name = df.columns[0].replace(' ', '_')

        contour_folder, image_folder = os.path.join(root_emidec, name, 'Contours'), os.path.join(root_emidec, name, 'Images')
        image_path = os.path.join(image_folder, next(os.walk(image_folder))[2][0])
        contour_path = os.path.join(contour_folder, next(os.walk(contour_folder))[2][0])
        
        row = {'Patient_Name': name,
                    'DS_Origin': 'Emidec',
                    'Path_Image_Origin': image_path,
                    'Path_Mask_Origin': contour_path,
                    'Data_Format_Origin': 'Nifti3D',
                    'ED_or_ES': '',
                    'Has_Mask': 'GT',
                    'Machine': 'Siemens 1.5T or 3T',
                    'Pathological_Group': 'Sick' if 'P' in name else 'Healthy',  # Pas d'information sur les pathologies dans l'exemple donné
                    'Age': df.loc['Age'].values[0].replace(' ', ''),
                    'Sex': df.loc['Sex'].values[0].replace(' ', ''),
                    'Weight': '', 
                    'Height': ''
                }
        df = df.T
        
        df = df.drop(['Age', 'Sex'], axis=1)
        row = pd.DataFrame([row])
        row.index = [name]
        df.index = [name]
        
        df = pd.concat([df, row], axis=1)
        df_infos = pd.concat([df_infos, df])
    
    df_infos['Tobacco'] = df_infos['Tobacco'].astype(str)

    return df_infos
     