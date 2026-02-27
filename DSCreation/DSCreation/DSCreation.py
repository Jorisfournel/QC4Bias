## Ici on intègre InformationExtraction et TransformToPng
import pandas as pd
import os 
from DSCreation.TransformToPng.TransformToPng import PNGtoPNG, NiftitoPNG



#root_ds_final = '/media/fournel/T7/Données/Seg_QC_Bias/Clean_Dataset_Final'

def CreateQC4BiasDataset(df_infos, root_ds_final):    
    
    df_final = pd.DataFrame()

    for _, row in df_infos.iterrows():
        
        # Prepare the patient folder in the final dataset before saving
        #name = row['Patient_Name']
        #future_patient_folder = os.path.join(root_ds_final, row['DS_Origin'], name)
        #row['Path_Patient_DS'] = future_patient_folder
    
        #if os.path.exists(future_patient_folder):
        #    continue
        
        data_format = row['Data_Format_Origin']
        if data_format != 'PNG Preprocessed' and not row['Has_Mask']:
            print(row['Patient_Name'], " has no mask or prediction to crop around from")
            continue

        if data_format == 'PNG Preprocessed':
            row = PNGtoPNG(row, root_ds_final)
        else:
            row = NiftitoPNG(row, root_ds_final)
        
        if _ == 0:
            df_final = pd.DataFrame(dict(row), index=[1])
        else:
            df_final = df_final.append(dict(row), ignore_index=True)
        
        print(row['Patient_Name'], ' saved')
        

     # Harmonize weight scale and sex variable
    df_final['Height'] = df_final['Height'].astype(float).apply(lambda el: el* 100 if el < 20 else el)
    df_final['Weight'] = df_final['Weight'].astype(float) 
    df_final['Sex'] = df_final['Sex'].apply(lambda el: 'F' if el == '0.0' else el)

    # Group together pathologies   
    df_final['Pathological_Group'] = df_final['Pathological_Group'].apply(lambda el: 'Healthy' if el == 'NOR' else el)
    df_final['Pathological_Group'] = df_final['Pathological_Group'].apply(lambda el: 'HCM' if el == 'CMH' else el)
    
    # Create some categorical groups for continuous variables with quantiles
    
    df_final['Age_group'], age_bins = pd.qcut(df_final['Age'], q=4, retbins=True)
    df_final['Age_group'] = df_final['Age_group'].apply(lambda x: f"Groupe {x.left:.1f} - {x.right:.1f}")

    df_final['Weight_group'], weight_bins = pd.qcut(df_final['Weight'], q=4, retbins=True)
    df_final['Weight_group'] = df_final['Weight_group'].apply(lambda x: f"Groupe {x.left:.1f} - {x.right:.1f}")

    df_final['Height_group'], height_bins = pd.qcut(df_final['Height'], q=4, retbins=True)
    df_final['Height_group'] = df_final['Height_group'].apply(lambda x: f"Groupe {x.left:.1f} - {x.right:.1f}")
    
    # Save the sheet
    df_final.to_csv(os.path.join(root_ds_final, 'df_dataset.csv'))
    
    return df_final