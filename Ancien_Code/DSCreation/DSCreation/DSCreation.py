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


import pandas as pd

def extract_experience_subsets(df_final, C_exp, c_exp, n_exp, condition_DA, condition_DB, add_DC=0, proportion_DC=0.0):

    
    # Step 1: Extract df_final_DA with n_exp patients from the C_exp(c_exp) group
    df_final_DA = df_final[(df_final[C_exp] == c_exp) & (df_final['Has_Mask'] == 'GT')]

    if condition_DA is not None:
        df_final_DA = df_final_DA[~condition_DA(df_final_DA)]
        
    df_final_DA = df_final_DA.sample(n=n_exp, random_state=42)

    # Step 2: If condition_DB is None, df_final_DB should include all rows not in df_final_DA
    if condition_DB is None:
        df_final_DB = df_final.loc[~df_final.index.isin(df_final_DA.index)]
    else:
        df_final_DB = df_final.loc[~df_final.index.isin(df_final_DA.index) & condition_DB(df_final)]
    
    
    if df_final_DB.empty:
        # If df_final_DB is empty, return df_final_DA and empty df_final_DB
        if add_DC == 1:
            return df_final_DA, df_final_DB, pd.DataFrame(columns=df_final.columns)
        else:
            return df_final_DA, df_final_DB, pd.DataFrame(columns=df_final.columns)

    # If add_DC == 1, extract df_final_DC
    if add_DC == 1:
        # Step 3: Extract df_final_DC with patients that are not in df_final_DA or df_final_DB and have Has_Mask = 'GT'
        df_final_DC = df_final_DB[df_final_DB['Has_Mask'] == 'GT']
        
        # Step 4: Determine the number of patients to move to df_final_DC based on proportion_DC
        df_final_DC_groups = df_final_DC.groupby(C_exp)
        
        df_final_DC_list = []
        
        for group, df_group in df_final_DC_groups:
            num_to_select = int(proportion_DC * len(df_group))
            df_final_DC_list.append(df_group.sample(n=num_to_select, random_state=42))
        
        df_final_DC = pd.concat(df_final_DC_list)
        
        # Update df_final_DB to exclude the patients moved to df_final_DC
        df_final_DB = df_final_DB.loc[~df_final_DB.index.isin(df_final_DC.index)]
        
        return df_final_DA, df_final_DB, df_final_DC
    
    return df_final_DA, df_final_DB, pd.DataFrame(columns=df_final.columns)

# Example of how to use the function
# Define the condition_DB as a lambda function
#condition_DB = lambda df: (df['Pathological_Group'] == 'NOR')

#condition_DA = lambda df: (df['DS_Origin'] == 'APHM') 
                          
#condition_DB = None

#df_final_DA, df_final_DB, df_final_DC = extract_subsets(df_final, 'Pathological_Group', 'Healthy', 100, condition_DA, condition_DB, add_DC=1, proportion_DC=0.2)
