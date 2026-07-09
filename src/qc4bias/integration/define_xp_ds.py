import pandas as pd



def extract_experience_subsets(df_final, C_exp, c_exp, n_exp, condition_DA, condition_DB, add_DC=0, proportion_DC=0.0):

    # Step 1: Extract df_final_DA with n_exp patients from the C_exp(c_exp) group
    df_final_DA = df_final[(df_final[C_exp].isin(c_exp)) & (df_final['Has_Mask'] == 'GT')]
    
    if condition_DA is not None and condition_DA != "None":
        for axis, group in condition_DA:
            df_final_DA = df_final_DA[df_final_DA[axis].isin(group)]
    
    df_final_DA = df_final_DA.sample(n=n_exp, random_state=42)

    # Step 2: If condition_DB is None, df_final_DB should include all rows not in df_final_DA
    if condition_DB is None or condition_DB == "None":
        
        df_final_DB = df_final.loc[~df_final.index.isin(df_final_DA.index)]
    else:
        df_final_DB = df_final.loc[~df_final.index.isin(df_final_DA.index)]

        for axis, group in condition_DB:
            df_final_DB = df_final_DB[df_final_DB[axis].isin(group)]
            
    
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
