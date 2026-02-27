import os
import pandas as pd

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
    

    
