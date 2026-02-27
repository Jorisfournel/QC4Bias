import pandas as pd
from natsort import natsorted
from glob import glob

df_groups = pd.DataFrame(columns=['Name', 'Group', 'On5_Usage'])

groups = ['DCM', 'ETC', 'HCM', 'Healthy']
folders_train = natsorted(glob('../../../Données/QC/Make_Pred/Train_300/*'))[:-1]
folders_test = natsorted(glob('../../../Données/QC/Make_Pred/Test_150/*'))[:-1]

for folder in folders_train + folders_test:
    path_df = glob(folder + '/*')[0]
    df = pd.read_csv(path_df)
    names = list(df['Names'])
    group = [folder.split('/')[-1] for n in range(len(names))]
    if 'Train' in folder:
        usage = ['Train' for n in range(len(names))]
    else:
        usage = ['Test' for n in range(len(names))]
    new_rows_list = [(a,b,c) for (a,b,c) in zip(names, group, usage)]
    # Convert the list of lists to a DataFrame, specifying column names
    new_rows_df = pd.DataFrame(new_rows_list, columns=['Name', 'Group', 'On5_Usage'])

    # Concatenate the new rows DataFrame with the existing DataFrame
    df_groups = pd.concat([df_groups, new_rows_df], ignore_index=True)
    
df_groups.to_csv('/media/fournel/T7/Données/Seg_QC_Bias/Basis_Datasets/Coeur/Groups.csv')
