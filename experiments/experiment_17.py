import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
# On simule ici un fichier d'expérience

import pandas as pd
from glob import glob
from natsort import natsorted
#import plotly.io as pio
#pio.orca.config.use_xvfb = True

from qc4bias.segmentation.generator.tf_generator import get_train_test_generators
from qc4bias.segmentation.training.tf_trainer import train_seg_model
from qc4bias.segmentation.inference.tf_inference import inference_on_dataset

from qc4bias.evaluation.gt_evaluation.scoring import get_GT_metrics

from qc4bias.evaluation.inference.qc_inference import PerformQC, AddSlicePosition

from qc4bias.visualization.plots import SaveMonitoringBoxplots
from qc4bias.mitigation.pseudo_labelling import GeneratePseudoWithQC



# On se place dans les données 

root_df_final = 'Test_Dataset_Final/'

# On charge le tableau associée à la base
df_final = pd.read_csv(os.path.join(root_df_final, 'df_dataset.csv'))
df_final['Path_Patient_DS'] = df_final['Path_Patient_DS'].apply(lambda el: '/'.join(el.split('/')[6:]))

# Modifier les lignes où 'DS_Origin' est 'ACDC' et la machine est 'Siemens'
df_final.loc[(df_final['DS_Origin'] == 'M&M') & (df_final['Machine'] == 'Siemens 1.5T'), 'Machine'] = 'Siemens 3T'

df_final['Sex'] = df_final['Sex'].apply(lambda el: 'F' if el == '0.0' else el)

from qc4bias.integration.define_xp_ds import extract_experience_subsets

# We define an experience 

name_experience = "XP21"

df_final = df_final
bias_axis = 'Pathological_Group'
group_train_DA = 'Healthy'
n_train_DA = 100

folder_exp = os.path.join('Experiments', name_experience)
df_experiment = pd.read_csv(os.path.join(folder_exp, 'df_experiment.csv'))

# condition_DA = lambda df: (df['DS_Origin'] == 'APHM') # On n'entraîne qu'avec des images de l'APHM
# condition_DB = None # Everything that is not in DA goes in DB
# add_DC=1 # We set a dataset to monitor bias evolution with GT annotations
# proportion_DC=0.2 # Proportion of patients from DB with GT to pass into DC


# # We get the corresponding stratification

# df_final_DA, df_final_DB, df_final_DC = extract_experience_subsets(df_final, bias_axis, group_train_DA, n_train_DA, condition_DA, condition_DB, add_DC=1, proportion_DC=0.2)

# df_final_DA['Usage'] = 'DA'
# df_final_DB['Usage'] = 'DB'
# df_final_DC['Usage'] = 'DC'

# df_experiment = pd.concat([df_final_DA, df_final_DB, df_final_DC])

# if True:
#     folder_exp = os.path.join('Experiments', name_experience)
    
#     if not os.path.exists(folder_exp):
#         os.makedirs(folder_exp)

#     df_experiment.to_csv(os.path.join(folder_exp, 'df_experiment.csv'))


# Now we define other experiment parameters


# Segmentation parameters
segmentation_parameters = {}
segmentation_parameters['classes_names'] = ['BG', 'Myo', 'Tra', 'Cav', 'MP']
segmentation_parameters['n_classes'] = 5
segmentation_parameters['batch_size'] = 15
segmentation_parameters['n_epochs_basis'] = 800
segmentation_parameters['adapt_num_epochs'] = False

# Step Monitoring parameters
monitoring_parameters = {}
monitoring_parameters['monitoring_1'] = ['Pathological_Group', 'ED_or_ES', 'DS_Origin', 'Machine']
monitoring_parameters['monitoring_2'] = ['Sex', 'Age_group', 'Weight_group', 'Height_group']

monitoring_parameters['keep_path_groups'] = None#['Healthy', 'HCM', 'MINF', 'DCM', 'ETC']
monitoring_parameters['keep_classes'] = ['DSC Myo', 'DSC Cav+']

# QC parameters
list_model_names = ['Tra', 'MC_1Do_ultbal']

# # Definition of selection criteria for saving pseudo labels from DB
# criteria = {'3D_in': {'DSC Myo': ["sup", 0.86], 'MVSF Myo': ["inf", 0.1], 
#                       'DSC Cav+': ["sup", 0.92], 'MVSF Cav+': ["inf", 0.1],
#                             'DSC Tra': ["sup", 0.61], 'MVSF Tra': ["inf", 0.25],
#                            'DSC MP': ["sup", 0.78], 'MVSF MP': ["inf", 0.15]},
#              '2D_in': {'DSC Myo': ["sup", 0.88], 'MVSF Myo': ["inf", 0.08], 
#                       'DSC Cav+': ["sup", 0.93], 'MVSF Cav+': ["inf", 0.08],
#                             'DSC Tra': ["sup", 0.62], 'MVSF Tra': ["inf", 0.2],
#                            'DSC MP': ["sup", 0.78], 'MVSF MP': ["inf", 0.15]},      
#             '2D_out':{'DSC Myo': ["sup", 0.85], 'MVSF Myo': ["inf", 0.15], 
#                       'DSC Cav+': ["sup", 0.8], 'MVSF Cav+': ["inf", 0.15],
#                      'DSC Tra': ["sup", 0.62], 'MVSF Tra': ["inf", 0.2],},
#                       #'SD MVSF Myo': ["sup", 0.08]},
#                'Groups': ['Healthy'],
#                'DS_Origin': ['APHM', 'Pheno'],
#                  'gap HCM': 0.005}

# Definition of selection criteria for saving pseudo labels from DB
criteria = {'3D_in': {'DSC Myo': ["sup", 0.86], 'MVSF Myo': ["inf", 0.1], 
                      'DSC Cav+': ["sup", 0.92], 'MVSF Cav+': ["inf", 0.1],
                            'DSC Tra': ["sup", 0.61], 'MVSF Tra': ["inf", 0.25],
                           'DSC MP': ["sup", 0.78], 'MVSF MP': ["inf", 0.15]},
             '2D_in': {'DSC Myo': ["sup", 0.9], 'MVSF Myo': ["inf", 0.08], 
                      'DSC Cav+': ["sup", 0.92], 'MVSF Cav+': ["inf", 0.08],
                            'DSC Tra': ["sup", 0.6], 'MVSF Tra': ["inf", 0.2],
                           'DSC MP': ["sup", 0.75], 'MVSF MP': ["inf", 0.15]},      
            '2D_out':{'DSC Myo': ["sup", 0.87], 'MVSF Myo': ["inf", 0.15], 
                      'DSC Cav+': ["sup", 0.90], 'MVSF Cav+': ["inf", 0.15],
                     'DSC Tra': ["sup", 0.6], 'MVSF Tra': ["inf", 0.2]},
                      #'SD MVSF Myo': ["sup", 0.08]},
               'Groups': ['Healthy'],
               'DS_Origin': ['APHM', 'M&M', 'Pheno'],
                 'gap HCM': 0.005}

# Definition of selection criteria for saving pseudo labels from DB
criteria = {'3D_in': {'DSC Myo': ["sup", 0.86], 'MVSF Myo': ["inf", 0.1], 
                      'DSC Cav+': ["sup", 0.92], 'MVSF Cav+': ["inf", 0.1],
                            'DSC Tra': ["sup", 0.61], 'MVSF Tra': ["inf", 0.25],
                           'DSC MP': ["sup", 0.78], 'MVSF MP': ["inf", 0.15]},
             '2D_in': {'DSC Myo': ["sup", 0.88], 'MVSF Myo': ["inf", 0.08], 
                      'DSC Cav+': ["sup", 0.93], 'MVSF Cav+': ["inf", 0.08],
                            'DSC Tra': ["sup", 0.62], 'MVSF Tra': ["inf", 0.2],
                           'DSC MP': ["sup", 0.78], 'MVSF MP': ["inf", 0.15]},      
            '2D_out':{'DSC Myo': ["sup", 0.85], 'MVSF Myo': ["inf", 0.15], 
                      'DSC Cav+': ["sup", 0.8], 'MVSF Cav+': ["inf", 0.15],
                     'DSC Tra': ["sup", 0.62], 'MVSF Tra': ["inf", 0.2],},
                      #'SD MVSF Myo': ["sup", 0.08]},
               'Groups': ['Healthy'],
               'DS_Origin': ['APHM', 'M&M', 'Pheno'],
                 'gap HCM': 0.005,
                 'gap ES': 0.012}


#def full_procedure(name_experiment, df_experiment, bias_axis, group_train_DA, n_classes, num_trainings=5, hp_max_ratio=False, fine_tune_previous=False, adapt_num_epochs=False,
#    batch_size=10, n_epochs_basis, list_model_names = 'MC', criteria= {}, n_max_filtering=0, level_filtering='2D'):

num_trainings = 10
hp_max_ratio = False

if True:
    
    folder_exp = os.path.join('Experiments', name_experience)
    classes_names = segmentation_parameters['classes_names'] 
    n_classes = segmentation_parameters['n_classes'] 
    batch_size= segmentation_parameters['batch_size'] 
    n_epochs_basis= segmentation_parameters['n_epochs_basis'] 
    adapt_num_epochs= segmentation_parameters['adapt_num_epochs']
    
    for k in range(2, num_trainings + 1):
       # 
        #if k < 3:
        #    continue
        # If not the first training step (with no pseudo labels), load the dataframe with existing pseudo labels in previous training step folder
        print(k)
        if k > 1:

            folder_previous_steps = natsorted(glob(os.path.join(folder_exp, name_experience + "_Training_*" )))
            folder_previous_step = folder_previous_steps[k-2]
            df_current_pseudo = pd.read_csv(os.path.join(folder_previous_step, "df_pseudo_labels.csv"))
            df_current_pseudo['Root_Pred'] = df_current_pseudo['Step'].apply(lambda el: os.path.join(folder_previous_steps[el-1], 'Predictions_DB_DC'))
        else:
            df_current_pseudo = pd.DataFrame()#TODO définir colonnes)
        
        
        # Get generators : training combines images with GT annotations and those with qc-validated pseudo_annotations
        train_gen, val_gen, n_gt_human, n_gt_pseudo = get_train_test_generators(df_experiment, df_current_pseudo, bias_axis, group_train_DA, n_classes, batch_size, hp_max_ratio=hp_max_ratio)
        
        # Create folder for current step
        id_current_step = name_experience + "_Training_" + str(k) + '_GT_' + str(n_gt_human) + '_PL_' + str(n_gt_pseudo)
        
        folder_current_step = os.path.join(folder_exp, id_current_step)
        
        # Prepare the folder to receive the predictions on DB and DC                                        
        if not os.path.exists(folder_current_step):
            os.makedirs(os.path.join(folder_current_step, 'Predictions_DB_DC'))
            os.makedirs(os.path.join(folder_current_step, 'Weights'))
            os.makedirs(os.path.join(folder_current_step, 'Plots', 'Step_Monitoring'))
            os.makedirs(os.path.join(folder_current_step, 'Quality'))

        # TODO Make profile of training set appear somewhere
        #break
        if adapt_num_epochs:
            print(train_gen.__len__())
            num_epochs = int((n_epochs_basis * n_gt_human / batch_size) / train_gen.__len__()) # Very task dependent 
        else:
            num_epochs = n_epochs_basis
        
        print("Experiment :", name_experience, "; Procedure step number :", k ,"; Number of epochs: ", num_epochs)

        # Define CNN object, compile with loss & optimizer
        if k > 0:
           seg_model = train_seg_model(folder_current_step, train_gen, val_gen, n_classes, num_epochs)
        
            #inference_on_dataset(df_experiment[df_experiment['Usage'] == 'DB'])
           inference_on_dataset(seg_model, df_experiment[df_experiment['Usage'] != 'DA'], os.path.join(folder_current_step, 'Predictions_DB_DC')) 

           # Compute GT metrics where there is. We will analyze everything when QC will also be available.
           df_experiment_nonDA = df_experiment[df_experiment['Usage'] != 'DA']
           df_experiment_nonDA_GT = df_experiment_nonDA[df_experiment_nonDA['Has_Mask'] == 'GT']
           metrics_2D, metrics_3D = get_GT_metrics(folder_current_step, df_experiment_nonDA_GT,classes_names)
        
           # Perform QC on DB and DC
           qc_2D, qc_3D = PerformQC(list_model_names, df_experiment[df_experiment['Usage'] != 'DA'], folder_current_step)

        else:

            print('Here')
            # Compute GT metrics where there is. We will analyze everything when QC will also be available.
            df_experiment_nonDA = df_experiment[df_experiment['Usage'] != 'DA']
            df_experiment_nonDA_GT = df_experiment_nonDA[df_experiment_nonDA['Has_Mask'] == 'GT']
            metrics_2D, metrics_3D = get_GT_metrics(folder_current_step, df_experiment_nonDA_GT,classes_names)
            
            # Perform QC on DB and DC
            qc_2D, qc_3D = PerformQC(list_model_names, df_experiment[df_experiment['Usage'] != 'DA'], folder_current_step)


        metrics_2D = AddSlicePosition(metrics_2D, column = 'names')
        qc_2D = AddSlicePosition(qc_2D, column = 'Path')

        # What do we need here ? (1) Easy step visualisation: (a) Step monitoring boxplots to easily see how things are for this step

        folder_save = os.path.join(folder_current_step, 'Plots', 'Step_Monitoring')
        SaveMonitoringBoxplots(qc_2D.copy(), qc_3D.copy(), metrics_2D.copy(), metrics_3D.copy(), monitoring_parameters.copy(), folder_save, equalize_GT_QC=True)
        
        df_pseudo = GeneratePseudoWithQC(k, qc_2D, qc_3D, criteria, df_current_pseudo, folder_current_step, n_max_filtering=0, level_filtering='2D', delete_parameters = {'do': True, 'rate': 0.5, 'delay': 6})
        