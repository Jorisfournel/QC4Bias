
import os
import pandas as pd


def load_previous_step_QC(folder_previous_step, suffix_qc= 'Mix', add_bias=False, UKBB=False):

    metrics_2D = pd.read_csv(os.path.join(folder_previous_step, 'metrics_2D.csv'))
    metrics_3D = pd.read_csv(os.path.join(folder_previous_step, 'metrics_3D.csv'))

    qc_2D = pd.read_csv(os.path.join(folder_previous_step, 'QC_2D' + suffix_qc + '.csv'))
    qc_3D = pd.read_csv(os.path.join(folder_previous_step, 'QC_3D' + suffix_qc + '.csv'))

    columns_2D = qc_2D.columns
    columns_2D = [col.replace('_x', '') for col in columns_2D]
    qc_2D.columns = columns_2D

    columns_3D = qc_3D.columns
    columns_3D = [col.replace('_x', '') for col in columns_3D]
    qc_3D.columns = columns_3D

    #qc_2D, qc_3D = PreprocessQCTables(qc_2D, qc_3D, add_bias, UKBB)
    #metrics_2D, metrics_3D = PreprocessGTTables(metrics_2D, metrics_3D, UKBB)

    return qc_2D, qc_3D, metrics_2D, metrics_3D

def prepare_metadata(df, monitoring_parameters):
    
    if len(monitoring_parameters['replace_fcts']) != 0:
        for key in monitoring_parameters['replace_fcts'].keys():
            value = monitoring_parameters['replace_fcts'][key]
            df[key] = df[key].map(value)

    df = df.rename(columns=monitoring_parameters['replace'])
    
    return df


from qc4bias.visualization.bias_analysis import run_segmentation_analysis, plot_all_two_models_radars_segmentation
import os


def GeneratePlotsBias(metrics, monitoring_parameters, output_dir, y_lim=(0.1,1), show_legend= False, font_size=40, compare=True):
    
    # ── Config partagée ────────────────────────────────────────────────────────────
    SELECTED_FACTORS = monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2']

    BASE = dict(
        output_base_dir  = output_dir,
        score_col  = monitoring_parameters['keep_classes'][0],
        selected_factors = SELECTED_FACTORS,
        min_group_size = 5,
        n_bins = 4,
        font_size =font_size,
        y_lim  = y_lim,
        generate_boxplots = True,
        show_factor_name = True,   # False → retire le nom du facteur en gras
        show_metric_value = False,  # True  → affiche la valeur métrique après chaque sous-groupe
        show_subgroup_names = True,
        show_title = False,
        show_legend = show_legend,
        show_metric=False
    )

    if "qc_3D" in metrics.keys():
        # ── 1) Analyse individuelle – QC 2D et QC 3D ────────────────────────────────────────
        config_qc_3D = {**BASE,
            'experiment_name': 'QC_3D',
            'df'  :  metrics['qc_3D'],
        }

        out_qc_3D = run_segmentation_analysis(config_qc_3D)
        bias_qc_3D = out_qc_3D['bias_results']

        metrics['qc_3D'] = out_qc_3D['df']

        # ── 1) Analyse individuelle – QC 2D et QC 3D ────────────────────────────────────────
    if "qc_2D" in metrics.keys():
        config_qc_2D = {**BASE,
            'experiment_name': 'QC_2D',
            'df'  :  metrics['qc_2D'],
            'font_size': 35,
        }

        out_qc_2D = run_segmentation_analysis(config_qc_2D)
        bias_qc_2D = out_qc_2D['bias_results']
        metrics['qc_2D'] = out_qc_2D['df']

    if "metrics_3D" in metrics.keys():

        config_metrics_3D = {**BASE,
            'experiment_name': 'metrics_3D',
            'df'  :  metrics['metrics_3D'],
        }

        out_metrics_3D = run_segmentation_analysis(config_metrics_3D)
        bias_metrics_3D = out_metrics_3D['bias_results']
        metrics['metrics_3D'] = out_metrics_3D['df']

    if "metrics_2D" in metrics.keys():

            # ── 1) Analyse individuelle – metrics 2D et metrics 3D ────────────────────────────────────────
        config_metrics_2D = {**BASE,
            'experiment_name': 'metrics_2D',
            'df'  :  metrics['metrics_2D'],
            'font_size': 35,
        }

        out_metrics_2D = run_segmentation_analysis(config_metrics_2D)
        bias_metrics_2D = out_metrics_2D['bias_results']
        metrics['metrics_2D'] = out_metrics_2D['df']

        if compare:

            if "qc_3D" in metrics.keys() and "metrics_3D" in metrics.keys():
                for out, bias, config in [
                    [out_qc_3D, bias_qc_3D, config_qc_3D],
                ]:
                    for out_comp, bias_comp, config_comp in [[out_metrics_3D, bias_metrics_3D, config_metrics_3D]]:
                        
                        plot_all_two_models_radars_segmentation(
                            bias_results_A = bias_comp,
                            bias_results_B = bias,
                            config         = config_comp,      
                            name_A         = config_comp['experiment_name'].replace('_', ' ').replace('metrics', 'GT'),
                            name_B         = config['experiment_name'].replace('_', ' '),
                            path_save      = os.path.join(output_dir, config_comp['experiment_name']+'vs'+config['experiment_name']),
                            ylim           = [0.1,1],
                            font_size = font_size+10,
                            show_title=True,
                        )

            if "qc_2D" in metrics.keys() and "metrics_2D" in metrics.keys():
                for out, bias, config in [
                    [out_qc_2D, bias_qc_2D, config_qc_2D],
                ]:
                    for out_comp, bias_comp, config_comp in [[out_metrics_2D, bias_metrics_2D, config_metrics_2D]]:
                        
                        plot_all_two_models_radars_segmentation(
                            bias_results_A = bias_comp,
                            bias_results_B = bias,
                            config         = config_comp,      
                            name_A         = config_comp['experiment_name'].replace('_', ' ').replace('metrics', 'GT'),
                            name_B         = config['experiment_name'].replace('_', ' '),
                            path_save      = os.path.join(output_dir, config_comp['experiment_name']+'vs'+config['experiment_name']),
                            ylim           = [0.1,1],
                            font_size = font_size + 5,
                            show_title=True,
                        )
                        
    return metrics



def CompareBias(metrics, monitoring_parameters, output_dir, y_lim=(0.1,1), font_size=40, show_legend = False, compare=True):
    
    # ── Config partagée ────────────────────────────────────────────────────────────
    SELECTED_FACTORS = monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2']

    BASE = dict(
        output_base_dir  = output_dir,
        score_col  = monitoring_parameters['keep_classes'][0],
        selected_factors = SELECTED_FACTORS,
        min_group_size = 5,
        n_bins = 4,
        font_size =font_size,
        y_lim  = y_lim,
        generate_boxplots = True,
        show_factor_name = True,   # False → retire le nom du facteur en gras
        show_metric_value = False,  # True  → affiche la valeur métrique après chaque sous-groupe
        show_subgroup_names = True,
        show_title = False,
        show_legend = show_legend,
        show_metric=False
    )

    if "m1" in metrics.keys():
        # ── 1) Analyse individuelle – QC 2D et QC 3D ────────────────────────────────────────
        config_m1 = {**BASE,
            'experiment_name': 'Model 1',
            'df'  :  metrics['m1'],
        }

        out_m1 = run_segmentation_analysis(config_m1)
        bias_m1 = out_m1['bias_results']

        metrics['m1'] = out_m1['df']

        # ── 1) Analyse individuelle – QC 2D et QC 3D ────────────────────────────────────────
    if "m2" in metrics.keys():
        # ── 1) Analyse individuelle – QC 2D et QC 3D ────────────────────────────────────────
        config_m2 = {**BASE,
            'experiment_name': 'Model 2',
            'df'  :  metrics['m2'],
        }

        out_m2 = run_segmentation_analysis(config_m2)
        bias_m2 = out_m2['bias_results']

        metrics['m2'] = out_m2['df']

    
        if compare:

            if "m1" in metrics.keys() and "m2" in metrics.keys():
                for out, bias, config in [
                    [out_m1, bias_m1, config_m1],
                ]:
                    for out_comp, bias_comp, config_comp in [[out_m2, bias_m2, config_m2]]:
                        
                        plot_all_two_models_radars_segmentation(
                            bias_results_A = bias_comp,
                            bias_results_B = bias,
                            config         = config_comp,      
                            name_A         = config_comp['experiment_name'].replace('_', ' ').replace('metrics', 'GT'),
                            name_B         = config['experiment_name'].replace('_', ' '),
                            path_save      = os.path.join(output_dir, config_comp['experiment_name']+'vs'+config['experiment_name']),
                            ylim           = [0.1,1],
                            font_size = font_size+10,
                            show_title=True,
                        )

            
                        
    return metrics
