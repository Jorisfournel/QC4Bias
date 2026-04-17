"""
Visualization utilities for QC4Bias experiment results.

Provides stratified boxplots, concatenated comparison plots,
and statistical tables comparing QC predictions vs GT metrics.
"""

import os
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.table as tbl
from scipy.stats import mannwhitneyu
from PIL import Image, ImageDraw, ImageFont


def EqualizeQCGT(qc_2D, qc_3D, metrics_2D, metrics_3D):
    """Filter QC and GT dataframes to keep only common patients/slices."""

    qc_3D_GT = qc_3D[qc_3D['Has_Mask'] == 'GT']
    qc_2D_GT = qc_2D[qc_2D['Has_Mask'] == 'GT']

    qc_3D_GT = qc_3D[qc_3D.Patient_Name.isin(metrics_3D.Patient_Name)]
    qc_2D_GT = qc_2D[qc_2D.Path.isin(metrics_2D.names)]

    metrics_3D = metrics_3D[metrics_3D.Patient_Name.isin(qc_3D.Patient_Name)]
    metrics_2D = metrics_2D[metrics_2D.names.isin(qc_2D.Path)]

    qc_2D_GT = qc_2D_GT.sort_values('Path')
    metrics_2D = metrics_2D.sort_values('names')

    qc_3D_GT = qc_3D_GT.sort_values('Patient_Name')
    metrics_3D = metrics_3D.sort_values('Patient_Name')

    return qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D


def SaveMonitoringBoxplots(qc_2D, qc_3D, metrics_2D, metrics_3D,
                            monitoring_parameters, folder_save,
                            equalize_GT_QC=True, font_size=14):
    """Generate and save monitoring boxplots for 2D and 3D results."""

    if equalize_GT_QC:
        qc_2D_GT, qc_3D_GT, metrics_2D, metrics_3D = EqualizeQCGT(
            qc_2D, qc_3D, metrics_2D, metrics_3D)

    print(metrics_3D.columns, qc_3D.columns)
    monitoring_parameters['monitoring'] = monitoring_parameters['monitoring_1']
    generate_concatenated_plots(
        qc_3D_GT, metrics_3D, monitoring_parameters,
        '3D_biases_1', folder_save, only_aphm=False, font_size=font_size)

    monitoring_parameters['monitoring'] = (
        monitoring_parameters['monitoring_1'] + monitoring_parameters['monitoring_2'])
    table = generate_statistical_tables(
        '3D', qc_3D_GT, metrics_3D, monitoring_parameters,
        save_folder=folder_save)
    print(table)

    monitoring_parameters['monitoring'] = ['Slice_Position']
    qc_2D_GT = qc_2D_GT.sort_values('Slice_Position')
    metrics_2D = metrics_2D.sort_values('Slice_Position')

    generate_concatenated_plots(
        qc_2D_GT, metrics_2D, monitoring_parameters,
        '2D_QC_DB_GT', folder_save, only_aphm=False, font_size=font_size)
    generate_statistical_tables(
        '2D', qc_2D_GT, metrics_2D, monitoring_parameters,
        save_folder=folder_save)


def stratify_and_plot(dataframe, stratify_column, title_prefix,
                      keep_groups=None, keep_classes=None,
                      class_rename_map=None, slice_position_names=None,
                      save_path="boxplot.png", font_size=14):
    """
    Generate stratified boxplots.

    Parameters
    ----------
    dataframe : pd.DataFrame
    stratify_column : str — column to stratify by
    title_prefix : str — 'QC' or 'GT'
    keep_groups : list[str] or None
    keep_classes : list[str] or None — DSC column names to plot
    class_rename_map : dict or None — rename DSC columns for display
        (e.g. {'DSC class1': 'Myocardium'})
    slice_position_names : dict or None — rename slice positions
        (e.g. {1: 'Basal', 5: 'Middle', 9: 'Apex'})
    """
    if class_rename_map is None:
        class_rename_map = {}
    if slice_position_names is None:
        slice_position_names = {}

    # Drop rows with missing stratification values
    dataframe = dataframe.dropna(subset=[stratify_column])

    if keep_groups:
        dataframe = dataframe[dataframe[stratify_column].isin(keep_groups)]
    if keep_classes:
        # Drop DSC columns not in keep_classes
        all_dsc_cols = [c for c in dataframe.columns if c.startswith('DSC ')]
        cols_to_drop = [c for c in all_dsc_cols if c not in keep_classes]
        dataframe = dataframe.drop(columns=cols_to_drop, errors='ignore')

    dataframe = dataframe[dataframe[stratify_column] != '']

    melted_df = dataframe.melt(
        id_vars=[stratify_column],
        value_vars=keep_classes,
        var_name='Class',
        value_name='Dice Score')

    # Apply class renaming
    if class_rename_map:
        melted_df['Class'] = melted_df['Class'].replace(class_rename_map)

    # Slice position: use gradient colour scale
    if stratify_column == 'Slice_Position':
        color_scale = px.colors.sequential.Viridis
        fig = px.box(melted_df, x='Class', y='Dice Score',
                     color=stratify_column,
                     title=f'{stratify_column} - {title_prefix}',
                     range_y=[0, 1],
                     color_discrete_sequence=color_scale, points=False)

        if slice_position_names:
            newnames = {str(k): v for k, v in slice_position_names.items()}
            fig.for_each_trace(lambda t: t.update(
                name=newnames.get(t.name, t.name),
                legendgroup=newnames.get(t.name, t.name),
                hovertemplate=t.hovertemplate.replace(
                    t.name, newnames.get(t.name, t.name))
            ))
    else:
        fig = px.box(melted_df, x='Class', y='Dice Score',
                     color=stratify_column,
                     title=f'{stratify_column} - {title_prefix}',
                     range_y=[0.4, 1])

    fig.update_layout(legend_title_text=None, title_font_size=14)
    fig.update_layout(
        title={'font_size': font_size + 12},
        xaxis_title={'font_size': font_size},
        yaxis_title={'font_size': font_size},
        legend_title={'font_size': font_size},
        font=dict(size=font_size))

    stratify_column_formatted = stratify_column.replace('_', ' ')

    if 'QC' in title_prefix:
        fig.update_layout(
            xaxis_title='Anatomical Region',
            yaxis_title='Predicted Dice Score',
            title={
                'text': (f'<b>{stratify_column_formatted}</b>'
                         '<br><span style="font-size: 25px;">Predicted Bias</span>'),
                'y': 0.95, 'x': 0.5,
                'xanchor': 'center', 'yanchor': 'top'})
    else:
        fig.update_layout(
            xaxis_title='Anatomical Region',
            yaxis_title='Real Dice Score',
            title={
                'text': '<b></b><br><span style="font-size: 25px;">Real Bias</span>',
                'y': 0.95, 'x': 0.5,
                'xanchor': 'center', 'yanchor': 'top'})

    fig.write_image(save_path, scale=5)
    return save_path


def generate_concatenated_plots(qc_metrics, gt_metrics, monitoring_parameters,
                                 suffix, save_folder, only_aphm=False,
                                 equalize_GT_QC=True, font_size=14,
                                 filter_column=None, filter_value=None):
    """
    Generate paired QC/GT boxplots for each monitoring parameter,
    then concatenate them into a single image.

    Parameters
    ----------
    filter_column : str or None — column to filter on (replaces hardcoded 'DS_Origin')
    filter_value : str or None — value to filter for
    """
    image_paths = []
    monitorings = monitoring_parameters['monitoring']
    keep_path_groups = monitoring_parameters['keep_path_groups']
    keep_classes = monitoring_parameters['keep_classes']
    class_rename_map = monitoring_parameters.get('class_rename_map', None)
    slice_position_names = monitoring_parameters.get('slice_position_names', None)

    for monitor in monitorings:
        dataframe_qc = qc_metrics.copy()
        dataframe_gt = gt_metrics.copy()

        if monitor == 'Pathological_Group':
            keep_groups = keep_path_groups
            if only_aphm and filter_column and filter_value:
                dataframe_qc = dataframe_qc[dataframe_qc[filter_column] == filter_value]
                dataframe_gt = dataframe_gt[dataframe_gt[filter_column] == filter_value]
        else:
            keep_groups = None

        save_path_qc = os.path.join(save_folder, f'{monitor}_QC_{suffix}.png')
        stratify_and_plot(
            dataframe_qc, monitor, title_prefix='QC',
            keep_groups=keep_groups, keep_classes=keep_classes,
            class_rename_map=class_rename_map,
            slice_position_names=slice_position_names,
            save_path=save_path_qc, font_size=font_size)
        image_paths.append(save_path_qc)

        if equalize_GT_QC:
            save_path_gt = os.path.join(save_folder, f'{monitor}_GT_{suffix}.png')
            stratify_and_plot(
                dataframe_gt, monitor, title_prefix='GT',
                keep_groups=keep_groups, keep_classes=keep_classes,
                class_rename_map=class_rename_map,
                slice_position_names=slice_position_names,
                save_path=save_path_gt, font_size=font_size)
            image_paths.append(save_path_gt)

    # Dynamic concatenation of images
    images = [Image.open(x) for x in image_paths]
    widths, heights = zip(*(i.size for i in images))

    columns = min(4, len(images) // 2)
    rows = (len(images) + columns - 1) // columns

    max_width = max(widths)
    max_height = max(heights)

    total_width = columns * max_width
    total_height = rows * max_height
    concatenated_image = Image.new('RGB', (total_width, total_height), "white")

    draw = ImageDraw.Draw(concatenated_image)

    for idx, img in enumerate(images):
        monitor_index = idx // 2
        x_offset = (monitor_index % columns) * max_width
        y_offset = (monitor_index // columns) * 2 * max_height + (idx % 2) * max_height
        concatenated_image.paste(img, (x_offset, y_offset))
        draw.line([(x_offset, 0), (x_offset, total_height)], fill="black", width=5)

    final_save_path = os.path.join(save_folder, f'concatenated_plots_{suffix}.png')
    concatenated_image.save(final_save_path)

    for image_path in image_paths:
        os.remove(image_path)

    return final_save_path


def generate_statistical_tables(level, qc_metrics, gt_metrics,
                                 monitoring_parameters, save_folder,
                                 metric_column=None):
    """
    Generate statistical comparison tables for each monitoring parameter.

    Parameters
    ----------
    metric_column : str or None — column for comparison (default: first DSC column found)
    """
    monitorings = monitoring_parameters['monitoring']

    if metric_column is None:
        # Auto-detect: use first 'DSC class' column found (skip class0/BG)
        dsc_cols = [c for c in qc_metrics.columns if c.startswith('DSC ')]
        metric_column = dsc_cols[1] if len(dsc_cols) > 1 else dsc_cols[0]

    tables = {}
    num_tables = len(monitorings)
    fig, axs = plt.subplots(num_tables, 1,
                             figsize=(10, 2 * num_tables),
                             constrained_layout=True)

    if num_tables == 1:
        axs = [axs]

    for i, monitor in enumerate(monitorings):
        table = pd.DataFrame(columns=qc_metrics[monitor].unique(),
                             index=['QC', 'GT'])

        for group in qc_metrics[monitor].unique():
            qc_group = qc_metrics[qc_metrics[monitor] == group]
            gt_group = gt_metrics[gt_metrics[monitor] == group]

            qc_mean = qc_group[metric_column].median()
            qc_std = qc_group[metric_column].std()
            gt_mean = gt_group[metric_column].median()
            gt_std = gt_group[metric_column].std()

            if (len(qc_group[metric_column]) > 0
                    and len(gt_group[metric_column]) > 0):
                _, p_value = mannwhitneyu(
                    qc_group[metric_column],
                    gt_group[metric_column],
                    alternative='two-sided')
            else:
                p_value = 1.0

            if p_value < 0.001:
                significant = "**"
            elif p_value < 0.05:
                significant = "*"
            else:
                significant = ""

            table.at['QC', group] = f"{qc_mean:.3f} +/- {qc_std:.3f}{significant}"
            table.at['GT', group] = f"{gt_mean:.3f} +/- {gt_std:.3f}"

        table_path = os.path.join(save_folder, f"stat_table_{monitor}.csv")
        table.to_csv(table_path)
        tables[monitor] = table

        axs[i].axis('off')
        table_plot = axs[i].table(
            cellText=table.values,
            rowLabels=table.index,
            colLabels=table.columns,
            cellLoc='center', loc='center')
        table_plot.auto_set_font_size(False)
        table_plot.set_fontsize(8)
        table_plot.auto_set_column_width(
            [j for j in range(len(table.columns))])

    plt.tight_layout()
    image_path = os.path.join(save_folder,
                               f"{level}_statistical_tables_combined.png")
    plt.savefig(image_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    return tables
