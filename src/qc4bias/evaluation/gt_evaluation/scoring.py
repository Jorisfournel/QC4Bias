import os

from glob import glob
import pandas as pd
from natsort import natsorted
from scipy.stats import ttest_ind
from scipy.stats import mannwhitneyu
import cv2
import numpy as np

from medpy.metric.binary import hd, dc, ravd


def _resolve_class_names(n_classes, class_names=None):
    """Return a list of class display names.

    If *class_names* is ``None``, generic names are generated
    ('class0', 'class1', ...).
    """
    if class_names is not None:
        return list(class_names)
    return [f"class{i}" for i in range(n_classes)]


def _build_column_names(class_names, include_combined=False,
                        combined_name="combined"):
    """Build the column header list: names + DSC/MVSF per class.

    If *include_combined* is ``True`` an extra pair of columns is appended
    for the combined (merged) class.
    """
    all_names = list(class_names)
    if include_combined:
        all_names.append(combined_name)
    cols = ["names"]
    for name in all_names:
        cols.append(f"DSC {name}")
        cols.append(f"MVSF {name}")
    return cols


def _compute_mvsf(pred_mask, gt_mask):
    """Compute the Mean Volume Similarity Factor between two binary masks."""
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()
    total = pred_sum + gt_sum
    if total == 0:
        return 0
    return 2 * (pred_sum - gt_sum) / total


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_GT_metrics(folder_current_step, df_experiment, classes_names):
    """Compute 2-D and 3-D ground-truth metrics and save them as CSV.

    Parameters
    ----------
    folder_current_step : str
        Root folder for the current experiment step.
    df_experiment : pd.DataFrame
        Experiment dataframe with at least ``Patient_Name`` column.
    classes_names : list[str]
        Display names for each segmentation class.
    """
    prediction_folder = os.path.join(folder_current_step, "Predictions_DB_DC")

    metrics_2D = metrics_from_pred_2D(prediction_folder, df_experiment,
                                      class_names=classes_names)
    metrics_3D = metrics_from_pred(prediction_folder, df_experiment,
                                   class_names=classes_names)

    metrics_2D["Patient_Name"] = metrics_2D["names"].apply(
        lambda el: "_".join(el.split("_")[:-1])
    )
    metrics_3D["Patient_Name"] = metrics_3D["names"]

    metrics_2D = pd.merge(df_experiment, metrics_2D, on="Patient_Name")
    metrics_3D = pd.merge(df_experiment, metrics_3D, on="Patient_Name")

    metrics_2D.to_csv(os.path.join(folder_current_step, "Quality/metrics_2D.csv"))
    metrics_3D.to_csv(os.path.join(folder_current_step, "Quality/metrics_3D.csv"))

    return metrics_2D, metrics_3D


def metrics_from_pred_2D(prediction_folder, df_experiment, n_classes=None,
                         class_names=None, combined_class=False,
                         combined_name="combined",
                         combined_threshold=1):
    """Compute per-slice (2-D) DSC and MVSF metrics.

    Parameters
    ----------
    prediction_folder : str
        Folder containing predicted segmentation masks.
    df_experiment : pd.DataFrame
        Experiment dataframe (must contain ``Patient_Name``,
        ``Path_Patient_DS``, ``DS_Origin``).
    n_classes : int, optional
        Number of segmentation classes.  Inferred from *class_names* when
        not given; at least one of the two must be provided.
    class_names : list[str], optional
        Display names for each class.  Defaults to generic names.
    combined_class : bool, optional
        If ``True``, add an extra combined class that merges all classes
        with label > *combined_threshold*.
    combined_name : str, optional
        Display name for the combined class (default ``"combined"``).
    combined_threshold : int, optional
        Label threshold for the combined class: pixels with label >
        *combined_threshold* are merged (default ``1``).
    """
    if n_classes is None and class_names is not None:
        n_classes = len(class_names)
    elif n_classes is None:
        raise ValueError("Either n_classes or class_names must be provided")

    class_names = _resolve_class_names(n_classes, class_names)

    dices = {}
    vols = {}

    for _, row in df_experiment.iterrows():

        name = row["Patient_Name"]
        root_gt = row["Path_Patient_DS"]
        prediction_patient_folder = os.path.join(
            prediction_folder, row["DS_Origin"], name
        )
        gts_name = natsorted(glob(os.path.join(root_gt, "segmentations", "*")))
        preds_name = natsorted(
            glob(os.path.join(prediction_patient_folder, "segmentations", "*"))
        )

        if len(preds_name) == 0:
            continue

        for pred, gt in zip(preds_name, gts_name):

            dice = {}
            vol = {}
            x = cv2.imread(gt, 0)
            y = cv2.imread(pred, 0)
            suffix = gt.split("/")[-1]

            for c in range(n_classes):
                gt_mask = np.array([x == c])
                pred_mask = np.array([y == c])
                vol[c] = _compute_mvsf(pred_mask, gt_mask)
                dice[c] = dc(gt_mask, pred_mask)

            # Optional combined class (merge all labels > threshold)
            if combined_class:
                gt_combined = np.array([x > combined_threshold])
                pred_combined = np.array([y > combined_threshold])
                vol[n_classes] = _compute_mvsf(pred_combined, gt_combined)
                dice[n_classes] = dc(gt_combined, pred_combined)

            dices[suffix] = dice
            vols[suffix] = vol

    # Build the result dataframe
    include_combined = combined_class
    all_class_names = list(class_names)
    if include_combined:
        all_class_names.append(combined_name)

    data = {"names": list(dices.keys())}
    for idx, cname in enumerate(all_class_names):
        key = idx if idx < n_classes else n_classes
        data[f"DSC {cname}"] = [d[key] for d in dices.values()]
        data[f"MVSF {cname}"] = [v[key] for v in vols.values()]

    df = pd.DataFrame(data)
    return df


def metrics_from_pred(prediction_folder, df_experiment, n_classes=None,
                      class_names=None, combined_class=False,
                      combined_name="combined",
                      combined_threshold=1):
    """Compute per-patient (3-D) DSC and MVSF metrics.

    Parameters
    ----------
    prediction_folder : str
        Folder containing predicted segmentation masks.
    df_experiment : pd.DataFrame
        Experiment dataframe (must contain ``Patient_Name``,
        ``Path_Patient_DS``, ``DS_Origin``).
    n_classes : int, optional
        Number of segmentation classes.  Inferred from *class_names* when
        not given; at least one of the two must be provided.
    class_names : list[str], optional
        Display names for each class.  Defaults to generic names.
    combined_class : bool, optional
        If ``True``, add an extra combined class that merges all classes
        with label > *combined_threshold*.
    combined_name : str, optional
        Display name for the combined class (default ``"combined"``).
    combined_threshold : int, optional
        Label threshold for the combined class: pixels with label >
        *combined_threshold* are merged (default ``1``).
    """
    if n_classes is None and class_names is not None:
        n_classes = len(class_names)
    elif n_classes is None:
        raise ValueError("Either n_classes or class_names must be provided")

    class_names = _resolve_class_names(n_classes, class_names)

    dices = {}
    vols = {}
    names = []

    for _, row in df_experiment.iterrows():

        name = row["Patient_Name"]
        root_gt = row["Path_Patient_DS"]
        prediction_patient_folder = os.path.join(
            prediction_folder, row["DS_Origin"], name
        )
        gts_name = natsorted(glob(os.path.join(root_gt, "segmentations", "*")))
        preds_name = natsorted(
            glob(os.path.join(prediction_patient_folder, "segmentations", "*"))
        )

        X = []
        Y = []
        dice = {}
        vol = {}

        if len(preds_name) == 0:
            continue

        names.append(name)

        for pred, gt in zip(preds_name, gts_name):
            x = cv2.imread(gt, 0)
            y = cv2.imread(pred, 0)
            X.append(x)
            Y.append(y)

        X = np.array(X)
        Y = np.array(Y)

        for c in range(n_classes):
            gt_mask = np.array([X == c])
            pred_mask = np.array([Y == c])
            vol[c] = _compute_mvsf(pred_mask, gt_mask)
            dice[c] = dc(gt_mask, pred_mask)

        # Optional combined class (merge all labels > threshold)
        if combined_class:
            gt_combined = np.array([X > combined_threshold])
            pred_combined = np.array([Y > combined_threshold])
            vol[n_classes] = _compute_mvsf(pred_combined, gt_combined)
            dice[n_classes] = dc(gt_combined, pred_combined)

        dices[name] = dice
        vols[name] = vol

    # Build the result dataframe
    all_class_names = list(class_names)
    if combined_class:
        all_class_names.append(combined_name)

    data = {"names": list(dices.keys())}
    for idx, cname in enumerate(all_class_names):
        key = idx if idx < n_classes else n_classes
        data[f"DSC {cname}"] = [d[key] for d in dices.values()]
        data[f"MVSF {cname}"] = [v[key] for v in vols.values()]

    df = pd.DataFrame(data)
    return df


def results_per_group(folder_save, root_df_final, n_classes=None,
                      class_names=None,
                      groups_test=("DCM", "HCM", "Healthy", "ETC"),
                      reference_group="Healthy",
                      path_folder_results="Results/"):
    """Compute and save per-group metrics and statistical tests.

    Parameters
    ----------
    folder_save : str
        Folder with model predictions.
    root_df_final : str
        Root folder for the test dataset.
    n_classes : int, optional
        Number of segmentation classes.
    class_names : list[str], optional
        Display names for each class.  Defaults to generic names.
    groups_test : sequence of str
        Group names to evaluate.
    reference_group : str
        Group used as reference for statistical tests (default
        ``"Healthy"``).
    path_folder_results : str
        Directory where result CSVs are saved.
    """
    if n_classes is None and class_names is not None:
        n_classes = len(class_names)
    elif n_classes is None:
        raise ValueError("Either n_classes or class_names must be provided")

    class_names = _resolve_class_names(n_classes, class_names)

    # Column names for DSC and MVSF (excluding background class 0)
    dsc_cols = [f"DSC {cn}" for cn in class_names[1:]]
    mvsf_cols = [f"MVSF {cn}" for cn in class_names[1:]]
    metric_cols = dsc_cols + mvsf_cols

    dfs_test = {}
    global_rows = []

    for group in groups_test:
        PATH_GT = os.path.join(root_df_final, "Test", group, "On5/")
        dfs_test[group] = metrics_from_pred(
            folder_save, PATH_GT, n_classes=n_classes,
            class_names=class_names
        )
        dfs_test[group].to_csv(
            os.path.join(path_folder_results, group + "_metrics.csv")
        )

        means = dfs_test[group][metric_cols].mean()
        row = {"Group": group}
        for col in metric_cols:
            row[col] = means[col]
        global_rows.append(row)

    df_global = pd.DataFrame(global_rows)
    df_global.to_csv(os.path.join(path_folder_results, "global_metrics.csv"))

    df_mwtest = pvalues_with_reference(
        dfs_test, groups_test, class_names=class_names,
        reference_group=reference_group
    )
    df_mwtest.to_csv(
        os.path.join(path_folder_results, "MannWhitney_pvalues.csv")
    )

    return dfs_test, df_global, df_mwtest


def pvalues_with_reference(dfs_test, groups_test, n_classes=None,
                           class_names=None, reference_group="Healthy"):
    """Compute Mann-Whitney U p-values comparing each group to a reference.

    Parameters
    ----------
    dfs_test : dict[str, pd.DataFrame]
        Mapping from group name to its metrics dataframe.
    groups_test : sequence of str
        Group names.
    n_classes : int, optional
        Number of segmentation classes.
    class_names : list[str], optional
        Display names for each class.  Defaults to generic names.
    reference_group : str
        Group used as the reference baseline (default ``"Healthy"``).
    """
    if n_classes is None and class_names is not None:
        n_classes = len(class_names)
    elif n_classes is None:
        raise ValueError("Either n_classes or class_names must be provided")

    class_names = _resolve_class_names(n_classes, class_names)

    # Internal column keys (skip background class 0)
    dsc_cols = [f"DSC {cn}" for cn in class_names[1:]]
    mvsf_cols = [f"MVSF {cn}" for cn in class_names[1:]]
    metric_cols = dsc_cols + mvsf_cols

    rows = []
    for group in groups_test:
        if group == reference_group:
            continue

        row = {"Group": group}
        for col in metric_cols:
            if dfs_test[group][col].sum() != 0:
                _, p_value = mannwhitneyu(
                    dfs_test[group][col],
                    dfs_test[reference_group][col],
                )
                row[col] = p_value
            else:
                row[col] = "All zero"
        rows.append(row)

    df_mwtest = pd.DataFrame(rows)
    return df_mwtest
