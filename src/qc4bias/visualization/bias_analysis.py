"""
bias_analysis.py
================
Unified bias analysis for:
  - **Regression** tasks (EFW): metric = MRE (%) or MAE (z-score)
  - **Classification** tasks (sPTB): metric = sensitivity at 85% specificity

Unified result structure per factor
-------------------------------------
{
    'subgroups'          : list[str]        – valid subgroups, sorted
    'metric_per_subgroup': dict[str, float] – metric value per subgroup
    'bootstrap'          : dict[str, array] – bootstrap distributions per subgroup
    'counts'             : dict[str, int]   – sample count per subgroup
    'best_subgroup'      : str              – best-performing subgroup
    'worst_subgroup'     : str              – worst-performing subgroup
    'best_value'         : float            – metric value of the best subgroup
    'worst_value'        : float            – metric value of the worst subgroup
}

Regression     : best = lowest MRE (smallest error)
Classification : best = highest sensitivity

Main API
--------
    run_regression_analysis(config)
    run_classification_analysis(config)
    compare_bias_radar_two_methods(bias_dict_A, bias_dict_B, ordered_vars, task, ...)
"""

import os
import json
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, AnnotationBbox, VPacker
from scipy.stats import mannwhitneyu, ttest_ind, wilcoxon
from sklearn.metrics import roc_curve, auc
import re
from pathlib import Path

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Helvetica Neue", "Times New Roman", "DejaVu Serif"],
    "axes.unicode_minus": False,
})


# ==============================================================================
# COLOR PALETTE
# ==============================================================================
# Reserved in plot_radar_main: 'blue' (best group) and 'red' (worst group).
# Used in compare_bias_radar_two_methods / plot_radar_two_models_per_factor:
COLOR_A = '#2E7D32'   # dark green
COLOR_B = '#E65100'   # deep orange


# ==============================================================================
# SIGNIFICANCE TEST HELPERS
# ==============================================================================

def _significance_test(values_a, values_b, task='classification'):
    """
    Return (p_value, stars) for a two-sample comparison.

    Regression  : Welch's t-test on raw MRE arrays (values_a / values_b are
                  1-D float arrays).
    Classification : Mann-Whitney U on bootstrap distributions (values_a /
                  values_b are 1-D float arrays of bootstrap metric values).

    Stars: '**' p<0.001 | '*' p<0.05 | '' otherwise.
    """
    if len(values_a) < 5 or len(values_b) < 5:
        return 1.0, ''
    try:
        if task == 'regression':
            _, p = ttest_ind(values_a, values_b, equal_var=False)
        else:
            _, p = mannwhitneyu(values_a, values_b, alternative='two-sided')
        stars = '**' if p < 0.001 else ('*' if p < 0.05 else '')
        return float(p), stars
    except Exception:
        return 1.0, ''


# ==============================================================================
# COMMON UTILITIES
# ==============================================================================

def extract_numeric_start(group_label):
    """Extract the first integer from a group label (e.g. '10 to 20 kg' -> 10)."""
    s = str(group_label)
    if s.startswith('<'):
        match = re.search(r'(\d+)', s)
        return (-1, int(match.group(1))) if match else (1000000, 0)
    elif s.startswith('>'):
        match = re.search(r'(\d+)', s)
        return (999999, int(match.group(1))) if match else (1000000, 0)
    match = re.match(r"(\d+)", s)
    if match:
        return (0, int(match.group(1)))
    return (1000000, 0)


def is_column_string(df, col, threshold=0.8):
    return df[col].apply(lambda x: isinstance(x, str)).mean() >= threshold


def detect_column_type(df, col, unique_threshold=10):
    n_unique = df[col].nunique(dropna=True)
    try:
        is_all_integer = pd.api.types.is_integer_dtype(df[col]) or \
                         all(df[col].dropna() == df[col].dropna().astype(int))
    except (ValueError, TypeError):
        is_all_integer = False

    if n_unique <= unique_threshold:
        return 'categorical'
    elif pd.api.types.is_bool_dtype(df[col]) and n_unique <= unique_threshold:
        return 'categorical_bool'
    elif (
            pd.api.types.is_object_dtype(df[col]) or
            pd.api.types.is_categorical_dtype(df[col])):
        return 'categorical_object'
    else:
        return 'numeric'


def create_bins_for_feature(series, feature_name):
    """Fixed bins for known features (ensures consistency across analyses)."""
    if feature_name in ['ps_avg', 'pixel_spacing', 'Pixel Spacing', 'P. Spacing']:
        return pd.cut(series, bins=[0, 64, 72, 82, 93, 200],
                      labels=['<64µm', '64-72µm', '72-82µm', '82-93µm', '>93µm'], ordered=True)
    elif feature_name in ['ps_head', 'Pixel Spacing (Head)']:
        return pd.cut(series, bins=[0, 69, 79, 91, 107, 200],
                      labels=['<69µm', '69-79µm', '79-91µm', '91-107µm', '>107µm'], ordered=True)
    elif feature_name in ['ps_abdomen', 'Pixel Spacing (Abdomen)']:
        return pd.cut(series, bins=[0, 71, 82, 95, 107, 200],
                      labels=['<71µm', '71-82µm', '82-95µm', '95-107µm', '>107µm'], ordered=True)
    elif feature_name in ['ps_femur', 'Pixel Spacing (Femur)']:
        return pd.cut(series, bins=[0, 43, 50, 59, 75, 200],
                      labels=['<43µm', '43-50µm', '50-59µm', '59-75µm', '>75µm'], ordered=True)
    elif feature_name == 'mother_bmi':
        return pd.cut(series, bins=[0, 18.5, 25, 30, 50],
                      labels=['<18.5', '18.5-25', '25-30', '>30'], ordered=True)
    elif feature_name == 'scan_ga_weeks':
        return pd.cut(series, bins=[0, 28, 32, 37, 45],
                      labels=['<28w', '28-32w', '32-37w', '>37w'], ordered=True)
    elif feature_name == 'mother_age':
        return pd.cut(series, bins=[0, 25, 30, 35, 50],
                      labels=['<25y', '25-30y', '30-35y', '>35y'], ordered=True)
    return series
    
    
def categorize_numeric_column(df, col, n_bins=3, method='quantile', new_col_name=None, unit='', dropna=True):
    """
    Catégorise une colonne numérique en groupes avec intervalles entiers et unité,
    en générant des labels personnalisés selon la variable (col).

    Args:
        df (pd.DataFrame): DataFrame source
        col (str): nom de la colonne numérique à catégoriser
        n_bins (int): nombre de catégories désirées
        method (str): 'quantile' ou 'uniform'
        new_col_name (str): nom de la nouvelle colonne (par défaut col+'_group')
        unit (str): unité à afficher à la fin de l'intervalle, ex. 'kg'
        dropna (bool): si True, les NaN seront ignorés dans les bins

    Returns:
        pd.Series: nouvelle colonne catégorisée avec labels texte
    """

    import pandas as pd
    import numpy as np

    if new_col_name is None:
        new_col_name = col + '_group'

    if method not in ['quantile', 'uniform']:
        raise ValueError("method must be 'quantile' or 'uniform'")

    # Supprimer les NaN temporairement pour construire les intervalles
    data = df[col].dropna() if dropna else df[col]

    # Crée les bins
    if method == 'quantile':
        bins = pd.qcut(data, q=n_bins)#, duplicates='drop')
    else:  # uniform
        bins = pd.cut(data, bins=n_bins)

    intervals = bins.cat.categories
    
    # Fonction pour générer labels personnalisés selon la variable
    def get_labels_for_col(col, intervals):
        labels = []
        # Labels standard pour certains variables
        simple_labels = ["Very Low", "Low", "Medium", "High", "Very High"]

        #if col in ["Pixel Spacing Class"]:
            # Utiliser les labels simples, adapter selon le nb de bins
        #    labels = simple_labels[:len(intervals)]

        if col in ["Birth Weight"]:
            # kg typiquement, afficher <x kg, x-y kg, >z kg
            for i, interval in enumerate(intervals):
                left = round(interval.left, 1)
                right = round(interval.right, 1)
                if i == 0:
                    labels.append(f"<{right}{unit}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}{unit}")
                else:
                    labels.append(f"{left}-{right}{unit}")


        elif col in ["GA", "CL", "Mother Age", "Pixel Spacing", "Pixel Spacing Class"]:#, "BMI", "Pixel Spacing"]:   # Gestational Age en semaines
            for i, interval in enumerate(intervals):
                left = round(interval.left)
                right = round(interval.right)
                if i == 0:
                    labels.append(f"<{right}{unit}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}{unit}")
                else:
                    labels.append(f"{left}-{right}{unit}")


        elif col == "Device Name":
            # C'est une variable catégorielle probablement, juste garder intervals textuels
            labels = [str(interval) for interval in intervals]

        elif col in ["Birth Year"]:
            # Année de naissance, labels avec années
            for i, interval in enumerate(intervals):
                left = int(interval.left)
                right = int(interval.right)
                if i == 0:
                    labels.append(f"≤{right}")
                elif i == len(intervals) - 1:
                    labels.append(f">{left}")
                else:
                    labels.append(f"{left}-{right}")

        elif col == "Birth Place":
            # Probablement catégoriel, labels textuels simples
            labels = [str(interval) for interval in intervals]

        else:
            # Par défaut, labels avec intervalles arrondis
            for interval in intervals:
                left = round(interval.left)
                right = round(interval.right)
                labels.append(f"{left}-{right}{unit}".strip())

        return labels

    labels = get_labels_for_col(col, intervals)
    
    # Applique les nouveaux labels
    if method == 'quantile':
        categorized = pd.qcut(df[col], q=n_bins, labels=labels, duplicates='drop')
    else:
        categorized = pd.cut(df[col], bins=n_bins, labels=labels)

    return categorized

def categorize_numeric_column_growth(df, col, n_bins=5, method='quantile', unit='', dropna=True):
    """
    Categorize a numeric column into bins using FIXED bins for consistency.
    Now uses create_bins_for_feature() for known features to ensure consistency.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    col : str
        Column name to bin
    n_bins : int
        Number of bins (used only for unknown features)
    method : str
        'quantile' or 'equal' (used only for unknown features)
    unit : str
        Unit for labels (e.g., 'kg/m²', 'weeks') (used only for unknown features)
    dropna : bool
        Whether to drop NaN values
        
    Returns
    -------
    pd.Series
        Categorical series with bin labels
    """
    # Try to use fixed bins first for known features
    if col in ['Pixel Spacing', 'P.Spacing', 'Pixel Spacing (Head)', 'Pixel Spacing (Abdomen)', 
               'Pixel Spacing (Femur)', 'ps_avg', 'ps_head', 'ps_abdomen', 'ps_femur',
               'mother_bmi', 'scan_ga_weeks', 'mother_age']:
        try:
            return create_bins_for_feature(df[col], col)
        except Exception as e:
            print(f"⚠ Failed to apply fixed bins to '{col}': {e}, falling back to dynamic binning")
    
    # Fallback to dynamic binning for unknown features
    data = df[col].dropna() if dropna else df[col]
    
    # Convert to numeric, skip if conversion fails
    data_numeric = pd.to_numeric(data, errors='coerce')
    
    # If too many NaN values after conversion, return original (it's not really numeric)
    if data_numeric.isna().sum() / len(data_numeric) > 0.5:
        print(f"⚠ Skipping '{col}' - not truly numeric")
        return df[col]
    
    # Use numeric version for binning
    data = data_numeric.dropna()
    
    if len(data) < n_bins:
        print(f"⚠ Skipping '{col}' - too few values for binning")
        return df[col]
    
    if method == 'quantile':
        bins = data.quantile(np.linspace(0, 1, n_bins + 1)).values
    else:
        bins = np.linspace(data.min(), data.max(), n_bins + 1)
    
    # Remove duplicate edges
    bins = np.unique(bins)
    
    # Create labels
    labels = []
    for i in range(len(bins) - 1):
        if i == 0:
            label = f"<{bins[i+1]:.1f}{unit}"
        elif i == len(bins) - 2:
            label = f">{bins[i]:.1f}{unit}"
        else:
            label = f"{bins[i]:.1f}-{bins[i+1]:.1f}{unit}"
        labels.append(label)
    
    # Bin the data (use original index from df)
    binned = pd.cut(df[col].astype(float, errors='ignore'), bins=bins, labels=labels, include_lowest=True)
    
    return binned


def prepare_factors(df, selected_factors, n_bins=5):
    """Bin numeric factors into categorical groups."""
    units = {
        "Depth": "mm",
        "Ethnicity": "",
        "Paritet": "",
        "Trimester": "",
        "BMI": "", #"kg/m²",
        "GA": "weeks",
        "Weeks to Birth": "weeks",
        "Device Name": "",  # chaîne de caractères (nom du dispositif)
        "Birth Weight": "kg",
        "Placenta Weight": "g",
        "Birth Year": "",
        "Pixel Spacing": "μm",#/pixel",
        "P. Spacing": "μm",#/pixel",
        "CL": "mm",
        "Mother Age": "",
        "CL Category": ""  # étiquette ou classe (ex: "normale", "courte", etc.)
    }
    df = df.copy()
    for factor in selected_factors:
        
        if factor not in df.columns:
            print(f"Warning: factor '{factor}' not found in dataframe")
            continue
        if is_column_string(df, factor):
            continue
        if detect_column_type(df, factor) == 'numeric':
            unit = units.get(factor, '')
            
            if 'CL' in selected_factors or 'Manufacturer' in selected_factors:
                try:
                    df[factor] = categorize_numeric_column(df, factor, n_bins=n_bins, method='quantile',
                                                        unit=unit, dropna=True)
                except:
                    df[factor] = categorize_numeric_column(df, factor, n_bins=n_bins, method='uniform',
                                                        unit=unit, dropna=True)
            else:
                df[factor] = categorize_numeric_column_growth(df, factor, n_bins=n_bins, method='quantile', unit=unit, dropna=True)
            print(f"  '{factor}' -> {n_bins} quantile bins")
    return df


# ==============================================================================
# DATA LOADING (REGRESSION)
# ==============================================================================

def load_metadata_csv(metadata_csv_path='fixed_full_DS.csv'):
    print(f"Loading metadata: {metadata_csv_path}")
    df = pd.read_csv(metadata_csv_path, low_memory=False)
    print(f"  {len(df)} rows loaded")

    if 'sex' in df.columns and 'Baby Gender' not in df.columns:
        df['Baby Gender'] = df['sex'].apply(
            lambda x: 'Boy' if x in [0, 'boy', 'Boy'] else
                      'Girl' if x in [1, 'girl', 'Girl'] else np.nan)

    if 'scan_ga_days' in df.columns and 'scan_ga_weeks' not in df.columns:
        df['scan_ga_weeks'] = df['scan_ga_days'] / 7.0

    px_x = ['head_pixel_spacing_x_mm', 'abdomen_pixel_spacing_x_mm', 'femur_pixel_spacing_x_mm']
    px_y = ['head_pixel_spacing_y_mm', 'abdomen_pixel_spacing_y_mm', 'femur_pixel_spacing_y_mm']
    if all(c in df.columns for c in px_x + px_y):
        df['pixel_spacing_x_mean'] = df[px_x].mean(axis=1)
        df['pixel_spacing_y_mean'] = df[px_y].mean(axis=1)
        df['Pixel Spacing'] = np.sqrt(df['pixel_spacing_x_mean'] * df['pixel_spacing_y_mean']) * 1000
        df['Pixel Spacing (Head)'] = np.sqrt(
            df['head_pixel_spacing_x_mm'] * df['head_pixel_spacing_y_mm']) * 1000
        df['Pixel Spacing (Abdomen)'] = np.sqrt(
            df['abdomen_pixel_spacing_x_mm'] * df['abdomen_pixel_spacing_y_mm']) * 1000
        df['Pixel Spacing (Femur)'] = np.sqrt(
            df['femur_pixel_spacing_x_mm'] * df['femur_pixel_spacing_y_mm']) * 1000
        ps_cols = ['Pixel Spacing (Head)', 'Pixel Spacing (Abdomen)', 'Pixel Spacing (Femur)']
        df['pixel_spacing_cv'] = (df[ps_cols].std(axis=1) / df['Pixel Spacing']) * 100
        df['Pixel Spacing Consistency'] = pd.cut(
            df['pixel_spacing_cv'], bins=[0, 5, 10, 100],
            labels=['Consistent (<5%)', 'Moderate (5-10%)', 'Variable (>10%)'],
            include_lowest=True)
        print("  Pixel Spacing columns created")
    return df


def load_predictions_csv(predictions_csv_path, prediction_column):
    print(f"Loading predictions: {predictions_csv_path}")
    with open(predictions_csv_path, 'r') as f:
        first_line = f.readline()
    if ';' in first_line and ',' not in first_line:
        sep = ';'
    elif ',' in first_line and ';' not in first_line:
        sep = ','
    else:
        sep = None

    df = (pd.read_csv(predictions_csv_path, sep=None, engine='python', low_memory=False)
          if sep is None else
          pd.read_csv(predictions_csv_path, sep=sep, low_memory=False))

    if prediction_column not in df.columns:
        raise ValueError(f"Column '{prediction_column}' not found in {predictions_csv_path}")

    idx_cols = ['target-head_idx', 'target-abdomen_idx', 'target-femur_idx']
    cols_to_keep = [prediction_column] + [c for c in idx_cols if c in df.columns]
    print(f"  {len(df)} predictions loaded")
    return df[cols_to_keep]


def merge_data(df_metadata, df_predictions, prediction_column):
    meta_idx = ['head_image_idx', 'abdomen_image_idx', 'femur_image_idx']
    pred_idx = ['target-head_idx', 'target-abdomen_idx', 'target-femur_idx']

    merge_col_meta = merge_col_pred = None
    for m, p in zip(meta_idx, pred_idx):
        if m in df_metadata.columns and p in df_predictions.columns:
            merge_col_meta, merge_col_pred = m, p
            break

    if merge_col_meta:
        print(f"  Merging on index columns: {merge_col_meta} <-> {merge_col_pred}")
        df_pred_c = df_predictions.copy()
        df_pred_c[merge_col_pred] = df_pred_c[merge_col_pred].astype(int)
        df_metadata[merge_col_meta] = df_metadata[merge_col_meta].astype(int)
        df = df_metadata.merge(df_pred_c[[merge_col_pred, prediction_column]],
                               left_on=merge_col_meta, right_on=merge_col_pred, how='inner')
        if merge_col_pred in df.columns:
            df = df.drop(columns=[merge_col_pred])
    else:
        print("  Position-based merge (no matching index columns found)")
        if len(df_metadata) != len(df_predictions):
            raise ValueError(f"Row count mismatch! metadata={len(df_metadata)}, "
                             f"predictions={len(df_predictions)}")
        df = df_metadata.copy()
        df[prediction_column] = df_predictions[prediction_column].values

    pred_vals = pd.to_numeric(df[prediction_column], errors='coerce').dropna()
    if len(pred_vals) > 0 and pred_vals.median() < 10:
        print("  Warning: normalized predictions detected (median < 10) -> multiplying by 10000")
        df[prediction_column] = pd.to_numeric(df[prediction_column], errors='coerce') * 10000

    print(f"  Merged: {len(df)} rows")
    return df


def load_and_merge_data(config):

    prepare_fn = config.get('prepare_fn', None)

    df_meta = load_metadata_csv(config['metadata_csv'])
    df_pred = load_predictions_csv(config['prediction_csv'], config['prediction_column'])

    df_merged = merge_data(df_meta, df_pred, config['prediction_column'])
    # Apply user-provided preparation (column renames, unit scaling, derived cols, …)
    if prepare_fn is not None:
        print("  Applying prepare_fn to metadata…")
        df_merged = prepare_fn(df_merged)

    return df_merged


# ==============================================================================
# REGRESSION METRICS: Z-SCORE AND MRE
# ==============================================================================

def _girl_growth_curve(ga):
    return (-2.761948e-6*ga**4 + 1.744841e-3*ga**3
            - 2.893626e-1*ga**2 + 1.891197e1*ga - 4.135122e2)


def _boy_growth_curve(ga):
    return (-1.907345e-6*ga**4 + 1.140644e-3*ga**3
            - 1.336265e-1*ga**2 + 1.976961e0*ga + 2.410054e2)


def calculate_zscore(weight_grams, ga_days, sex_code):
    expected = _boy_growth_curve(ga_days) if sex_code in ['boy', 'Boy', 0, 0.0] \
               else _girl_growth_curve(ga_days)
    return (weight_grams - expected) / (expected * 0.12)


def convert_to_zscore(df, weight_column):
    for col in ['scan_ga_days', 'sex']:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' is required for z-score computation")
    return pd.Series(
        [calculate_zscore(row[weight_column], row['scan_ga_days'], row['sex'])
         if not any(pd.isna([row[weight_column], row['scan_ga_days'], row['sex']])) else np.nan
         for _, row in df.iterrows()],
        index=df.index)


def compute_mre(df, prediction_column, gt_column, use_zscore=False):
    pred = pd.to_numeric(df[prediction_column], errors='coerce')
    gt = pd.to_numeric(df[gt_column], errors='coerce')
    if use_zscore:
        return np.abs(convert_to_zscore(df, prediction_column) -
                      convert_to_zscore(df, gt_column))
    return np.abs(pred - gt) / gt * 100


def add_mre_column(df, config):
    df['mre'] = compute_mre(df, config['prediction_column'],
                             config['gt_column'], config['use_zscore'])
    label = "MAE (z-score)" if config['use_zscore'] else "MRE (%)"
    print(f"  {label}: mean={df['mre'].mean():.2f}, median={df['mre'].median():.2f}")
    return df


# ==============================================================================
# BIAS COMPUTATION – REGRESSION
# ==============================================================================

def _bootstrap_metric(values, n_iterations=40):
    """Bootstrap means of a metric array."""
    n = len(values)
    if n < 10:
        return np.array([])
    return np.array([np.random.choice(values, n, replace=True).mean()
                     for _ in range(n_iterations)])


def compute_bias_per_factor_regression(df, factor, min_group_size=30):
    """
    Compute mean MRE + bootstrap for each subgroup of a factor.
    Returns the unified result structure.
    """
    df_f = df[df[factor].notna()].copy()
    group_counts = df_f[factor].value_counts()
    valid = group_counts[group_counts >= min_group_size].index

    if len(valid) < 2:
        return None

    if pd.api.types.is_categorical_dtype(df_f[factor]):
        sorted_groups = [g for g in df_f[factor].cat.categories if g in valid]
    else:
        sorted_groups = sorted(valid, key=extract_numeric_start)

    metric, boot, counts, raw_vals = {}, {}, {}, {}
    for sg in sorted_groups:
        sub = df_f[df_f[factor] == sg]['mre'].dropna().values
        metric[sg] = sub.mean()
        boot[sg] = _bootstrap_metric(sub)
        counts[sg] = len(df_f[df_f[factor] == sg])
        raw_vals[sg] = sub  # stored for Welch t-tests

    best = min(metric, key=metric.get)   # lowest MRE = best
    worst = max(metric, key=metric.get)

    return {
        'subgroups': sorted_groups,
        'metric_per_subgroup': metric,
        'bootstrap': boot,
        'raw_values': raw_vals,
        'counts': counts,
        'best_subgroup': best,
        'worst_subgroup': worst,
        'best_value': metric[best],
        'worst_value': metric[worst],
    }


def compute_all_bias_metrics_regression(df, config):
    """Run compute_bias_per_factor_regression for all selected factors."""
    results = {}
    for factor in config['selected_factors']:
        if factor not in df.columns:
            print(f"  [skip] '{factor}' not found in dataframe")
            continue
        if df[factor].notna().sum() == 0:
            print(f"  [skip] '{factor}' has no data")
            continue
        res = compute_bias_per_factor_regression(df, factor, config['min_group_size'])
        if res:
            results[factor] = res
            print(f"  [ok] {factor}: {len(res['subgroups'])} subgroups, "
                  f"MRE {res['best_value']:.2f} - {res['worst_value']:.2f}")
        else:
            print(f"  [skip] {factor}: not enough valid subgroups")
    return results


# ==============================================================================
# DATA LOADING (CLASSIFICATION)
# ==============================================================================

def load_and_merge_classification_data(config):
    """
    Load and merge a metadata CSV with a model prediction CSV for classification.

    Replicates the pattern in test_from_pandas / preprocess_dataframe:
      1. Load metadata CSV  (factors + label + optional old confidence)
      2. (Optional) Apply a user-provided preparation function to the metadata
      3. Load prediction CSV (merge_col, label_col, pred_col, ...)
      4. Take the intersection of both on merge_col
      5. Drop old prediction columns from metadata
      6. Merge metadata columns into the predictions dataframe (inner join)

    Config keys
    -----------
    metadata_csv  : str
        Path to the metadata / reference CSV.
        Must contain merge_col, label_col, and all factor columns after preparation.
    prediction_csv: str
        Path to the model predictions CSV.
        Must contain merge_col, label_col, and pred_col.
    prepare_fn    : callable(df_meta) -> df_meta  |  None
        Optional function applied to df_meta after loading and before the
        intersection step.  Use it to replicate the column-renaming, unit
        scaling, derived-column creation, and anonymisation logic that
        load_data() performs in test_from_pandas, e.g.:

            def prepare_my_metadata(df):
                df = df.rename(columns={
                    'bmi': 'BMI', 'ga_in_weeks': 'GA', 'age': 'Mother Age',
                    'device_name': 'Device Name', 'birth_weight': 'Birth Weight',
                    'year_of_birth': 'Birth Year', 'pixel_spacing': 'Pixel Spacing',
                    'cervical_length': 'CL', 'birthplace': 'Birth Place',
                })
                df['Birth Weight'] = df['Birth Weight'] / 1000
                df['Pixel Spacing'] = df['pixel_spacing_raw'] * 10000
                df['CL Category'] = df['CL'].apply(
                    lambda x: 'CL > 25mm' if x > 25 else 'CL < 25mm')
                ethnicity_map = {'asiatisk': 'Asian', 'kaukasisk': 'Cauc.', ...}
                df['Ethnicity'] = df['Ethnicity'].replace(ethnicity_map)
                names = {h: f'H. {i+1}' for i, h in enumerate(df['Birth Place'].unique())}
                df['Birth Place'] = df['Birth Place'].map(names)
                return df

            config['prepare_fn'] = prepare_my_metadata

    merge_col     : str   Column used to join the two CSVs (default 'image_dir_clean').
    label_col     : str   Binary label column (default 'label').
    pred_col      : str   Confidence / score column in the prediction CSV
                          (default 'confidence').

    Returns
    -------
    pd.DataFrame : Merged dataframe with prepared metadata factors + new predictions.
    """
    merge_col  = config.get('merge_col', 'image_dir_clean')
    label_col  = config.get('label_col', 'label')
    pred_col   = config.get('pred_col', 'confidence')
    prepare_fn = config.get('prepare_fn', None)

    print(f"Loading metadata: {config['metadata_csv']}")
    df_meta = pd.read_csv(config['metadata_csv'], low_memory=False)
    print(f"  {len(df_meta)} rows, {len(df_meta.columns)} columns")

    # Apply user-provided preparation (column renames, unit scaling, derived cols, …)
    if prepare_fn is not None:
        print("  Applying prepare_fn to metadata…")
        df_meta = prepare_fn(df_meta)
        print(f"  After prepare_fn: {len(df_meta)} rows, {len(df_meta.columns)} columns")

    print(f"Loading predictions: {config['prediction_csv']}")
    df_pred = pd.read_csv(config['prediction_csv'], low_memory=False)
    print(f"  {len(df_pred)} rows")

    for name, df_chk, col in [('metadata', df_meta, merge_col),
                               ('prediction', df_pred, merge_col)]:
        if col not in df_chk.columns:
            raise ValueError(f"merge_col '{col}' not found in {name} CSV")

    # Take the intersection on merge_col (mirrors df_sono / df_ultra intersection)
    common = set(df_meta[merge_col]) & set(df_pred[merge_col])
    df_meta = df_meta[df_meta[merge_col].isin(common)].copy()
    df_pred  = df_pred[df_pred[merge_col].isin(common)].copy()
    print(f"  Intersection: {len(common)} rows")

    # Drop old prediction / confidence columns from metadata to avoid conflicts
    drop_cols = [c for c in ['prediction', pred_col] if c in df_meta.columns]
    if drop_cols:
        df_meta = df_meta.drop(columns=drop_cols)
        print(f"  Dropped from metadata before merge: {drop_cols}")
    df_pred = df_pred[[merge_col, pred_col]]
    print(f"  Dropped everything from pred dataframe but: {merge_col, pred_col}")
        
    # Start from metadata (all factor columns), join the new model predictions
    df = df_meta.merge(df_pred, on=merge_col, how='left')
    print(f"  Final merged dataframe: {len(df)} rows, {len(df.columns)} columns")

    if label_col not in df.columns:
        raise ValueError(f"label column '{label_col}' not found after merge")
    if pred_col not in df.columns:
        raise ValueError(f"pred column '{pred_col}' not found after merge")
    print(df.columns)
   
                                
    return df


# ==============================================================================
# CLASSIFICATION METRICS: SENSITIVITY AT 85% SPECIFICITY
# ==============================================================================

def sensibility_at_specificity_85(y_true, y_score, target_specificity=0.85):
    """Maximum sensitivity for a specificity close to 85% (tolerance grows if needed)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    specificity = 1 - fpr
    diffs = np.abs(specificity - target_specificity)
    tol = 0.005
    while not any(diffs <= tol):
        tol += 0.005
    return float(np.max(tpr[diffs <= tol]))


def bootstrap_sensitivities(df, label_col, pred_col, n_iterations=40):
    sensitivities = []
    for _ in range(n_iterations):
        sample = df.sample(n=len(df), replace=True)
        y_true = sample[label_col]
        y_score = sample[pred_col]
        if len(y_true.unique()) > 1:
            sensitivities.append(sensibility_at_specificity_85(y_true, y_score))
    return sensitivities


def bootstrap_aucs(df, label_col, pred_col, n_iterations=40):
    """Bootstrap AUC-ROC values."""
    aucs = []
    for _ in range(n_iterations):
        sample = df.sample(n=len(df), replace=True)
        y_true = sample[label_col]
        y_score = sample[pred_col]
        if len(y_true.unique()) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            aucs.append(auc(fpr, tpr))
    return aucs


# ==============================================================================
# BIAS COMPUTATION – CLASSIFICATION
# ==============================================================================

def compute_bias_per_factor_classification(df, factor, label_col='label',
                                           pred_col='confidence', min_group_size=100,
                                           cls_metric='sensitivity'):
    """
    Compute classification metric + bootstrap for each subgroup of a factor.

    cls_metric : 'sensitivity'  -> sensitivity at 85% specificity (default)
                 'aucroc'       -> AUC-ROC
    Returns the unified result structure.
    """
    df_f = df[df[factor].notna()].copy()
    group_counts = df_f[factor].value_counts()
    valid = group_counts[group_counts >= min_group_size].index

    if len(valid) < 2:
        return None

    if pd.api.types.is_categorical_dtype(df_f[factor]):
        sorted_groups = [g for g in df_f[factor].cat.categories if g in valid]
    else:
        sorted_groups = sorted(valid, key=extract_numeric_start)

    metric, boot, counts = {}, {}, {}
    dfs = {}
    for sg in sorted_groups:
        sub = df_f[df_f[factor] == sg]
        y_true = sub[label_col]
        y_score = sub[pred_col]
        if len(y_true.unique()) < 2:
            print(f"  [skip] '{sg}': constant label")
            continue

        if cls_metric == 'aucroc':
            fpr, tpr, _ = roc_curve(y_true, y_score)
            val = auc(fpr, tpr)
            boot_vals = bootstrap_aucs(sub, label_col, pred_col, n_iterations=40)
            

        else:  # sensitivity
            val = sensibility_at_specificity_85(y_true, y_score)
            boot_vals = bootstrap_sensitivities(sub, label_col, pred_col, n_iterations=40)

        if not np.isnan(val):
            metric[sg] = val
            dfs[sg] = sub
            boot[sg] = boot_vals
            counts[sg] = len(sub)
        
    if len(metric) < 2:
        return None

    valid_sorted = [sg for sg in sorted_groups if sg in metric]
    best = max(metric, key=metric.get)    # highest value = best (for both metrics)
    worst = min(metric, key=metric.get)

    return {
        'subgroups': valid_sorted,
        'dfs': dfs,
        'metric_per_subgroup': metric,
        'bootstrap': boot,
        'counts': counts,
        'best_subgroup': best,
        'worst_subgroup': worst,
        'best_value': metric[best],
        'worst_value': metric[worst],
    }


def compute_all_bias_metrics_classification(df, config):
    """Run compute_bias_per_factor_classification for all selected factors."""
    label_col = config.get('label_col', 'label')
    pred_col = config.get('pred_col', 'confidence')
    cls_metric = config.get('cls_metric', 'sensitivity')
    results = {}
    for factor in config['selected_factors']:
        if factor not in df.columns:
            print(f"  [skip] '{factor}' not found in dataframe")
            continue
        res = compute_bias_per_factor_classification(
            df, factor, label_col=label_col, pred_col=pred_col,
            min_group_size=config['min_group_size'], cls_metric=cls_metric)
        
        if res:
            results[factor] = res
            metric_str = 'AUC' if cls_metric == 'aucroc' else 'sens.'
            print(f"  [ok] {factor}: {len(res['subgroups'])} subgroups, "
                  f"{metric_str} {res['worst_value']:.2f} - {res['best_value']:.2f}")
            if cls_metric == 'aucroc':
                out = Path(config['output_dir'])
                out.mkdir(parents=True, exist_ok=True)
                save_path = out / f'{factor}_roc.png'
                
                plot_auc(res['dfs'], res['bootstrap'], pred_col, label_col, list_names=res['subgroups'], 
                         kind='auc', fontsize=20, labelsize=13, path_save=save_path)
        else:
            print(f"  [skip] {factor}: not enough valid subgroups")
    return results


# ==============================================================================
# GLOBAL PERFORMANCE
# ==============================================================================

def compute_mean_abs_gap(bias_results):
    """
    Compute the mean absolute gap between the worst and best subgroup metric,
    averaged over all factors in bias_results.

    For regression : gap = worst_value - best_value  (higher MRE is worse)
    For classification : gap = best_value - worst_value (higher sensitivity is better)
    In both cases the gap is abs(best_value - worst_value) >= 0.

    Returns
    -------
    float : mean |worst_value - best_value| across all factors
    """
    if not bias_results:
        return np.nan
    gaps = [abs(res['worst_value'] - res['best_value']) for res in bias_results.values()]
    return float(np.mean(gaps))


def compute_mean_rel_gap(bias_results):
    """
    Compute the mean relative gap between the worst and best subgroup metric,
    averaged over all factors in bias_results.

    rel_gap = |max - min| / max * 100  (%)
    where max = max(best_value, worst_value) for each factor.

    Returns
    -------
    float : mean relative gap (%) across all factors
    """
    if not bias_results:
        return np.nan
    rel_gaps = []
    for res in bias_results.values():
        denom = max(abs(res['best_value']), abs(res['worst_value']))
        if denom > 0:
            rel_gaps.append(abs(res['worst_value'] - res['best_value']) / denom * 100)
    return float(np.mean(rel_gaps)) if rel_gaps else np.nan


def compute_global_performance(df, config, task='regression', cls_metric='sensitivity'):
    """
    Compute the global model performance on the full merged dataset
    (not per subgroup – this is the overall metric across all samples).

    Parameters
    ----------
    df         : pd.DataFrame  merged dataframe with predictions
    config     : dict          experiment config
    task       : str           'regression' or 'classification'
    cls_metric : str           'sensitivity' or 'aucroc' (classification only)

    Returns
    -------
    float : global metric value
        regression     -> mean MRE (%) or mean MAE (z-score)
        classification -> sensitivity @ 85% specificity  or  AUC-ROC
    """
    if task == 'regression':
        mre = df['mre'].dropna()
        return float(mre.mean()), float(mre.std())
    
    label_col = config.get('label_col', 'label')
    pred_col  = config.get('pred_col',  'confidence')
    sub = df[[label_col, pred_col]].dropna()
    y_true, y_score = sub[label_col], sub[pred_col]
    
    if len(y_true.unique()) < 2:
        return np.nan
    if cls_metric == 'aucroc':
        boot_A = bootstrap_aucs(sub, label_col, pred_col, n_iterations=1000)
        mean_A, std_A = float(np.mean(boot_A)), float(np.std(boot_A))
        per25, per975 = np.round(np.percentile(boot_A, [2.5, 97.5]), 2)
        return mean_A, [per25, per975]
       # fpr, tpr, _ = roc_curve(y_true, y_score)
       # return float(auc(fpr, tpr))
    boot_A = bootstrap_sensitivities(sub, label_col, pred_col, n_iterations=1000)
    mean_A, std_A = float(np.mean(boot_A)), float(np.std(boot_A))
    per25, per975 = np.round(np.percentile(boot_A, [2.5, 97.5]), 2)
    return mean_A, [per25, per975]
    #return float(sensibility_at_specificity_85(y_true, y_score))


# ==============================================================================
# VISUALIZATION – HELPERS
# ==============================================================================

def get_display_name(factor, config):
    mapping = config.get('factor_display_names', {})
    return mapping.get(factor, factor)


def _radar_ylim(task, bias_results=None, cls_metric='sensitivity', ylim=None):
    """
    Return (ymin, ymax, yticks, yticklabels) for radar polar axes.

    Priority: explicit ylim > cls_metric-based defaults > data-driven (regression).
    """
    if ylim is not None:
        ymin, ymax = ylim
        if task == 'classification':
            step = 0.1 if (ymax - ymin) <= 0.6 else 0.2
            ticks = [round(t, 2) for t in np.arange(ymin + step, ymax, step)]
            return ymin, ymax, ticks, [f'{t:.1f}' for t in ticks]
        else:
            step = 1 if ymax <= 10 else 2
            ticks = list(np.arange(0, ymax + 0.01, step))
            return ymin, ymax, ticks, [str(int(t)) for t in ticks]

    if task == 'classification':
        if cls_metric == 'aucroc':
            ticks = [0.5, 0.6, 0.7, 0.8, 0.9]
            return 0.5, 1.0, ticks, ['0.5', '0.6', '0.7', '0.8', '0.9']
        ticks = [0.2, 0.4, 0.6]
        return 0.0, 1.0, ticks, ['0.2', '0.4', '0.6']

    # Regression: derive from data
    all_vals = [v for res in bias_results.values()
                for v in [res['best_value'], res['worst_value']]]
    actual_max = max(all_vals)
    ymax = max(np.ceil(actual_max / 2) * 2, 6.0)
    step = 1 if ymax <= 10 else 2
    ticks = list(np.arange(0, ymax + 0.01, step))
    return 0.0, ymax, ticks, [str(int(t)) for t in ticks]


def compute_shared_scale(bias_results_list, task, cls_metric='sensitivity'):
    """
    Compute a common (ymin, ymax) from multiple bias result dicts so that
    figures generated for different models are on the same scale.

    Parameters
    ----------
    bias_results_list : list[dict]
        Results from compute_all_bias_metrics_regression/classification.
    task : str   'regression' or 'classification'
    cls_metric : str   'sensitivity' or 'aucroc'  (ignored for regression)

    Returns
    -------
    (ymin, ymax) : tuple[float, float]
        Pass as ylim= to plot_radar_main / plot_radar_comparison_per_factor /
        plot_radar_two_models_per_factor.
    """
    if task == 'classification':
        ymin, ymax, _, _ = _radar_ylim(task, cls_metric=cls_metric)
        return ymin, ymax

    all_vals = []
    for results in bias_results_list:
        for res in results.values():
            all_vals.extend([res['best_value'], res['worst_value']])
    actual_max = max(all_vals)
    ymax = max(np.ceil(actual_max / 2) * 2, 6.0)
    return 0.0, ymax


def _metric_label(task, use_zscore=False, cls_metric='sensitivity'):
    if task == 'classification':
        return 'AUC-ROC' if cls_metric == 'aucroc' else 'Sensitivity @ Sp=85%'
    if use_zscore:
        return 'MAE (z-score)'
    return 'MRE (%) - Grams'


def _radar_polygon_area(vals, angles, ymin=0.0):
    """
    Compute the area of a closed radar polygon using the shoelace formula.

    The baseline (ymin) is subtracted so that only the visible portion of the
    polygon contributes to the area.  The last point in vals/angles must repeat
    the first (closed loop, as produced by angles + [angles[0]]).

    Parameters
    ----------
    vals   : array-like  – radial values (e.g. best_plot or worst_plot)
    angles : array-like  – corresponding angles in radians (closed loop)
    ymin   : float       – radar baseline (e.g. 0.0 for regression, 0.5 for AUC)

    Returns
    -------
    float : polygon area ≥ 0
    """
    r = np.maximum(np.array(vals, dtype=float) - ymin, 0.0)
    theta = np.array(angles, dtype=float)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return 0.5 * np.abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))


# ==============================================================================
# VISUALIZATION – MAIN RADAR (one axis per factor)
# ==============================================================================
def plot_radar_main(bias_results, config, task='regression', ylim=None, cls_metric='sensitivity', font_size=30,
                    show_factor_name=True, show_metric_value=False, show_subgroup_names=True, show_title=True):
    """
    Radar showing best/worst group for each factor.
    Works for both regression (MRE) and classification (sensitivity / AUC-ROC).

    Parameters
    ----------
    ylim : (ymin, ymax) | None
        Override the y-axis range. Use compute_shared_scale() to align multiple
        figures generated for different models on the same scale.
    cls_metric : str
        'sensitivity' or 'aucroc'  (ignored for regression).
    show_factor_name : bool
        If True (default), display the factor name in bold above the subgroup
        labels.  Set to False to only show the subgroup names (cleaner for
        publication figures with many factors).
    show_metric_value : bool
        If True, append the numeric metric value after each subgroup label
        (e.g. '↑Caucasian 5.23%' / '↓Asian 8.10%').  Default False.

    Quadrant support
    ----------------
    Set config['quadrants'] to a list of dicts to group factors into colored sectors:

        config['quadrants'] = [
            {'label': 'Mother',  'vars': ['Ethnicity', 'BMI', 'Mother Age'], 'color': '#d0e1f2'},
            {'label': 'Baby',    'vars': ['GA', 'Birth Weight', 'CL'],       'color': '#e6d6f0'},
            {'label': 'Imaging', 'vars': ['Device Name', 'Pixel Spacing'],   'color': '#fbe2e5'},
            {'label': 'Context', 'vars': ['Birth Year', 'Birth Place'],      'color': '#d9f2e6'},
        ]

    Each quadrant spans 360/n_quadrants degrees. Factors absent from bias_results are
    skipped. Factors not listed in any quadrant are appended after the last one.
    Without config['quadrants'], factors are spread evenly (previous behaviour).
    """
    if not bias_results:
        print("Warning: no bias results to plot")
        return None

    quadrant_def = config.get('quadrants', None)

    # ── Compute factor order and angles ───────────────────────────────────────
    if quadrant_def:
        n_quads      = len(quadrant_def)
        deg_per_quad = 360.0 / n_quads
        factors      = []
        angle_map    = {}

        for q_idx, q in enumerate(quadrant_def):
            start_deg  = q_idx * deg_per_quad
            end_deg    = start_deg + deg_per_quad
            vars_in_q  = [v for v in q['vars'] if v in bias_results]
            if not vars_in_q:
                continue
            # Distribute inside (start, end) exclusive of boundary ticks
            theta_range = np.linspace(start_deg, end_deg, len(vars_in_q) + 2)[1:-1]
            for n_var, (var, angle_deg) in enumerate(zip(vars_in_q, theta_range)):
                # Nudge extreme variables outward toward the quadrant edges
                # (mirrors the adjustment in plot_bias_radar_by_quadrant)
                if len(vars_in_q) == 2:
                    if n_var == 0:
                        angle_deg -= deg_per_quad / 16
                    elif n_var == len(vars_in_q) - 1:
                        angle_deg += deg_per_quad / 20
                elif len(vars_in_q) == 3:
                    if n_var == 0:
                        angle_deg -= deg_per_quad / 20
                    elif n_var == len(vars_in_q) - 1:
                        angle_deg += deg_per_quad / 20
                angle_map[var] = np.deg2rad(angle_deg)
                factors.append(var)

        # Append factors not listed in any quadrant (evenly, after the last sector)
        unlisted = [f for f in bias_results if f not in angle_map]
        if unlisted:
            extra_angles = np.linspace(
                np.deg2rad(n_quads * deg_per_quad),
                np.deg2rad(n_quads * deg_per_quad + 360),
                len(unlisted) + 2
            )[1:-1]
            for var, ang in zip(unlisted, extra_angles):
                angle_map[var] = ang % (2 * np.pi)
                factors.append(var)
    else:
        factors   = list(bias_results.keys())
        angles_eq = np.linspace(0, 2 * np.pi, len(factors), endpoint=False)
        angle_map = {f: a for f, a in zip(factors, angles_eq)}

    n = len(factors)
    if n < 2:
        print("Warning: fewer than 2 factors – radar cannot be drawn")
        return None

    ymin, ymax, yticks, yticklabels = _radar_ylim(
        task, bias_results=bias_results, cls_metric=cls_metric, ylim=ylim)

    angles     = [angle_map[f] for f in factors]
    best_vals  = [bias_results[f]['best_value']  for f in factors]
    worst_vals = [bias_results[f]['worst_value'] for f in factors]

    # Close the loop
    angles_plot = angles + [angles[0]]
    best_plot   = best_vals  + [best_vals[0]]
    worst_plot  = worst_vals + [worst_vals[0]]

    # ── Bias index ────────────────────────────────────────────────────────────
    # Areas are computed on the baseline-offset polygons (visible part only).
    # bias_index = area_inner / area_outer  (min / max of the two polygons)
    #   → 1.0 : no bias  (best ≈ worst)
    #   → 0.0 : maximum bias  (inner polygon collapses)
    # Works identically for regression (best=inner) and classification (worst=inner).
    area_best  = _radar_polygon_area(best_plot,  angles_plot, ymin)
    area_worst = _radar_polygon_area(worst_plot, angles_plot, ymin)
    area_outer = max(area_best, area_worst)
    bias_index = min(area_best, area_worst) / area_outer if area_outer > 0 else np.nan
    bias_label = f"Bias index (inner/outer) = {bias_index:.3f}"

    mean_gap = compute_mean_abs_gap(bias_results)
    mean_rel_gap = compute_mean_rel_gap(bias_results)
    mean_gap_label = (f"Mean |worst - best| = {mean_gap:.3f}"
                      f"  ({mean_rel_gap:.1f}%)")

    print(f"  {bias_label}")
    print(f"  {mean_gap_label}")

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size-8)

    # ── Quadrant background shading + separator lines ─────────────────────────
    #if quadrant_def:
    #    for q_idx, q in enumerate(quadrant_def):
    #        start_rad = np.deg2rad(q_idx * deg_per_quad)
    #        end_rad   = np.deg2rad((q_idx + 1) * deg_per_quad)
    #        ax.fill_between(np.linspace(start_rad, end_rad, 100),
    #                        ymin, ymax, color=q['color'], alpha=0.3)
    #    for q_idx in range(n_quads):
    #        sep = np.deg2rad(q_idx * deg_per_quad)
    #        ax.plot([sep, sep], [ymin, ymax * 1.05], color='black', linewidth=1.5)

    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    if task == 'classification':
        ax.plot(angles_plot, best_plot, color='blue', linewidth=2,
                label='Best Group', alpha=0.6)
        ax.plot(angles_plot, worst_plot, color='red', linewidth=2,
                label='Worst Group', alpha=0.6)
        ax.fill(angles_plot, best_plot, color='blue', alpha=0.1)
        ax.fill(angles_plot, worst_plot, color='red', alpha=0.1)
    else:
        ax.plot(angles_plot, worst_plot, color='red', linewidth=2,
                label='Worst Group', alpha=0.6)
        ax.plot(angles_plot, best_plot, color='blue', linewidth=2,
                label='Best Group', alpha=0.6)
        ax.fill(angles_plot, worst_plot, color='red', alpha=0.1)
        ax.fill(angles_plot, best_plot, color='blue', alpha=0.1)

    ax.set_xticks([])
    
    for angle, factor in zip(angles, factors):
        res = bias_results[factor]
        display = get_display_name(factor, config)#.replace('Pixel Spacing', 'PS')
        best_sg  = res['best_subgroup']
        worst_sg = res['worst_subgroup']

        if task == 'regression':
            a = res.get('raw_values', {}).get(best_sg, np.array([]))
            b = res.get('raw_values', {}).get(worst_sg, np.array([]))
        else:
            a = res['bootstrap'].get(best_sg,  np.array([]))
            b = res['bootstrap'].get(worst_sg, np.array([]))
        _, significance = _significance_test(a, b, task)

        # ── Metric value suffix ───────────────────────────────────────────
        if show_metric_value:
            bv = res['best_value']
            wv = res['worst_value']
            if task == 'regression':
                best_val_str  = f' {bv:.1f}%'
                worst_val_str = f' {wv:.1f}%'
            else:
                best_val_str  = f' {bv:.2f}'
                worst_val_str = f' {wv:.2f}'
        else:
            best_val_str = worst_val_str = ''

        label_best  = f'↑{best_sg}{significance}{best_val_str}'
        label_worst = f'↓{worst_sg}{worst_val_str}'

        children = []
        if show_factor_name:
            children.append(TextArea(display, textprops=dict(size=font_size + 3)))#, weight='bold')))
        if show_subgroup_names:
            children.append(TextArea(label_best,  textprops=dict(size=font_size - 2, color='blue')))
            children.append(TextArea(label_worst, textprops=dict(size=font_size - 2, color='red')))

        vpack = VPacker(children=children, align="center", pad=0, sep=1)
        ab = AnnotationBbox(vpack, (angle, ymax),
                            frameon=False, box_alignment=(0.5, 0.5))
        ax.add_artist(ab)

    metric_lbl = _metric_label(task, config.get('use_zscore', False), cls_metric)
    global_perf = config.get('global_metric')
    global_std  = config.get('global_metric_std')
    if global_perf is not None and not np.isnan(global_perf):
        unit = 'z' if (task == 'regression' and config.get('use_zscore')) else (
               '%' if task == 'regression' else '')
        fmt  = '.2f' if task == 'regression' else '.3f'
        if task == 'regression' and global_std is not None:
            global_str = f"Global {metric_lbl}: {global_perf:{fmt}} ± {global_std:{fmt}}{unit}"
        else:
            global_str = f"Global {metric_lbl}: {global_perf:{fmt}}{unit}"
    else:
        global_str = ''
    if show_title:
        ax.set_title(
            f"{config['experiment_name']}\n{metric_lbl}"
            + (f"\n{global_str}" if global_str else '')
            + f"\n{bias_label}"
            + f"\n{mean_gap_label}\n",
            fontsize=font_size + 5, pad=30,
        )
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.45), fontsize=font_size-8)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / 'radar_main.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Main radar saved: {save_path}")
    return str(save_path), bias_index, mean_gap, mean_rel_gap

# ==============================================================================
# VISUALIZATION – PER-FACTOR COMPARISON RADAR (subgroups as axes)
# ==============================================================================

def plot_radar_comparison_per_factor(bias_results, factor, config, task='regression',
                                     ylim=None, cls_metric='sensitivity', font_size=30):
    """
    Radar with one axis per subgroup for a given factor (single model).
    Displays the metric value of each subgroup.

    Parameters
    ----------
    ylim : (ymin, ymax) | None
        Override the y-axis range for cross-model comparability.
    cls_metric : str   'sensitivity' or 'aucroc'  (ignored for regression).
    """
    if factor not in bias_results:
        return None

    res = bias_results[factor]
    subgroups = res['subgroups']
    metric = res['metric_per_subgroup']
    counts = res['counts']
    n = len(subgroups)

    if n < 2:
        return None

    vals = [metric[sg] for sg in subgroups]

    # Scale – use _radar_ylim for consistency with other radars
    ymin, ymax, yticks, yticklabels = _radar_ylim(
        task, bias_results={factor: res}, cls_metric=cls_metric, ylim=ylim)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_plot = angles + [angles[0]]
    vals_plot = vals + [vals[0]]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size-8)
    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    ax.plot(angles_plot, vals_plot, color='teal', linewidth=2, alpha=0.6)
    ax.fill(angles_plot, vals_plot, color='teal', alpha=0.1)

    ax.set_xticks([])
    font_size = font_size if factor not in ['hospital', 'Birth Place'] else font_size - 5

    best_sg = res['best_subgroup']

    for angle, sg in zip(angles, subgroups):
        val = metric[sg]
        count = counts[sg]

        # Statistical test vs best subgroup
        stars = ''
        if sg != best_sg:
            if task == 'regression':
                a = res.get('raw_values', {}).get(sg, np.array([]))
                b = res.get('raw_values', {}).get(best_sg, np.array([]))
            else:
                a = res['bootstrap'].get(sg, np.array([]))
                b = res['bootstrap'].get(best_sg, np.array([]))
            _, stars = _significance_test(a, b, task)
        
        boot = res['bootstrap'].get(sg, np.array([]))    
        per25, per975 = np.round(np.percentile(boot, [2.5, 97.5]), 2)
        
        txt1 = TextArea(f'{sg}{stars}', textprops=dict(size=font_size, weight='bold'))
        txt2 = TextArea(f'n={count}', textprops=dict(size=font_size - 4, color='black'))
        if task == 'classification':
            txt3 = TextArea(f'{val:.2f}'+r'$_{[' + f'{per25}-{per975}' + r']}$', textprops=dict(size=font_size - 6, color='teal'))
        else:
            txt3 = TextArea(f'{val:.2f}%', textprops=dict(size=font_size - 4, color='teal'))

        vpack = VPacker(children=[txt1, txt2, txt3], align="center", pad=0, sep=1)
        ab = AnnotationBbox(vpack, (angle, ymax),
                            frameon=False, box_alignment=(0.5, 0.5))
        ax.add_artist(ab)

    display = get_display_name(factor, config)
    metric_lbl = _metric_label(task, config.get('use_zscore', False), cls_metric)
    ax.set_title(f"{display}\n{metric_lbl}", fontsize=font_size+4, pad=font_size*2)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    safe = factor.replace(' ', '_').replace('/', '_')
    save_path = out / f'radar_{safe}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Radar {factor}: {save_path}")
    return str(save_path)


def plot_all_comparison_radars(bias_results, config, task='regression',
                               ylim=None, cls_metric='sensitivity', font_size=30):
    paths = []
    for factor in bias_results:
        p = plot_radar_comparison_per_factor(
            bias_results, factor, config, task=task, ylim=ylim, cls_metric=cls_metric, font_size=font_size)
        if p:
            paths.append(p)
    return paths


# ==============================================================================
# VISUALIZATION – TWO-MODEL PER-FACTOR RADAR  (equiv. double_bias_analysis)
# ==============================================================================

def plot_radar_two_models_per_factor(
    bias_results_A,
    bias_results_B,
    factor,
    config,
    task='classification',
    name_A='Model A',
    name_B='Model B',
    path_save=None,
    font_size=24,
    ylim=None,
    cls_metric='sensitivity',
    show_title=True,
):
    """
    Radar with one axis per subgroup for a given factor, comparing two models.
    Equivalent to plot_double_bias_radar_by_quadrant from bias_utils.py.

    For each subgroup (axis):
      - teal line   : metric of model A
      - crimson line: metric of model B
      - label       : subgroup name, n=, value_A (teal), value_B (crimson)
      - stars       : Mann-Whitney U test between bootstrap_A and bootstrap_B
                      for that subgroup (model comparison, not subgroup comparison)

    Parameters
    ----------
    bias_results_A, bias_results_B : dict
        Unified results from compute_all_bias_metrics_*.
    factor : str
        The factor whose subgroups form the radar axes.
    ylim : (ymin, ymax) | None
        Shared y-axis range. Use compute_shared_scale() for cross-model alignment.
    cls_metric : str   'sensitivity' or 'aucroc'  (ignored for regression).
    path_save : str | None
        Directory to save the figure.

    Returns
    -------
    str | None : path to saved figure, or None if factor not available.
    """
    
    
    if factor not in bias_results_A or factor not in bias_results_B:
        return None

    res_A = bias_results_A[factor]
    res_B = bias_results_B[factor]

    # Subgroups: intersection of both models, ordered by A
    subgroups = [sg for sg in res_A['subgroups'] if sg in res_B['metric_per_subgroup']]
    if len(subgroups) < 2:
        return None

    metric_A = res_A['metric_per_subgroup']
    metric_B = res_B['metric_per_subgroup']
    counts_A = res_A['counts']
    counts_B = res_B['counts']
    
    vals_A = [metric_A[sg] for sg in subgroups]
    vals_B = [metric_B[sg] for sg in subgroups]

    # Y-axis scale
    if ylim is not None:
        ymin, ymax = ylim
    elif task == 'classification':
        ymin, ymax = (0.5, 1.0) if cls_metric == 'aucroc' else (0.0, 1.0)
    else:
        ymax = max(max(vals_A), max(vals_B)) * 1.15
        ymin = 0.0

    angles = np.linspace(0, 2 * np.pi, len(subgroups), endpoint=False).tolist()
    angles_plot = angles + [angles[0]]
    vals_A_plot = vals_A + [vals_A[0]]
    vals_B_plot = vals_B + [vals_B[0]]

    ymin, ymax, yticks, yticklabels = _radar_ylim(
        task,
        bias_results={factor: res_A},
        cls_metric=cls_metric,
        ylim=ylim,
    )

    _, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size//1.5)
    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    ax.plot(angles_plot, vals_A_plot, color=COLOR_A, linewidth=2, label=name_A, alpha=0.6)
    ax.plot(angles_plot, vals_B_plot, color=COLOR_B, linewidth=2, label=name_B, alpha=0.6)
    ax.fill(angles_plot, vals_A_plot, color=COLOR_A, alpha=0.1)
    ax.fill(angles_plot, vals_B_plot, color=COLOR_B, alpha=0.1)

    ax.set_xticks([])
    fs = font_size if factor not in ['hospital', 'Birth Place'] else max(font_size - 5, 16)

    for angle, sg in zip(angles, subgroups):
        val_a = metric_A[sg]
        val_b = metric_B[sg]
        count_A = counts_A.get(sg, '')
        count_B = counts_B.get(sg, '')
        
        # Statistical test: model A vs model B for this subgroup
        if task == 'regression':
            a = res_A.get('raw_values', {}).get(sg, np.array([]))
            b = res_B.get('raw_values', {}).get(sg, np.array([]))
        else:
            a = res_A['bootstrap'].get(sg, np.array([]))
            b = res_B['bootstrap'].get(sg, np.array([]))
        _, stars = _significance_test(a, b, task)
        
        boot = res_A['bootstrap'].get(sg, np.array([]))    
        per25_A, per975_A = np.round(np.percentile(boot, [2.5, 97.5]), 2)
        boot = res_B['bootstrap'].get(sg, np.array([]))    
        per25_B, per975_B = np.round(np.percentile(boot, [2.5, 97.5]), 2)
        
        starsa, starsb = '', ''
        
        if stars != "":
        
            if val_a < val_b:
                starsb = stars
            else:
                starsa = stars
                
        txt1 = TextArea(str(sg), textprops=dict(size=fs, weight='bold'))
        if count_A == count_B:
            txt2 = TextArea(f'n={count_A}', textprops=dict(size=fs - 4, color='black'))
            if task == 'classification':
                txt3 = TextArea(f'{val_a:.2f}'+starsa+r'$_{[' + f'{per25_A}-{per975_A}' + r']}$', textprops=dict(size=fs - 6, color=COLOR_A))
                txt4 = TextArea(f'{val_b:.2f}'+starsb+r'$_{[' + f'{per25_B}-{per975_B}' + r']}$', textprops=dict(size=fs - 6, color=COLOR_B))
                #txt3 = TextArea(f'{val_a:.2f}'+starsa+f'[{per25_A}-{per975_A}]', textprops=dict(size=fs - 6, color=COLOR_A))
                #txt4 = TextArea(f'{val_b:.2f}'+starsb+f'[{per25_B}-{per975_B}]', textprops=dict(size=fs - 6, color=COLOR_B))
            else:
                txt3 = TextArea(f'{val_a:.2f}%'+starsa, textprops=dict(size=fs - 4, color=COLOR_A))
                txt4 = TextArea(f'{val_b:.2f}%'+starsb, textprops=dict(size=fs - 4, color=COLOR_B))

            vpack = VPacker(children=[txt1, txt2, txt3, txt4], align="center", pad=0, sep=1)
            
            ab = AnnotationBbox(vpack, (angle, ymax),
                                frameon=False, box_alignment=(0.5, 0.5))
            ax.add_artist(ab)
        
        else:
            txt2a = TextArea(f'n=', textprops=dict(size=fs//1.5 , color='black'))
            txt2b = TextArea(f'{count_A}, ', textprops=dict(size=fs//1.5 , color=COLOR_A))
            txt2c = TextArea(f'{count_B}', textprops=dict(size=fs//1.5 , color=COLOR_B))
            txt2 = HPacker(children=[txt2a, txt2b, txt2c], align="center", pad=0, sep=0)
            if task == 'classification':
                txt3 = TextArea(f'{val_a:.2f}'+starsa+r'$_{[' + f'{per25_A}-{per975_A}' + r']}$', textprops=dict(size=fs - 6, color=COLOR_A))
                txt4 = TextArea(f'{val_b:.2f}'+starsb+r'$_{[' + f'{per25_B}-{per975_B}' + r']}$', textprops=dict(size=fs - 6, color=COLOR_B))
            else:
                txt3 = TextArea(f'{val_a:.2f}%'+starsa, textprops=dict(size=fs - 4, color=COLOR_A))
                txt4 = TextArea(f'{val_b:.2f}%'+starsb, textprops=dict(size=fs - 4, color=COLOR_B))

            vpack = VPacker(children=[txt1, txt2, txt3, txt4], align="center", pad=0, sep=1)
            
            #ab = AnnotationBbox(vpack, (angle, ymax),
            #                    frameon=False, box_alignment=(0.5, 0.5))
            #ax.add_artist(ab)
            
            #if task == 'classification':
                #txt3a = TextArea(f'{val_a:.2f}'+stars, textprops=dict(size=fs - 4, color=COLOR_A))
            #    txt3b = TextArea(f'n={count_A}'+starsa, textprops=dict(size=fs - 8, color=COLOR_A))
                #txt3 = HPacker(children=[txt3a, txt3b], align="center", pad=0, sep=4)
               
                #txt4a = TextArea(f'{val_b:.2f}', textprops=dict(size=fs - 4, color=COLOR_B))
            #    txt4b = TextArea(f'n={count_B}'+starsb, textprops=dict(size=fs - 8, color=COLOR_B))
                #txt4 = HPacker(children=[txt4a, txt4b], align="center", pad=0, sep=4)
            #else:
            #    txt3 = TextArea(f'{val_a:.2f}%'+stars+ f'(n={count_A})', textprops=dict(size=fs - 4, color=COLOR_A))
            #    txt4 = TextArea(f'{val_b:.2f}%'+ f'(n={count_B})', textprops=dict(size=fs - 4, color=COLOR_B))

            #vpack = VPacker(children=[txt1, txt3b, txt4b], align="center", pad=0, sep=1)
            
            ab = AnnotationBbox(vpack, (angle, 1.3*ymax), 
                                frameon=False, box_alignment=(0.5, 0.5))
            ab.set_clip_on(False)
            ax.set_ylim(ymin, ymax*1.3)
            ax.add_artist(ab)
           # ax.spines['polar'].set_visible(False)

    metric_lbl = _metric_label(task, config.get('use_zscore', False), cls_metric)
    if show_title:
        ax.set_title(f"{get_display_name(factor, config)}\n{metric_lbl}\n", fontsize=font_size+5, pad=60)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), fontsize=font_size-8)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    if path_save:
        os.makedirs(path_save, exist_ok=True)
        safe = factor.replace(' ', '_').replace('/', '_')
        save_path = os.path.join(path_save, f'radar_two_models_{safe}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Two-model radar {factor}: {save_path}")
        plt.close()
        return save_path

    plt.close()
    return None


def plot_all_two_models_radars(
    bias_results_A,
    bias_results_B,
    config,
    task='classification',
    name_A='Model A',
    name_B='Model B',
    path_save=None,
    font_size=24,
    ylim=None,
    cls_metric='sensitivity',
    show_title=True
):
    """
    Generate a two-model comparison radar for every factor present in both
    bias_results_A and bias_results_B.  Equivalent to double_bias_analysis().

    After generating all per-factor radars, prints and returns a summary of
    how many subgroups improved / became worse when switching from A to B,
    and how many of those changes are statistically significant (p < 0.05,
    Mann-Whitney U two-sided on bootstrap distributions).

    Parameters
    ----------
    path_save : str | None
        Output directory.  Defaults to config['output_dir']/two_models/.
    ylim : (ymin, ymax) | None
        Shared scale.  Compute once with compute_shared_scale() and reuse.

    Returns
    -------
    tuple[list[str], dict] :
        paths   – list of saved figure paths
        summary – dict with keys n_total, n_improved, n_sig_improved,
                  n_worse, n_sig_worse
    """
    if path_save is None:
        path_save = os.path.join(config.get('output_dir', '.'), 'two_models')

    all_factors = [f for f in bias_results_A if f in bias_results_B]

    # ── Generate per-factor radars ─────────────────────────────────────────────
    paths = []
    for factor in all_factors:
        p = plot_radar_two_models_per_factor(
            bias_results_A, bias_results_B, factor, config,
            task=task, name_A=name_A, name_B=name_B,
            path_save=path_save, font_size=font_size, ylim=ylim, cls_metric=cls_metric, show_title=show_title)
        if p:
            paths.append(p)

    images = [Image.open(p) for p in paths]
    widths, heights = zip(*(im.size for im in images))
    max_width, max_height = max(widths), max(heights)
 
    n_cols = n_cols or min(3, len(images))
    n_rows = (len(images) + n_cols - 1) // n_cols
 
    total_width = n_cols * max_width
    total_height = n_rows * max_height
    concatenated = Image.new('RGB', (total_width, total_height), "white")
    draw = ImageDraw.Draw(concatenated)
 
    for idx, im in enumerate(images):
        col = idx % n_cols
        row = idx // n_cols
        x_offset = col * max_width
        y_offset = row * max_height
        concatenated.paste(im, (x_offset, y_offset))
 
    # grid separator lines
    for col in range(1, n_cols):
        x = col * max_width
        draw.line([(x, 0), (x, total_height)], fill="black", width=3)
    for row in range(1, n_rows):
        y = row * max_height
        draw.line([(0, y), (total_width, y)], fill="black", width=3)
 
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    save_path = save_path or (out / 'radar_segmentation.png')
    concatenated.save(save_path)
 
    # for im, p in zip(images, image_paths):
    #     im.close()
    #     os.remove(p)

    # ── Count improved / worse subgroups across all factors ───────────────────
    n_total = n_improved = n_sig_improved = n_worse = n_sig_worse = 0

    for factor in all_factors:
        res_A = bias_results_A[factor]
        res_B = bias_results_B[factor]
        subgroups = [sg for sg in res_A['subgroups']
                     if sg in res_B['metric_per_subgroup']]

        for sg in subgroups:
            n_total += 1
            val_a = res_A['metric_per_subgroup'][sg]
            val_b = res_B['metric_per_subgroup'][sg]

            # Direction: is B better than A?
            b_is_better = val_b < val_a if task == 'regression' else val_b > val_a

            # Statistical significance
            if task == 'regression':
                a = res_A.get('raw_values', {}).get(sg, np.array([]))
                b = res_B.get('raw_values', {}).get(sg, np.array([]))
            else:
                a = res_A['bootstrap'].get(sg, np.array([]))
                b = res_B['bootstrap'].get(sg, np.array([]))
            p_val, _ = _significance_test(a, b, task)
            is_sig = p_val < 0.05

            if b_is_better:
                n_improved += 1
                if is_sig:
                    n_sig_improved += 1
            else:
                n_worse += 1
                if is_sig:
                    n_sig_worse += 1

    summary = dict(
        n_total=n_total,
        n_improved=n_improved,
        n_sig_improved=n_sig_improved,
        n_worse=n_worse,
        n_sig_worse=n_sig_worse,
    )
    print(f"\n{'─'*55}")
    print(f"  Subgroup summary  {name_A} → {name_B}  ({task})")
    print(f"{'─'*55}")
    print(f"  Improved   : {n_improved:3d}/{n_total}  "
          f"(significantly: {n_sig_improved}/{n_total})")
    print(f"  Worse      : {n_worse:3d}/{n_total}  "
          f"(significantly: {n_sig_worse}/{n_total})")
    print(f"{'─'*55}\n")

    return paths, summary


# ==============================================================================
# VISUALIZATION – TWO-METHOD BIAS COMPARISON RADAR
# ==============================================================================
def compare_bias_radar_two_methods(
    bias_dict_A,
    bias_dict_B,
    ordered_vars,
    task='classification',
    name_A="Method A",
    name_B="Method B",
    title="Bias comparison",
    scaling=False,
    remove_ticks=False,
    path_save=None,
    font_size=11,
):
    """
    Compare the bias of two methods on a shared radar chart.

    Parameters
    ----------
    bias_dict_A, bias_dict_B : dict
        Unified results from compute_all_bias_metrics_regression or
        compute_all_bias_metrics_classification. Required keys per factor:
        'best_value', 'worst_value', 'best_subgroup', 'worst_subgroup', 'bootstrap'.
    ordered_vars : list[str]
        Factors to display (defines the order of radar axes).
    task : str
        'classification' -> 0-1 axis, higher = better (sensitivity)
        'regression'     -> auto % axis, lower = better (MRE)
    scaling : bool
        If True, scale B so that mean(best_B) == mean(best_A).
    path_save : str | None
        Output directory. If None, the figure is not saved.
    font_size : int
        Font size for angular tick labels.

    Returns
    -------
    float : DSC of the bias gap areas between A and B.
    """
    # Keep only variables available in both dicts
    vars_ok = [v for v in ordered_vars if v in bias_dict_A and v in bias_dict_B]
    if len(vars_ok) < 2:
        raise ValueError(f"Fewer than 2 common variables. "
                         f"Available in A: {list(bias_dict_A)}, B: {list(bias_dict_B)}")

    best_A = np.array([bias_dict_A[v]['best_value'] for v in vars_ok])
    worst_A = np.array([bias_dict_A[v]['worst_value'] for v in vars_ok])
    best_B = np.array([bias_dict_B[v]['best_value'] for v in vars_ok])
    worst_B = np.array([bias_dict_B[v]['worst_value'] for v in vars_ok])

    # Optional scaling: align mean of best groups between methods
    if scaling:
        mean_A = np.mean(best_A)
        mean_B = np.mean(best_B)
        if mean_A > 0 and mean_B > 0:
            scale = mean_A / mean_B
            best_B = best_B * scale
            worst_B = worst_B * scale

    # Clip to [0, 1] for classification
    if task == 'classification':
        best_A = np.clip(best_A, 0, 1)
        worst_A = np.clip(worst_A, 0, 1)
        best_B = np.clip(best_B, 0, 1)
        worst_B = np.clip(worst_B, 0, 1)

    # Gaps represent the extent of bias per factor
    if task == 'classification':
        gap_A = best_A - worst_A   # positive: best > worst (sensitivity)
        gap_B = best_B - worst_B
    else:
        gap_A = worst_A - best_A   # positive: worst > best (MRE)
        gap_B = worst_B - best_B

    gap_A = np.maximum(gap_A, 0)
    gap_B = np.maximum(gap_B, 0)

    # Close the radar loop
    N = len(vars_ok)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    def _close(arr):
        return np.concatenate([arr, [arr[0]]])

    best_A, worst_A = _close(best_A), _close(worst_A)
    best_B, worst_B = _close(best_B), _close(worst_B)
    gap_A, gap_B = _close(gap_A), _close(gap_B)

    # DSC of gap areas
    def _radar_area(r, theta):
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return 0.5 * np.abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))

    area_A = _radar_area(gap_A, angles)
    area_B = _radar_area(gap_B, angles)
    area_inter = _radar_area(np.minimum(gap_A, gap_B), angles)
    dsc = 2 * area_inter / (area_A + area_B + 1e-8)

    # Radial scale
    if task == 'classification':
        ylim = (0, 1)
        yticks = [0.2, 0.4, 0.6, 0.8]
        yticklabels = ['0.2', '0.4', '0.6', '0.8']
    else:
        all_vals = np.concatenate([best_A, worst_A, best_B, worst_B])
        ymax = max(np.ceil(np.nanmax(all_vals) / 2) * 2, 6.0)
        ylim = (0, ymax)
        step = 1 if ymax <= 10 else 2
        yticks = list(np.arange(0, ymax + 0.01, step))
        yticklabels = [str(int(t)) for t in yticks]

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Helvetica Neue", "Times New Roman", "DejaVu Serif"],
        "axes.unicode_minus": False,
    })

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='black', size=font_size-8)
    ax.set_yticklabels([])

    if task == 'classification':
        ax.plot(angles, best_A, color=COLOR_A, lw=2, label=f'{name_A} best group')
        ax.plot(angles, worst_A, color=COLOR_A, lw=2, linestyle='--', label=f'{name_A} worst group')
        ax.plot(angles, best_B, color=COLOR_B, lw=2, label=f'{name_B} best group')
        ax.plot(angles, worst_B, color=COLOR_B, lw=2, linestyle='--', label=f'{name_B} worst group')
    else:
        # Regression: solid = best group (low MRE), dashed = worst group (high MRE)
        ax.plot(angles, best_A, color=COLOR_A, lw=2, label=f'{name_A} best group')
        ax.plot(angles, worst_A, color=COLOR_A, lw=2, linestyle='--', label=f'{name_A} worst group')
        ax.plot(angles, best_B, color=COLOR_B, lw=2, label=f'{name_B} best group')
        ax.plot(angles, worst_B, color=COLOR_B, lw=2, linestyle='--', label=f'{name_B} worst group')

    # Bias gap area (filled)
    ax.fill(angles, gap_A, color=COLOR_A, alpha=0.10)
    ax.fill(angles, gap_B, color=COLOR_B, alpha=0.10)

    if remove_ticks:
        ax.set_xticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    else:
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(vars_ok, fontsize=font_size)

    ax.set_title(f"{title}\nDSC gap = {dsc:.3f}\n", fontsize=font_size + 7)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.45), fontsize=font_size - 10)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    if path_save:
        os.makedirs(path_save, exist_ok=True)
        save_path = os.path.join(path_save, 'bias_radar_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Comparison saved: {save_path}")

    plt.close()
    return dsc


# ==============================================================================
# EXPORT
# ==============================================================================

def save_metrics_csv(bias_results, config, df=None, task='regression'):
    rows = []

    for factor, res in bias_results.items():
        best_sg = res['best_subgroup']
        for sg in res['subgroups']:
            val = res['metric_per_subgroup'][sg]

            # Statistical test vs best subgroup
            if sg == best_sg:
                p_value, significance = 1.0, ''
            else:
                if task == 'regression':
                    a = res.get('raw_values', {}).get(sg, np.array([]))
                    b = res.get('raw_values', {}).get(best_sg, np.array([]))
                else:
                    a = res['bootstrap'].get(sg, np.array([]))
                    b = res['bootstrap'].get(best_sg, np.array([]))
                p_value, _ = _significance_test(a, b, task)
                significance = ('***' if p_value < 0.001 else
                                '**' if p_value < 0.01 else
                                '*' if p_value < 0.05 else '')

            rows.append({
                'experiment': config['experiment_name'],
                'task': task,
                'factor': factor,
                'subgroup': sg,
                'metric_value': val,
                'n_samples': res['counts'][sg],
                'p_value': p_value,
                'significance': significance,
                'is_best': sg == best_sg,
            })

    df_out = pd.DataFrame(rows)
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'metrics.csv'
    df_out.to_csv(csv_path, index=False)
    print(f"  Metrics CSV saved: {csv_path}")
    return str(csv_path)


def save_config_json(config):
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    cfg = config.copy()
    cfg['selected_factors'] = list(cfg['selected_factors'])
    json_path = out / 'config.json'
    with open(json_path, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f"  Config JSON saved: {json_path}")
    return str(json_path)


def save_experiment_results(bias_results, config, df=None, task='regression',
                            ylim=None, cls_metric='sensitivity',
                            show_factor_name=True, show_metric_value=False,
                            show_subgroup_names=True, show_title=True):
    paths = {}
    print(config)
    paths['radar_main'], paths['bias_index'], paths['mean_abs_gap'], paths['mean_rel_gap'] = plot_radar_main(
        bias_results, config, task=task,
        ylim=config['y_lim'], cls_metric=cls_metric, font_size=config['font_size'],
        show_factor_name=show_factor_name, show_metric_value=show_metric_value,
        show_subgroup_names=show_subgroup_names, show_title = show_title
    )
    paths['radar_comparisons'] = plot_all_comparison_radars(bias_results, config, task=task,
                                                            ylim=ylim, cls_metric=cls_metric, font_size=config['font_size'])
    paths['metrics_csv'] = save_metrics_csv(bias_results, config, df=df, task=task)
   # paths['config_json'] = save_config_json(config)

    n_files = len(paths['radar_comparisons']) + 3
    print(f"\n{'='*70}")
    print(f"ANALYSIS COMPLETE: {config['experiment_name']}  ({task})")
    print(f"Output directory : {config['output_dir']}")
    print(f"Files saved      : {n_files}")
    print(f"Mean |worst - best| (all factors) : {paths['mean_abs_gap']:.3f}  ({paths['mean_rel_gap']:.1f}%)")
    print(f"{'='*70}\n")
    return paths


# ==============================================================================
# GLOBAL PERFORMANCE COMPARISON
# ==============================================================================

def compare_global_performances(df_A, df_B, name_A='A', name_B='B',
                                 task='regression',
                                 config_A=None, config_B=None,
                                 cls_metric='sensitivity'):
    """
    Statistical comparison of global performance between two models.

    Regression    : Welch's t-test on raw MRE arrays.
    Classification: Mann-Whitney U on bootstrap sensitivity/AUC distributions
                    (200 iterations).

    Prints a formatted summary and returns a result dict with keys:
      mean_A, std_A, mean_B, std_B, p, stars.
    """
    print(f"\n{'─'*55}")
    print(f"  Global performance comparison  {name_A} vs {name_B}  ({task})")
    print(f"{'─'*55}")

    if task == 'regression':
        mre_A = df_A['mre'].dropna().values
        mre_B = df_B['mre'].dropna().values
        mean_A, std_A = float(mre_A.mean()), float(mre_A.std())
        mean_B, std_B = float(mre_B.mean()), float(mre_B.std())
        p, stars = _significance_test(mre_A, mre_B, task='regression')
        unit = '%'
        print(f"  {name_A}: {mean_A:.2f} ± {std_A:.2f}{unit}  (n={len(mre_A)})")
        print(f"  {name_B}: {mean_B:.2f} ± {std_B:.2f}{unit}  (n={len(mre_B)})")
        print(f"  Welch t-test: p={p:.4f}  {stars if stars else 'n.s.'}")
    else:
        label_col  = (config_A or {}).get('label_col', 'label')
        pred_col_A = (config_A or {}).get('pred_col',  'confidence')
        pred_col_B = (config_B or {}).get('pred_col',  'confidence')
        if cls_metric == 'aucroc':
            boot_A = bootstrap_aucs(df_A, label_col, pred_col_A, n_iterations=1000)
            boot_B = bootstrap_aucs(df_B, label_col, pred_col_B, n_iterations=1000)
        else:
            boot_A = bootstrap_sensitivities(df_A, label_col, pred_col_A, n_iterations=1000)
            boot_B = bootstrap_sensitivities(df_B, label_col, pred_col_B, n_iterations=1000)
        mean_A, std_A = float(np.mean(boot_A)), float(np.std(boot_A))
        mean_B, std_B = float(np.mean(boot_B)), float(np.std(boot_B))
        p, stars = _significance_test(np.array(boot_A), np.array(boot_B), task='classification')
        lbl = 'AUC-ROC' if cls_metric == 'aucroc' else 'Sens.@Sp=85%'
        print(f"  {name_A}: {mean_A:.3f} ± {std_A:.3f}  [{lbl}]")
        print(f"  {name_B}: {mean_B:.3f} ± {std_B:.3f}  [{lbl}]")
        print(f"  Mann-Whitney U: p={p:.4f}  {stars if stars else 'n.s.'}")

    print(f"{'─'*55}\n")
    return dict(mean_A=mean_A, std_A=std_A, mean_B=mean_B, std_B=std_B, p=p, stars=stars)


# ==============================================================================
# MAIN PIPELINE – REGRESSION
# ==============================================================================

def run_regression_analysis(config):
    """
    Full bias analysis pipeline for a regression task.

    Config keys
    -----------
    experiment_name   : str
    output_base_dir   : str
    metadata_csv      : str   path to fixed_full_DS.csv
    prediction_csv    : str   path to predictions CSV
    prediction_column : str   column name with predictions
    gt_column         : str   ground-truth column (e.g. 'scan_weight_ocr_grams')
    use_zscore        : bool  True -> MAE in z-score units, False -> MRE in %
    selected_factors  : list  factors to analyse
    min_group_size    : int   minimum samples per subgroup (default 30)
    n_bins            : int   bins for continuous factors (default 5)
    factor_display_names : dict (optional)

    Returns
    -------
    dict : {'bias_results', 'file_paths', 'df'}
    """
    config.setdefault('min_group_size', 30)
    config.setdefault('n_bins', 5)
    config.setdefault('use_zscore', False)
    config['output_dir'] = os.path.join(config['output_base_dir'], config['experiment_name'])

    print(f"\n{'='*70}")
    print(f"REGRESSION ANALYSIS: {config['experiment_name']}")
    print(f"{'='*70}\n")

    print("STEP 1: Loading data...")
    df = load_and_merge_data(config)

    print("\nSTEP 2: Computing MRE / MAE...")
    df = add_mre_column(df, config)
    config['global_metric'], config['global_metric_std'] = compute_global_performance(df, config, task='regression')
    label = "MAE (z-score)" if config['use_zscore'] else "MRE (%)"
    print(f"  Global {label}: {config['global_metric']:.2f} ± {config['global_metric_std']:.2f}")

    print("\nSTEP 3: Preparing factors...")
    df = prepare_factors(df, config['selected_factors'], config['n_bins'])

    print("\nSTEP 4: Computing bias metrics...")
    bias_results = compute_all_bias_metrics_regression(df, config)

    print("\nSTEP 5: Generating visualizations...")
    file_paths = save_experiment_results(
        bias_results, config, df=df, task='regression',
        show_factor_name=config.get('show_factor_name', True),
        show_metric_value=config.get('show_metric_value', False),
        show_subgroup_names=config.get('show_subgroup_names', True),
        show_title=config.get('show_title', True),
    )

    return {'bias_results': bias_results, 'file_paths': file_paths, 'df': df}


# ==============================================================================
# MAIN PIPELINE – CLASSIFICATION
# ==============================================================================

def run_classification_analysis(config):
    """
    Full bias analysis pipeline for a classification task.

    Config keys
    -----------
    experiment_name   : str
    output_base_dir   : str
    Data — one of the following three options:
      df              : pd.DataFrame  pre-built dataframe (labels + scores + factors)
      metadata_csv +
      prediction_csv  : str  auto-load & merge, taking intersection on merge_col
                             (mirrors the test_from_pandas / preprocess_dataframe pattern)
      data_csv        : str  path to a single pre-merged CSV
    merge_col         : str  join column for metadata/prediction merge (default 'image_dir_clean')
    prepare_fn        : callable(df_meta) -> df_meta  |  None
                        Column renaming, unit scaling, derived columns, anonymisation…
                        Applied to the metadata CSV before the intersection step.
                        See load_and_merge_classification_data for a full example.
    label_col         : str  binary label column (default 'label')
    pred_col          : str  prediction score column (default 'confidence')
    cls_metric        : str  'sensitivity' (default) or 'aucroc'
    selected_factors  : list
    min_group_size    : int  (default 100)
    n_bins            : int  (default 5)
    factor_display_names : dict (optional)

    Returns
    -------
    dict : {'bias_results', 'file_paths', 'df'}
    """
    config.setdefault('min_group_size', 100)
    config.setdefault('n_bins', 5)
    config.setdefault('label_col', 'label')
    config.setdefault('pred_col', 'confidence')
    config.setdefault('cls_metric', 'sensitivity')
    config['output_dir'] = os.path.join(config['output_base_dir'], config['experiment_name'])
    isolate_fn = config.get('isolate_fn', None)
    print(f"\n{'='*70}")
    print(f"CLASSIFICATION ANALYSIS: {config['experiment_name']}")
    print(f"{'='*70}\n")

    # Load dataframe — three options (in priority order):
    #   1. 'df'                          pre-built dataframe
    #   2. 'metadata_csv'+'prediction_csv'  load & merge (mirrors test_from_pandas)
    #   3. 'data_csv'                    single already-merged CSV
    if 'df' in config:
        df = config['df'].copy()
        print(f"  Dataframe provided: {len(df)} rows")
    elif 'metadata_csv' in config and 'prediction_csv' in config:
        df = load_and_merge_classification_data(config)
    elif 'data_csv' in config:
        print(f"  Loading data: {config['data_csv']}")
        df = pd.read_csv(config['data_csv'], low_memory=False)
        print(f"  {len(df)} rows loaded")
    else:
        raise ValueError(
            "Provide one of: 'df' (DataFrame), "
            "'metadata_csv'+'prediction_csv' (auto merge), "
            "or 'data_csv' (pre-merged CSV)."
        )

    print("\nSTEP 1: Preparing factors...")
    df = prepare_factors(df, config['selected_factors'], config['n_bins'])
    
    if isolate_fn is not None:
        df = isolate_fn(df)
        
    metric_label = 'AUC-ROC' if config['cls_metric'] == 'aucroc' else 'sensitivity @ Sp=85%'
    config['global_metric'], config['CI'] = compute_global_performance(
        df, config, task='classification', cls_metric=config['cls_metric'])
    print(f"\nSTEP 2: Computing bias metrics ({metric_label})...")
    print(f"  Global {metric_label}: {config['global_metric']:.3f}{config['CI']}")
    bias_results = compute_all_bias_metrics_classification(df, config)

    print("\nSTEP 3: Generating visualizations...")
    file_paths = save_experiment_results(
        bias_results, config, df=df, task='classification',
        cls_metric=config['cls_metric'],
        show_factor_name=config.get('show_factor_name', True),
        show_metric_value=config.get('show_metric_value', False),
        show_subgroup_names=config.get('show_subgroup_names', True),
        show_title=config.get('show_title', True)
    )

    return {'bias_results': bias_results, 'file_paths': file_paths, 'df': df}


# ==============================================================================
# BIAS COMPUTATION – SEGMENTATION (continuous per-subject score, e.g. DSC/NSD)
# ==============================================================================
# Design notes
# ------------
# A segmentation "score" (DSC, NSD, HD95…) is one continuous value per subject,
# like MRE in the regression pipeline — but unlike MRE, HIGHER is BETTER
# (like sensitivity/AUC in the classification pipeline).
#
# Unlike classification (which relies on bootstrap distributions for both
# significance testing and CI reporting, since sensitivity/AUC are threshold
# metrics that need resampling), a segmentation score is already one plain
# continuous value per subject. So the whole segmentation pipeline is
# bootstrap-free:
#   - best/worst direction        -> like classification (max = best)
#   - subgroup dispersion         -> mean ± SD (std) instead of a bootstrap CI
#   - significance between groups -> a DIRECT two-sample test on the raw
#                                    per-subject values of the two subgroups
#                                    (Welch's t-test, independent samples,
#                                    unequal variance), never a bootstrap.
#   - model-vs-model significance -> same direct t-test on the two models'
#                                    raw per-subject values for that subgroup.
#
# Expected input dataframe (as produced upstream, e.g. df_test_chop grouped
# back to subject level):
#   - one row per subject (or per slice — see min_group_size / aggregation
#     note in run_segmentation_analysis)
#   - a score column (default name 'dsc') with the per-subject DSC
#   - the meta/factor columns you want to test for bias (Age, Vendor, ...)


def _significance_test_segmentation(values_a, values_b):
    """
    Direct two-sample test between two independent subgroups' raw scores.
    mannwhitneyu's t-test (independent samples) — no bootstrap.

    Returns (p_value, stars) with stars: '***' p<0.001 | '**' p<0.01 |
    '*' p<0.05 | '' otherwise.
    """
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    if len(values_a) < 2 or len(values_b) < 2:
        return 1.0, ''
    try:
        _, p = mannwhitneyu(values_a, values_b)
        stars = ('***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '')
        return float(p), stars
    except Exception:
        return 1.0, ''

def _significance_test_segmentation_dep(values_a, values_b):
    """
    Direct two-sample test between two dependent subgroups' raw scores.
    Wilcoxon's t-test (dependent samples) — no bootstrap.

    Returns (p_value, stars) with stars: '***' p<0.001 | '**' p<0.01 |
    '*' p<0.05 | '' otherwise.
    """
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    if len(values_a) < 2 or len(values_b) < 2:
        return 1.0, ''
    try:
        _, p = wilcoxon(values_a, values_b)
        stars = ('***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '')
        return float(p), stars
    except Exception:
        return 1.0, ''

    
def compute_bias_per_factor_segmentation(df, factor, score_col='dsc', min_group_size=30):
    """
    Compute mean + SD segmentation score (e.g. DSC) for each subgroup of a
    factor. Mirrors compute_bias_per_factor_regression, except the best
    subgroup is the one with the HIGHEST mean score (like classification),
    not the lowest. No bootstrap: dispersion is the plain sample SD, and
    significance (computed downstream) is a direct Welch t-test on raw values.

    Returns
    -------
    dict | None :
        'subgroups'           : list[str]        valid subgroups, sorted
        'metric_per_subgroup'  : dict[str, float]  mean score per subgroup
        'std_per_subgroup'     : dict[str, float]  SD of the score per subgroup
        'raw_values'           : dict[str, array]  per-subject scores per subgroup
        'counts'                : dict[str, int]
        'best_subgroup' / 'worst_subgroup' / 'best_value' / 'worst_value'
    """
    df_f = df[df[factor].notna() & df[score_col].notna()].copy()
    group_counts = df_f[factor].value_counts()
    valid = group_counts[group_counts >= min_group_size].index

    if len(valid) < 2:
        return None

    if pd.api.types.is_categorical_dtype(df_f[factor]):
        sorted_groups = [g for g in df_f[factor].cat.categories if g in valid]
    else:
        sorted_groups = sorted(valid, key=extract_numeric_start)

    metric, std, counts, raw_vals = {}, {}, {}, {}
    for sg in sorted_groups:
        sub = df_f[df_f[factor] == sg][score_col].dropna().values
        if len(sub) == 0:
            continue
        metric[sg] = float(sub.mean())
        std[sg] = float(sub.std(ddof=1)) if len(sub) > 1 else 0.0
        counts[sg] = len(sub)
        raw_vals[sg] = sub  # used directly by the Welch t-test, no bootstrap

    if len(metric) < 2:
        return None

    valid_sorted = [sg for sg in sorted_groups if sg in metric]
    best = max(metric, key=metric.get)    # highest DSC = best
    worst = min(metric, key=metric.get)   # lowest DSC = worst

    return {
        'subgroups': valid_sorted,
        'metric_per_subgroup': metric,
        'std_per_subgroup': std,
        'raw_values': raw_vals,
        'counts': counts,
        'best_subgroup': best,
        'worst_subgroup': worst,
        'best_value': metric[best],
        'worst_value': metric[worst],
    }


def compute_all_bias_metrics_segmentation(df, config):
    """Run compute_bias_per_factor_segmentation for all selected factors."""
    score_col = config.get('score_col', 'dsc')
    results = {}
    for factor in config['selected_factors']:
        if factor not in df.columns:
            print(f"  [skip] '{factor}' not found in dataframe")
            continue
        if df[factor].notna().sum() == 0:
            print(f"  [skip] '{factor}' has no data")
            continue
        res = compute_bias_per_factor_segmentation(
            df, factor, score_col=score_col, min_group_size=config['min_group_size'])
        if res:
            results[factor] = res
            print(f"  [ok] {factor}: {len(res['subgroups'])} subgroups, "
                  f"{score_col} {res['worst_value']:.3f} - {res['best_value']:.3f}")
        else:
            print(f"  [skip] {factor}: not enough valid subgroups")
    return results


def compute_global_performance_segmentation(df, config):
    """
    Global (non-subgroup) mean +/- SD of the segmentation score across the
    full dataframe. This is the segmentation equivalent of the CI reported
    for classification (config['CI'], a bootstrap percentile interval): here
    dispersion is simply the sample standard deviation, no bootstrap.
    """
    score_col = config.get('score_col', 'dsc')
    vals = df[score_col].dropna()
    if len(vals) == 0:
        return np.nan, np.nan
    return float(vals.mean()), float(vals.std(ddof=1))


# ==============================================================================
# VISUALIZATION – SEGMENTATION RADARS
# ==============================================================================

def _radar_ylim_segmentation(bias_results=None, ylim=None):
    """
    Return (ymin, ymax, yticks, yticklabels) for a segmentation radar.

    Unlike classification (fixed 0-1 axis), DSC values are usually clustered
    in a narrow high range (e.g. 0.75-0.95), so by default we zoom the axis
    to the data instead of always showing the full 0-1 range. Pass
    config['y_lim'] = (ymin, ymax) to override (e.g. (0, 1) for a
    publication-consistent scale across figures) — same override mechanism
    as _radar_ylim(task='classification', ylim=...).
    """
    if ylim is not None:
        ymin, ymax = ylim
        step = 0.1 if (ymax - ymin) <= 0.6 else 0.2
        ticks = [round(t, 2) for t in np.arange(ymin + step, ymax, step)]
        return ymin, ymax, ticks, [f'{t:.2f}' for t in ticks]

    all_vals = [v for res in bias_results.values()
                for v in [res['best_value'], res['worst_value']]]
    actual_min = min(all_vals)
    ymin = max(np.floor(actual_min * 10) / 10 - 0.1, 0.0)
    ymax = 1.0
    step = 0.1
    ticks = [round(t, 2) for t in np.arange(ymin + step, ymax, step)]
    return ymin, ymax, ticks, [f'{t:.1f}' for t in ticks]


def plot_radar_main_segmentation(bias_results, config, ylim=None, font_size=30,
                                 show_factor_name=True, show_metric_value=False,
                                 show_subgroup_names=True, show_title=True,
                                 metric_label='DSC'):
    """
    Radar showing best/worst group for each factor, for a segmentation score.
    Visual equivalent of plot_radar_main(task='classification'): blue = best
    group, red = worst group.

    Dispersion style ("CI equivalent"): the global performance in the title
    is reported as mean ± SD (config['global_metric'] ± config['global_metric_std']),
    exactly like the ± std shown for regression — never a bootstrap CI.  If
    show_metric_value=True, each subgroup label also shows its mean ± SD.

    Significance annotation (*/**/***) next to the best-group label uses a
    direct Welch t-test on the raw per-subject scores of best vs worst
    subgroup — no bootstrap.

    Supports config['quadrants'] exactly like plot_radar_main.
    """
    if not bias_results:
        print("Warning: no bias results to plot")
        return None

    quadrant_def = config.get('quadrants', None)

    if quadrant_def:
        n_quads      = len(quadrant_def)
        deg_per_quad = 360.0 / n_quads
        factors      = []
        angle_map    = {}

        for q_idx, q in enumerate(quadrant_def):
            start_deg  = q_idx * deg_per_quad
            end_deg    = start_deg + deg_per_quad
            vars_in_q  = [v for v in q['vars'] if v in bias_results]
            if not vars_in_q:
                continue
            theta_range = np.linspace(start_deg, end_deg, len(vars_in_q) + 2)[1:-1]
            for n_var, (var, angle_deg) in enumerate(zip(vars_in_q, theta_range)):
                if len(vars_in_q) == 2:
                    if n_var == 0:
                        angle_deg -= deg_per_quad / 16
                    elif n_var == len(vars_in_q) - 1:
                        angle_deg += deg_per_quad / 20
                elif len(vars_in_q) == 3:
                    if n_var == 0:
                        angle_deg -= deg_per_quad / 20
                    elif n_var == len(vars_in_q) - 1:
                        angle_deg += deg_per_quad / 20
                angle_map[var] = np.deg2rad(angle_deg)
                factors.append(var)

        unlisted = [f for f in bias_results if f not in angle_map]
        if unlisted:
            extra_angles = np.linspace(
                np.deg2rad(n_quads * deg_per_quad),
                np.deg2rad(n_quads * deg_per_quad + 360),
                len(unlisted) + 2
            )[1:-1]
            for var, ang in zip(unlisted, extra_angles):
                angle_map[var] = ang % (2 * np.pi)
                factors.append(var)
    else:
        factors   = list(bias_results.keys())
        angles_eq = np.linspace(0, 2 * np.pi, len(factors), endpoint=False)
        angle_map = {f: a for f, a in zip(factors, angles_eq)}

    n = len(factors)
    if n < 2:
        print("Warning: fewer than 2 factors – radar cannot be drawn")
        return None

    ymin, ymax, yticks, yticklabels = _radar_ylim_segmentation(bias_results=bias_results, ylim=ylim)

    angles     = [angle_map[f] for f in factors]
    best_vals  = [bias_results[f]['best_value']  for f in factors]
    worst_vals = [bias_results[f]['worst_value'] for f in factors]

    angles_plot = angles + [angles[0]]
    best_plot   = best_vals  + [best_vals[0]]
    worst_plot  = worst_vals + [worst_vals[0]]

    area_best  = _radar_polygon_area(best_plot,  angles_plot, ymin)
    area_worst = _radar_polygon_area(worst_plot, angles_plot, ymin)
    area_outer = max(area_best, area_worst)
    bias_index = min(area_best, area_worst) / area_outer if area_outer > 0 else np.nan
    bias_label = f"Bias index (inner/outer) = {bias_index:.3f}"

    mean_gap = compute_mean_abs_gap(bias_results)
    mean_rel_gap = compute_mean_rel_gap(bias_results)
    mean_gap_label = (f"Mean |worst - best| = {mean_gap:.3f}"
                      f"  ({mean_rel_gap:.1f}%)")

    print(f"  {bias_label}")
    print(f"  {mean_gap_label}")

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size-8)
    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    ax.plot(angles_plot, best_plot, color='blue', linewidth=2, label='Best Group', alpha=0.6)
    ax.plot(angles_plot, worst_plot, color='red', linewidth=2, label='Worst Group', alpha=0.6)
    ax.fill(angles_plot, best_plot, color='blue', alpha=0.1)
    ax.fill(angles_plot, worst_plot, color='red', alpha=0.1)

    ax.set_xticks([])

    for angle, factor in zip(angles, factors):
        res = bias_results[factor]
        display = get_display_name(factor, config)
        best_sg  = res['best_subgroup']
        worst_sg = res['worst_subgroup']

        a = res.get('raw_values', {}).get(best_sg,  np.array([]))
        b = res.get('raw_values', {}).get(worst_sg, np.array([]))
        _, significance = _significance_test_segmentation(a, b)  # direct Welch t-test, no bootstrap

        if show_metric_value:
            bv = res['best_value']
            wv = res['worst_value']
            sb = res.get('std_per_subgroup', {}).get(best_sg, np.nan)
            sw = res.get('std_per_subgroup', {}).get(worst_sg, np.nan)
            best_val_str  = f' {bv:.3f}±{sb:.3f}'
            worst_val_str = f' {wv:.3f}±{sw:.3f}'
        else:
            best_val_str = worst_val_str = ''

        label_best  = f'↑{best_sg}{significance}{best_val_str}'
        label_worst = f'↓{worst_sg}{worst_val_str}'

        children = []
        if show_factor_name:
            children.append(TextArea(display, textprops=dict(size=font_size + 3)))
        if show_subgroup_names:
            children.append(TextArea(label_best,  textprops=dict(size=font_size - 2, color='blue')))
            children.append(TextArea(label_worst, textprops=dict(size=font_size - 2, color='red')))

        vpack = VPacker(children=children, align="center", pad=0, sep=1)
        ab = AnnotationBbox(vpack, (angle, ymax),
                            frameon=False, box_alignment=(0.5, 0.5))
        ax.add_artist(ab)

    global_perf = config.get('global_metric')
    global_std  = config.get('global_metric_std')
    if global_perf is not None and not np.isnan(global_perf):
        if global_std is not None and not np.isnan(global_std):
            global_str = f"Global {metric_label}: {global_perf:.3f} ± {global_std:.3f}"
        else:
            global_str = f"Global {metric_label}: {global_perf:.3f}"
    else:
        global_str = ''

    if show_title:
        ax.set_title(
            f"{config['experiment_name']}\n{metric_label}"
            + (f"\n{global_str}" if global_str else '')
            + f"\n{bias_label}"
            + f"\n{mean_gap_label}\n",
            fontsize=font_size + 5, pad=30,
        )
        
    if config["show_legend"]:    
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.45), fontsize=font_size-8)
        
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / 'radar_main_segmentation.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Main segmentation radar saved: {save_path}")
    return str(save_path), bias_index, mean_gap, mean_rel_gap


def plot_radar_comparison_per_factor_segmentation(bias_results, factor, config, ylim=None,
                                                   font_size=30, metric_label='DSC'):
    """
    Radar with one axis per subgroup for a given factor (single model), for
    a segmentation score. Equivalent of plot_radar_comparison_per_factor.
    Each subgroup shows mean ± SD (no bootstrap CI). Significance stars vs.
    the best subgroup come from a direct Welch t-test on raw values.
    """
    if factor not in bias_results:
        return None

    res = bias_results[factor]
    subgroups = res['subgroups']
    metric = res['metric_per_subgroup']
    std = res.get('std_per_subgroup', {})
    counts = res['counts']
    n = len(subgroups)

    if n < 2:
        return None

    vals = [metric[sg] for sg in subgroups]
    ymin, ymax, yticks, yticklabels = _radar_ylim_segmentation(
        bias_results={factor: res}, ylim=ylim)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_plot = angles + [angles[0]]
    vals_plot = vals + [vals[0]]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size-8)
    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    ax.plot(angles_plot, vals_plot, color='teal', linewidth=2, alpha=0.6)
    ax.fill(angles_plot, vals_plot, color='teal', alpha=0.1)

    ax.set_xticks([])
    fs = font_size if factor not in ['hospital', 'Birth Place'] else font_size - 5

    best_sg = res['best_subgroup']

    for angle, sg in zip(angles, subgroups):
        val = metric[sg]
        sd = std.get(sg, np.nan)
        count = counts[sg]

        stars = ''
        if sg != best_sg:
            a = res.get('raw_values', {}).get(sg, np.array([]))
            b = res.get('raw_values', {}).get(best_sg, np.array([]))
            _, stars = _significance_test_segmentation(a, b)

        txt1 = TextArea(f'{sg}{stars}', textprops=dict(size=fs, weight='bold'))
        txt2 = TextArea(f'n={count}', textprops=dict(size=fs - 4, color='black'))
        txt3 = TextArea(f'{val:.2f} ± {sd:.2f}', textprops=dict(size=fs - 4, color='teal'))

        vpack = VPacker(children=[txt1, txt2, txt3], align="center", pad=0, sep=1)
        ab = AnnotationBbox(vpack, (angle, ymax),
                            frameon=False, box_alignment=(0.5, 0.5))
        ax.add_artist(ab)

    display = get_display_name(factor, config)
    ax.set_title(f"{display}\n{metric_label}", fontsize=30, pad=60)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    safe = factor.replace(' ', '_').replace('/', '_')
    save_path = out / f'radar_seg_{safe}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Segmentation radar {factor}: {save_path}")
    return str(save_path)


def plot_all_comparison_radars_segmentation(bias_results, config, ylim=None, font_size=30, metric_label='DSC'):
    paths = []
    for factor in bias_results:
        p = plot_radar_comparison_per_factor_segmentation(
            bias_results, factor, config, ylim=ylim, font_size=font_size, metric_label=metric_label)
        if p:
            paths.append(p)
    return paths


def plot_radar_two_models_per_factor_segmentation(
    bias_results_A, bias_results_B, factor, config,
    name_A='Model A', name_B='Model B', path_save=None,
    font_size=24, ylim=None, metric_label='DSC', show_title=True,
):
    """
    Radar with one axis per subgroup for a given factor, comparing two
    segmentation models on their mean ± SD score. Equivalent of
    plot_radar_two_models_per_factor(task='classification'). The
    significance stars come from a direct Welch t-test between model A's
    and model B's raw per-subject values for that subgroup — no bootstrap.
    """
    if factor not in bias_results_A or factor not in bias_results_B:
        return None

    res_A = bias_results_A[factor]
    res_B = bias_results_B[factor]

    subgroups = [sg for sg in res_A['subgroups'] if sg in res_B['metric_per_subgroup']]
    if len(subgroups) < 2:
        return None
    if len(subgroups) > 7:
        font_size = int(font_size * 0.8)

    metric_A = res_A['metric_per_subgroup']
    metric_B = res_B['metric_per_subgroup']
    std_A = res_A.get('std_per_subgroup', {})
    std_B = res_B.get('std_per_subgroup', {})
    counts_A = res_A['counts']
    counts_B = res_B['counts']

    vals_A = [metric_A[sg] for sg in subgroups]
    vals_B = [metric_B[sg] for sg in subgroups]

    ymin, ymax, yticks, yticklabels = _radar_ylim_segmentation(
        bias_results={factor: res_A}, ylim=ylim)

    angles = np.linspace(0, 2 * np.pi, len(subgroups), endpoint=False).tolist()
    angles_plot = angles + [angles[0]]
    vals_A_plot = vals_A + [vals_A[0]]
    vals_B_plot = vals_B + [vals_B[0]]

    _, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, color='gray', size=font_size//1.5)
    ax.vlines(angles_plot, ymin, ymax, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    ax.plot(angles_plot, vals_A_plot, color=COLOR_A, linewidth=2, label=name_A, alpha=0.6)
    ax.plot(angles_plot, vals_B_plot, color=COLOR_B, linewidth=2, label=name_B, alpha=0.6)
    ax.fill(angles_plot, vals_A_plot, color=COLOR_A, alpha=0.1)
    ax.fill(angles_plot, vals_B_plot, color=COLOR_B, alpha=0.1)

    ax.set_xticks([])
    fs = font_size if factor not in ['hospital', 'Birth Place'] else max(font_size - 5, 16)

    for angle, sg in zip(angles, subgroups):
        val_a = metric_A[sg]
        val_b = metric_B[sg]
        sd_a = std_A.get(sg, np.nan)
        sd_b = std_B.get(sg, np.nan)
        count_A = counts_A.get(sg, '')
        count_B = counts_B.get(sg, '')

        a = res_A.get('raw_values', {}).get(sg, np.array([]))
        b = res_B.get('raw_values', {}).get(sg, np.array([]))
        _, stars = _significance_test_segmentation(a, b)

        txt1 = TextArea(str(sg), textprops=dict(size=fs, weight='bold'))
        if count_A == count_B:
            txt2 = TextArea(f'n={count_A}', textprops=dict(size=fs - 4, color='black'))
            txt3 = TextArea(f'{val_a:.2f}±{sd_a:.2f}' + stars, textprops=dict(size=fs - 4, color=COLOR_A))
            txt4 = TextArea(f'{val_b:.2f}±{sd_b:.2f}', textprops=dict(size=fs - 4, color=COLOR_B))
            vpack = VPacker(children=[txt1, txt2, txt3, txt4], align="center", pad=0, sep=1)
            ab = AnnotationBbox(vpack, (angle, ymax), frameon=False, box_alignment=(0.5, 0.5))
            ax.add_artist(ab)
        else:
            txt3b = TextArea(f'n={count_A}' + stars, textprops=dict(size=fs - 8, color=COLOR_A))
            txt4b = TextArea(f'n={count_B}', textprops=dict(size=fs - 8, color=COLOR_B))
            vpack = VPacker(children=[txt1, txt3b, txt4b], align="center", pad=0, sep=1)
            ab = AnnotationBbox(vpack, (angle, 1.3 * ymax), frameon=False, box_alignment=(0.5, 0.5))
            ab.set_clip_on(False)
            ax.set_ylim(ymin, ymax * 1.3)
            ax.add_artist(ab)
            ax.spines['polar'].set_visible(False)

    if show_title :
        if config['show_metric']:
            ax.set_title(f"{get_display_name(factor, config)}\n{metric_label}\n", fontsize=font_size+5, pad=60)
        else:
            ax.set_title(f"{get_display_name(factor, config)}\n", fontsize=font_size+5, pad=60)

    if config["show_legend"]:
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5), fontsize=font_size-8)
        
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    if path_save:
        os.makedirs(path_save, exist_ok=True)
        safe = factor.replace(' ', '_').replace('/', '_')
        save_path = os.path.join(path_save, f'radar_two_models_seg_{safe}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Two-model segmentation radar {factor}: {save_path}")
        plt.close()
        return save_path

    plt.close()
    return None


def plot_all_two_models_radars_segmentation(
    bias_results_A, bias_results_B, config,
    name_A='Model A', name_B='Model B', path_save=None,
    font_size=24, ylim=None, metric_label='DSC', show_title=True
):
    """
    Segmentation equivalent of plot_all_two_models_radars: one radar per
    common factor + a summary of how many subgroups improved/worsened from
    A to B. Significance is a direct Welch t-test on raw values — no
    bootstrap.
    """
    if path_save is None:
        path_save = os.path.join(config.get('output_dir', '.'), 'two_models_segmentation')

    all_factors = [f for f in bias_results_A if f in bias_results_B]

    paths = []
    for factor in all_factors:
        p = plot_radar_two_models_per_factor_segmentation(
            bias_results_A, bias_results_B, factor, config,
            name_A=name_A, name_B=name_B, path_save=path_save,
            font_size=font_size, ylim=ylim, metric_label=metric_label, show_title=show_title)
        if p:
            paths.append(p)

    images = [Image.open(p) for p in paths]
    widths, heights = zip(*(im.size for im in images))
    max_width, max_height = max(widths), max(heights)
 
    n_cols = min(3, len(images))
    n_rows = (len(images) + n_cols - 1) // n_cols
 
    total_width = n_cols * max_width
    total_height = n_rows * max_height
    concatenated = Image.new('RGB', (total_width, total_height), "white")
    draw = ImageDraw.Draw(concatenated)
 
    for idx, im in enumerate(images):
        col = idx % n_cols
        row = idx // n_cols
        x_offset = col * max_width
        y_offset = row * max_height
        concatenated.paste(im, (x_offset, y_offset))
 
    # grid separator lines
    for col in range(1, n_cols):
        x = col * max_width
        draw.line([(x, 0), (x, total_height)], fill="black", width=3)
    for row in range(1, n_rows):
        y = row * max_height
        draw.line([(0, y), (total_width, y)], fill="black", width=3)
 
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    save_path = (out / 'radar_segmentation.png')
    concatenated.save(save_path)
 

    n_total = n_improved = n_sig_improved = n_worse = n_sig_worse = 0
    improvements, deteriorations = [], []

    for factor in all_factors:
        res_A = bias_results_A[factor]
        res_B = bias_results_B[factor]
        subgroups = [sg for sg in res_A['subgroups'] if sg in res_B['metric_per_subgroup']]
        for sg in subgroups:
            n_total += 1
            val_a = res_A['metric_per_subgroup'][sg]
            val_b = res_B['metric_per_subgroup'][sg]
            b_is_better = val_b > val_a  # higher DSC = better

            a = res_A.get('raw_values', {}).get(sg, np.array([]))
            b = res_B.get('raw_values', {}).get(sg, np.array([]))
            p_val, _ = _significance_test_segmentation_dep(a, b)
            is_sig = p_val < 0.05

            if b_is_better:
                n_improved += 1
                improvements.append(val_b - val_a)
                if is_sig:
                    n_sig_improved += 1
            else:
                n_worse += 1
                deteriorations.append(val_a - val_b)
                if is_sig:
                    n_sig_worse += 1

    summary = dict(n_total=n_total, n_improved=n_improved, n_sig_improved=n_sig_improved,
                   n_worse=n_worse, n_sig_worse=n_sig_worse, avg_better = round(np.array(improvements).mean(), 3),
                   avg_worse = round(np.array(deteriorations).mean(), 3))
    
    print(f"\n{'─'*55}")
    print(f"  Subgroup summary  {name_A} → {name_B}  (segmentation)")
    print(f"{'─'*55}")
    print(f"  Improved   : {n_improved:3d}/{n_total} avg: {summary['avg_better']} (significantly: {n_sig_improved}/{n_total})")
    print(f"  Worse      : {n_worse:3d}/{n_total} avg: {summary['avg_worse']} (significantly: {n_sig_worse}/{n_total})")
    print(f"{'─'*55}\n")

    return paths, summary


def compare_global_performances_segmentation(df_A, df_B, name_A='A', name_B='B',
                                              config_A=None, config_B=None):
    """
    Segmentation equivalent of compare_global_performances: a direct Welch
    t-test on the raw per-subject score arrays of two models/experiments.
    Dispersion is reported as mean ± SD, no bootstrap CI.
    """
    score_col_A = (config_A or {}).get('score_col', 'dsc')
    score_col_B = (config_B or {}).get('score_col', 'dsc')

    print(f"\n{'─'*55}")
    print(f"  Global performance comparison  {name_A} vs {name_B}  (segmentation)")
    print(f"{'─'*55}")

    vals_A = df_A[score_col_A].dropna().values
    vals_B = df_B[score_col_B].dropna().values
    mean_A, std_A = float(vals_A.mean()), float(vals_A.std(ddof=1))
    mean_B, std_B = float(vals_B.mean()), float(vals_B.std(ddof=1))
    p, stars = _significance_test_segmentation(vals_A, vals_B)
    print(f"  {name_A}: {mean_A:.3f} ± {std_A:.3f}  (n={len(vals_A)})")
    print(f"  {name_B}: {mean_B:.3f} ± {std_B:.3f}  (n={len(vals_B)})")
    print(f"  Welch t-test (direct, independent samples): p={p:.4f}  {stars if stars else 'n.s.'}")
    print(f"{'─'*55}\n")

    return dict(mean_A=mean_A, std_A=std_A, mean_B=mean_B, std_B=std_B, p=p, stars=stars)


# ==============================================================================
# EXPORT – SEGMENTATION
# ==============================================================================

def save_metrics_csv_segmentation(bias_results, config):
    """Segmentation equivalent of save_metrics_csv. Reports SD, not CI."""
    rows = []
    for factor, res in bias_results.items():
        best_sg = res['best_subgroup']
        std = res.get('std_per_subgroup', {})
        for sg in res['subgroups']:
            val = res['metric_per_subgroup'][sg]
            if sg == best_sg:
                p_value, significance = 1.0, ''
            else:
                a = res.get('raw_values', {}).get(sg, np.array([]))
                b = res.get('raw_values', {}).get(best_sg, np.array([]))
                p_value, significance = _significance_test_segmentation(a, b)

            rows.append({
                'experiment': config['experiment_name'],
                'task': 'segmentation',
                'factor': factor,
                'subgroup': sg,
                'metric_value': val,
                'std': std.get(sg, np.nan),
                'n_samples': res['counts'][sg],
                'p_value': p_value,
                'significance': significance,
                'is_best': sg == best_sg,
            })

    df_out = pd.DataFrame(rows)
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'metrics_segmentation.csv'
    df_out.to_csv(csv_path, index=False)
    print(f"  Segmentation metrics CSV saved: {csv_path}")
    return str(csv_path)


def save_experiment_results_segmentation(bias_results, config, ylim=None, font_size=None,
                                         metric_label='DSC', show_factor_name=True,
                                         show_metric_value=False, show_subgroup_names=True,
                                         show_title=True):
    """Segmentation equivalent of save_experiment_results."""
    paths = {}
    fs = font_size if font_size is not None else config.get('font_size', 30)
    paths['radar_main'], paths['bias_index'], paths['mean_abs_gap'], paths['mean_rel_gap'] = (
        plot_radar_main_segmentation(
            bias_results, config, ylim=config.get('y_lim', ylim), font_size=fs,
            show_factor_name=show_factor_name, show_metric_value=show_metric_value,
            show_subgroup_names=show_subgroup_names, show_title=show_title, 
            metric_label=metric_label,
        )
    )
    paths['radar_comparisons'] = plot_all_comparison_radars_segmentation(
        bias_results, config, ylim=ylim, font_size=fs, metric_label=metric_label)
    paths['metrics_csv'] = save_metrics_csv_segmentation(bias_results, config)

    n_files = len(paths['radar_comparisons']) + 2
    print(f"\n{'='*70}")
    print(f"ANALYSIS COMPLETE: {config['experiment_name']}  (segmentation)")
    print(f"Output directory : {config['output_dir']}")
    print(f"Files saved      : {n_files}")
    print(f"Mean |worst - best| (all factors) : {paths['mean_abs_gap']:.3f}  ({paths['mean_rel_gap']:.1f}%)")
    print(f"{'='*70}\n")
    return paths


# ==============================================================================
# MAIN PIPELINE – SEGMENTATION
# ==============================================================================

def run_segmentation_analysis(config):
    """
    Full bias analysis pipeline for a segmentation task (per-subject
    continuous score such as DSC or NSD). Equivalent of
    run_classification_analysis, adapted so that HIGHER = BETTER, and fully
    bootstrap-free: dispersion is reported as mean ± SD everywhere a
    classification figure would show a bootstrap CI, and significance
    between subgroups (or between two models) is always a direct Welch
    t-test on the raw per-subject values.

    Config keys
    -----------
    experiment_name  : str
    output_base_dir  : str
    df               : pd.DataFrame  REQUIRED. One row per subject, with:
                         - a score column (default 'dsc') with the per-subject
                           DSC (or other) segmentation score
                         - all selected_factors meta columns
    score_col        : str   column with the segmentation score (default 'dsc')
    metric_label     : str   display label for the score (default 'DSC')
    selected_factors : list  factors to analyse
    min_group_size   : int   minimum samples per subgroup (default 30)
    n_bins           : int   bins for continuous factors (default 5)
    font_size        : int   (default 30)
    y_lim            : (ymin, ymax) | None  override radar y-axis
                        (default: auto-zoomed to the data; pass (0, 1) for a
                        fixed DSC-style scale comparable across experiments)
    factor_display_names : dict (optional)
    quadrants        : list[dict] (optional, same format as plot_radar_main)
    isolate_fn       : callable(df) -> df  (optional, applied after binning)
    show_factor_name / show_metric_value / show_subgroup_names / show_title : bool

    Returns
    -------
    dict : {'bias_results', 'file_paths', 'df'}
    """
    config.setdefault('min_group_size', 30)
    config.setdefault('n_bins', 5)
    config.setdefault('score_col', 'dsc')
    config.setdefault('font_size', 30)
    config.setdefault('y_lim', None)
    metric_label = config.get('metric_label', 'DSC')
    config['output_dir'] = os.path.join(config['output_base_dir'], config['experiment_name'])

    print(f"\n{'='*70}")
    print(f"SEGMENTATION ANALYSIS: {config['experiment_name']}")
    print(f"{'='*70}\n")

    if 'df' not in config:
        raise ValueError(
            "run_segmentation_analysis requires config['df']: a DataFrame "
            "with one row per subject, a per-subject score column "
            "(config['score_col'], default 'dsc'), and the meta/factor columns."
        )
    df = config['df'].copy()
    print(f"  Dataframe provided: {len(df)} rows")

    score_col = config['score_col']
    if score_col not in df.columns:
        raise ValueError(f"score_col '{score_col}' not found in dataframe")

    print("\nSTEP 1: Preparing factors...")
    df = prepare_factors(df, config['selected_factors'], config['n_bins'])

    isolate_fn = config.get('isolate_fn', None)
    if isolate_fn is not None:
        df = isolate_fn(df)

    print(f"\nSTEP 2: Computing global {metric_label} (mean ± SD, no bootstrap)...")
    config['global_metric'], config['global_metric_std'] = compute_global_performance_segmentation(df, config)
    print(f"  Global {metric_label}: {config['global_metric']:.3f} ± {config['global_metric_std']:.3f}")

    print(f"\nSTEP 3: Computing bias metrics ({metric_label} per subgroup, direct t-tests)...")
    bias_results = compute_all_bias_metrics_segmentation(df, config)

    print("\nSTEP 4: Generating visualizations...")
    file_paths = save_experiment_results_segmentation(
        bias_results, config,
        font_size=config['font_size'], metric_label=metric_label,
        show_factor_name=config.get('show_factor_name', True),
        show_metric_value=config.get('show_metric_value', False),
        show_subgroup_names=config.get('show_subgroup_names', True),
        show_title=config.get('show_title', True),
    )

    return {'bias_results': bias_results, 'file_paths': file_paths, 'df': df}




# ==============================================================================
# VISUALIZATION – SEGMENTATION BOXPLOTS (plotly, same style as stratify_and_plot)
# ==============================================================================
# Complementary to the polar radars above: a plain boxplot of the raw
# per-subject score distribution across the subgroups of one factor, in the
# same visual language as the existing px.box figures (bold title + colored
# subtitle, no legend title, y-axis clipped near the data, one color per
# subgroup).
 
def plot_boxplot_per_factor_segmentation(df, factor, config, score_col=None,
                                         font_size=None, subtitle=None, save_path=None):
    """
    Plotly boxplot of the segmentation score (e.g. DSC) across the subgroups
    of `factor`. One box per subgroup, colored, ordered the same way as the
    radar plots (categorical order if available, else numeric-aware sort).
 
    Parameters
    ----------
    df        : DataFrame already passed through prepare_factors (i.e. the
                same df used / returned by run_segmentation_analysis).
    factor    : column name to stratify on.
    config    : same config dict as the rest of the segmentation pipeline
                (uses 'score_col', 'metric_label', 'output_dir',
                'factor_display_names', and 'font_size' if font_size=None,
                exactly like the radar functions).
    save_path : optional explicit path; default
                config['output_dir']/boxplot_seg_<factor>.png
    """
    import plotly.express as px
 
    font_size = font_size if font_size is not None else config.get('font_size', 30)
    score_col = score_col or config.get('score_col', 'dsc')
    metric_label = config.get('metric_label', 'DSC')
 
    df_f = df[df[factor].notna() & df[score_col].notna()].copy()
    group_counts = df_f[factor].value_counts()
    valid = group_counts[group_counts >= config['min_group_size']].index
    df_f = df_f[df_f[factor].isin(valid)]

    if df_f.empty:
        print(f"  [skip] {factor}: no data for boxplot")
        return None
 
    if pd.api.types.is_categorical_dtype(df_f[factor]):
        order = [g for g in df_f[factor].cat.categories if g in df_f[factor].unique()]
    else:
        order = sorted(df_f[factor].unique(), key=extract_numeric_start)
 
    display_name = factor #get_display_name(factor, config)
    ymin = max(0.0, np.floor(df_f[score_col].min() * 10) / 10 - 0.1)
 
    fig = px.box(
        df_f, x=factor, y=score_col, color=factor,
        category_orders={factor: order},
        range_y=[ymin, 1.0],
        points=False,
    )
 
    subtitle = None #subtitle if subtitle is not None else f'{metric_label} by subgroup'
    fig.update_layout(
        legend_title_text=None,
        font=dict(size=font_size//1.5),
        title={
            'text': f'<b>{display_name}</b>',
            'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top',
        },
        width=800, height=500,
        margin=dict(t=100, b=60),
    )
    fig.update_xaxes(title_text=display_name)
    fig.update_yaxes(title_text=metric_label)
    fig.update_layout(showlegend=False)
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    safe = factor.replace(' ', '_').replace('/', '_')
    save_path = save_path or (out / f'boxplot_seg_{safe}.png')
    fig.write_image(str(save_path), scale=5)
    print(f"  Segmentation boxplot {factor}: {save_path}")
    return str(save_path)
 
 
def plot_all_boxplots_segmentation(df, bias_results, config, font_size=None,
                                   n_cols=None, save_path=None):
    """
    Generate one boxplot per analysed factor (same set of factors as
    bias_results), then concatenate them into a SINGLE grid image — same
    approach as generate_concatenated_plots — and delete the individual
    per-factor PNGs, keeping only the concatenated figure on disk.
 
    font_size defaults to config['font_size'], exactly like the radar
    functions, so it's controlled the same way as the rest of the pipeline.
 
    Parameters
    ----------
    n_cols    : number of columns in the grid (default: min(3, n_factors)).
    save_path : optional explicit path for the concatenated image; default
                config['output_dir']/boxplots_segmentation.png
 
    Returns
    -------
    str | None : path to the single concatenated image, or None if no
                 boxplot could be generated.
    """
    from PIL import Image, ImageDraw
 
    font_size = font_size if font_size is not None else config.get('font_size', 30)
 
    image_paths = []
    for factor in bias_results:
        p = plot_boxplot_per_factor_segmentation(df, factor, config, font_size=font_size)
        if p:
            image_paths.append(p)
 
    if not image_paths:
        print("  [skip] no boxplots to concatenate")
        return None
 
    images = [Image.open(p) for p in image_paths]
    widths, heights = zip(*(im.size for im in images))
    max_width, max_height = max(widths), max(heights)
 
    n_cols = n_cols or min(3, len(images))
    n_rows = (len(images) + n_cols - 1) // n_cols
 
    total_width = n_cols * max_width
    total_height = n_rows * max_height
    concatenated = Image.new('RGB', (total_width, total_height), "white")
    draw = ImageDraw.Draw(concatenated)
 
    for idx, im in enumerate(images):
        col = idx % n_cols
        row = idx // n_cols
        x_offset = col * max_width
        y_offset = row * max_height
        concatenated.paste(im, (x_offset, y_offset))
 
    # grid separator lines
    for col in range(1, n_cols):
        x = col * max_width
        draw.line([(x, 0), (x, total_height)], fill="black", width=3)
    for row in range(1, n_rows):
        y = row * max_height
        draw.line([(0, y), (total_width, y)], fill="black", width=3)
 
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    save_path = save_path or (out / 'boxplots_segmentation.png')
    concatenated.save(save_path)
 
    for im, p in zip(images, image_paths):
        im.close()
        os.remove(p)
 
    print(f"  Concatenated segmentation boxplots ({len(image_paths)} factors): {save_path}")
    return str(save_path)
 
 
def plot_boxplot_two_models_per_factor_segmentation(
    df_A, df_B, factor, config, name_A='Model A', name_B='Model B',
    score_col=None, font_size=None, save_path=None,
):
    """
    Side-by-side boxplots (one subplot per model) of the score distribution
    across the subgroups of `factor` — plotly equivalent of the QC-vs-GT
    two-panel figure at the top of this module, but for model A vs model B.
    font_size defaults to config['font_size'], like the rest of the pipeline.
    """
    import plotly.express as px
    from plotly.subplots import make_subplots
 
    font_size = font_size if font_size is not None else config.get('font_size', 30)
    score_col = score_col or config.get('score_col', 'dsc')
    metric_label = config.get('metric_label', 'DSC')
    display_name = get_display_name(factor, config)
 
    dfs, orders = {}, {}
    for label, df_x in ((name_A, df_A), (name_B, df_B)):
        d = df_x[df_x[factor].notna() & df_x[score_col].notna()].copy()
        dfs[label] = d
        if pd.api.types.is_categorical_dtype(d[factor]):
            orders[label] = [g for g in d[factor].cat.categories if g in d[factor].unique()]
        else:
            orders[label] = sorted(d[factor].unique(), key=extract_numeric_start)
 
    order = orders[name_A] if len(orders[name_A]) >= len(orders[name_B]) else orders[name_B]
    ymin = max(0.0, np.floor(min(dfs[name_A][score_col].min(), dfs[name_B][score_col].min()) * 10) / 10 - 0.1)
 
    fig_a = px.box(dfs[name_A], x=factor, y=score_col, color=factor,
                   category_orders={factor: order}, range_y=[ymin, 1.0], points=False)
    fig_b = px.box(dfs[name_B], x=factor, y=score_col, color=factor,
                   category_orders={factor: order}, range_y=[ymin, 1.0], points=False)
 
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[f'<b>{name_A}</b>', f'<b>{name_B}</b>'],
        horizontal_spacing=0.15,
    )
    for trace in fig_a.data:
        trace.showlegend = True
        fig.add_trace(trace, row=1, col=1)
    for trace in fig_b.data:
        trace.showlegend = False
        fig.add_trace(trace, row=1, col=2)
 
    fig.update_layout(
        boxmode='group', height=450, width=900,
        legend_title_text=None, font=dict(size=font_size),
        margin=dict(t=80, b=60),
        title={'text': f'<b>{display_name}</b>', 'x': 0.5, 'xanchor': 'center'},
    )
    fig.update_yaxes(title_text=metric_label, range=[ymin, 1.0], row=1, col=1)
    fig.update_yaxes(title_text=metric_label, range=[ymin, 1.0], row=1, col=2)
    fig.update_annotations(font_size=font_size + 4)
 
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    safe = factor.replace(' ', '_').replace('/', '_')
    save_path = save_path or (out / f'boxplot_two_models_seg_{safe}.png')
    fig.write_image(str(save_path), scale=5)
    print(f"  Two-model segmentation boxplot {factor}: {save_path}")
    return str(save_path)
 


def plot_all_two_models_boxplots_segmentation(
    df_A, df_B, bias_results_A, bias_results_B, config,
    name_A='Model A', name_B='Model B', path_save=None,
    font_size=None, ylim=None, n_cols=None, save_path=None,
):
    """
    Segmentation boxplot equivalent of plot_all_two_models_radars_segmentation:
    iterates over every factor common to bias_results_A / bias_results_B,
    generates a two-model boxplot for each (plot_boxplot_two_models_per_factor_segmentation),
    then concatenates them all into a SINGLE image (same grid + cleanup
    approach as plot_all_boxplots_segmentation) and deletes the individual
    per-factor PNGs.

    Mirrors plot_all_two_models_radars_segmentation's call signature:

        plot_all_two_models_boxplots_segmentation(
            df_A       = df_comp,
            df_B       = df,
            bias_results_A = bias_comp,
            bias_results_B = bias,
            config     = config_comp,
            name_A     = config_comp['experiment_name'],
            name_B     = config['experiment_name'],
            path_save  = COMPARISON_DIR,
            ylim       = [0.3, 1],
            font_size  = 50,
        )

    Returns
    -------
    str | None : path to the single concatenated image, or None if no
                 common factor produced a boxplot.
    """
    from PIL import Image, ImageDraw

    font_size = font_size if font_size is not None else config.get('font_size', 30)
    if path_save is None:
        path_save = os.path.join(config.get('output_dir', '.'), 'two_models_segmentation')
    os.makedirs(path_save, exist_ok=True)

    all_factors = [f for f in bias_results_A if f in bias_results_B]

    image_paths = []
    for factor in all_factors:
        safe = factor.replace(' ', '_').replace('/', '_')
        indiv_path = os.path.join(path_save, f'boxplot_two_models_seg_{safe}.png')
        p = plot_boxplot_two_models_per_factor_segmentation(
            df_A, df_B, factor, config, name_A=name_A, name_B=name_B,
            font_size=font_size, save_path=indiv_path)
        if p:
            image_paths.append(p)

    if not image_paths:
        print("  [skip] no two-model boxplots to concatenate")
        return None

    images = [Image.open(p) for p in image_paths]
    widths, heights = zip(*(im.size for im in images))
    max_width, max_height = max(widths), max(heights)

    n_cols = n_cols or min(2, len(images))
    n_rows = (len(images) + n_cols - 1) // n_cols

    total_width = n_cols * max_width
    total_height = n_rows * max_height
    concatenated = Image.new('RGB', (total_width, total_height), "white")
    draw = ImageDraw.Draw(concatenated)

    for idx, im in enumerate(images):
        col = idx % n_cols
        row = idx // n_cols
        concatenated.paste(im, (col * max_width, row * max_height))

    for col in range(1, n_cols):
        x = col * max_width
        draw.line([(x, 0), (x, total_height)], fill="black", width=3)
    for row in range(1, n_rows):
        y = row * max_height
        draw.line([(0, y), (total_width, y)], fill="black", width=3)

    save_path = save_path or os.path.join(path_save, 'boxplots_two_models_segmentation.png')
    concatenated.save(save_path)

    for im, p in zip(images, image_paths):
        im.close()
        os.remove(p)

    print(f"  Concatenated two-model segmentation boxplots ({len(image_paths)} factors): {save_path}")
    return str(save_path)


# ==============================================================================
# MAIN PIPELINE – SEGMENTATION
# ==============================================================================
 
def run_segmentation_analysis(config):
    """
    Full bias analysis pipeline for a segmentation task (per-subject
    continuous score such as DSC or NSD). Equivalent of
    run_classification_analysis, adapted so that HIGHER = BETTER, and fully
    bootstrap-free: dispersion is reported as mean ± SD everywhere a
    classification figure would show a bootstrap CI, and significance
    between subgroups (or between two models) is always a direct Welch
    t-test on the raw per-subject values.
 
    Config keys
    -----------
    experiment_name  : str
    output_base_dir  : str
    df               : pd.DataFrame  REQUIRED. One row per subject, with:
                         - a score column (default 'dsc') with the per-subject
                           DSC (or other) segmentation score
                         - all selected_factors meta columns
    score_col        : str   column with the segmentation score (default 'dsc')
    metric_label     : str   display label for the score (default 'DSC')
    selected_factors : list  factors to analyse
    min_group_size   : int   minimum samples per subgroup (default 30)
    n_bins           : int   bins for continuous factors (default 5)
    font_size        : int   (default 30)
    y_lim            : (ymin, ymax) | None  override radar y-axis
                        (default: auto-zoomed to the data; pass (0, 1) for a
                        fixed DSC-style scale comparable across experiments)
    factor_display_names : dict (optional)
    quadrants        : list[dict] (optional, same format as plot_radar_main)
    isolate_fn       : callable(df) -> df  (optional, applied after binning)
    show_factor_name / show_metric_value / show_subgroup_names / show_title : bool
 
    Returns
    -------
    dict : {'bias_results', 'file_paths', 'df'}
    """
    config.setdefault('min_group_size', 30)
    config.setdefault('n_bins', 5)
    config.setdefault('score_col', 'dsc')
    config.setdefault('font_size', 30)
    config.setdefault('y_lim', None)
    metric_label = config.get('metric_label', 'DSC')
    config['output_dir'] = os.path.join(config['output_base_dir'], config['experiment_name'])
 
    print(f"\n{'='*70}")
    print(f"SEGMENTATION ANALYSIS: {config['experiment_name']}")
    print(f"{'='*70}\n")
 
    if 'df' not in config:
        raise ValueError(
            "run_segmentation_analysis requires config['df']: a DataFrame "
            "with one row per subject, a per-subject score column "
            "(config['score_col'], default 'dsc'), and the meta/factor columns."
        )
    df = config['df'].copy()
    print(f"  Dataframe provided: {len(df)} rows")
 
    score_col = config['score_col']
    if score_col not in df.columns:
        raise ValueError(f"score_col '{score_col}' not found in dataframe")
 
    print("\nSTEP 1: Preparing factors...")
    df = prepare_factors(df, config['selected_factors'], config['n_bins'])
 
    isolate_fn = config.get('isolate_fn', None)
    if isolate_fn is not None:
        df = isolate_fn(df)
 
    print(f"\nSTEP 2: Computing global {metric_label} (mean ± SD, no bootstrap)...")
    config['global_metric'], config['global_metric_std'] = compute_global_performance_segmentation(df, config)
    print(f"  Global {metric_label}: {config['global_metric']:.3f} ± {config['global_metric_std']:.3f}")
 
    print(f"\nSTEP 3: Computing bias metrics ({metric_label} per subgroup, direct t-tests)...")
    bias_results = compute_all_bias_metrics_segmentation(df, config)
 
    print("\nSTEP 4: Generating visualizations...")
    file_paths = save_experiment_results_segmentation(
        bias_results, config,
        font_size=config['font_size'], metric_label=metric_label,
        show_factor_name=config.get('show_factor_name', True),
        show_metric_value=config.get('show_metric_value', False),
        show_subgroup_names=config.get('show_subgroup_names', True),
        show_title=config.get('show_title', True),
    )
 
    if config.get('generate_boxplots', False):
        print("\nSTEP 5: Generating boxplots (plotly)...")
        file_paths['boxplots'] = plot_all_boxplots_segmentation(
            df, bias_results, config, font_size=config['font_size'])
 
    return {'bias_results': bias_results, 'file_paths': file_paths, 'df': df}
 