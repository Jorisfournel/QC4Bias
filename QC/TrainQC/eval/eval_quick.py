"""
Quick evaluation on saved weights (debug evaluate_2d blockage).
"""
import os, sys

# Add parent (root) directory to path
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import tensorflow as tf
from QC.TrainQC.qc_generator_2D import _load_new, _build_target

# Load test set
_here = _root
split_test_path = os.path.join(_here, 'output_compare', 'split_test.csv')
df_full_path = os.path.join(_here, 'Dataframes', 'df_APHM_tdf.csv')

try:
    df_test = pd.read_csv(split_test_path)
except FileNotFoundError:
    # Fallback: load full df and take a subset
    df_full = pd.read_csv(df_full_path)
    df_test = df_full.sample(n=min(5000, len(df_full)//5), random_state=42)
print(f"Test set: {len(df_test):,} rows")

# Load model
model_path = os.path.join(_here, 'output_compare', 'weights', 'nnunet_gmm_best.keras')
model = tf.keras.models.load_model(model_path)
print(f"Model loaded: {model_path}")

# Evaluation
print("\nEvaluation (GPU) ...")
n_classes = 3
rows = []
for idx, (_, row) in enumerate(df_test.iterrows()):
    if idx % 5000 == 0:
        print(f"  {idx:,} / {len(df_test):,}")
    try:
        img, mask = _load_new(row)
    except Exception:
        continue

    mask = np.clip(mask, 0, n_classes - 1)
    mask_oh = np.eye(n_classes, dtype=np.float32)[mask]
    x = np.zeros((1, 128, 128, n_classes + 1), dtype=np.float32)
    x[0, :, :, 0]  = img
    x[0, :, :, 1:] = mask_oh

    pred = model.predict(x, verbose=0)[0].flatten()
    y_true = _build_target(row, n_classes, 'new')
    ae = np.abs(pred - y_true)

    rec = {'id': row.get('pred_path', row.get('suffix', ''))}
    for i in range(n_classes):
        rec[f'ae_dc{i}']   = ae[i]
        rec[f'ae_mvsf{i}'] = ae[n_classes + i]
    rows.append(rec)

df_ae = pd.DataFrame(rows)
print(f"\nResults: {len(df_ae):,} rows")
for i in range(1, n_classes):
    if f'ae_dc{i}' in df_ae.columns:
        print(f"  MAE DSC  class{i} : {df_ae[f'ae_dc{i}'].mean():.4f}")
        print(f"  MAE MVSF class{i} : {df_ae[f'ae_mvsf{i}'].mean():.4f}")

# Save
ae_path = 'output_compare/results/df_ae_2D_nnunet_gmm.csv'
os.makedirs('output_compare/results', exist_ok=True)
df_ae.to_csv(ae_path, index=False)
print(f"\nSaved: {ae_path}")
