"""Test evaluate_2d function with small dataset before running full experiments."""
import os, sys, pandas as pd, numpy as np
import tensorflow as tf

# Add parent (root) directory to path to import modules
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

from QC.TrainQC.qc_generator_2D import _load_new, _build_target
from train_qc import evaluate_2d

# Setup (relative to root TrainQC directory)
_here = _root
split_test_path = os.path.join(_here, 'output_compare', 'split_test.csv')
model_path = os.path.join(_here, 'output_compare', 'weights', 'nnunet_gmm_best.keras')

print("=" * 60)
print("Testing evaluate_2d function")
print("=" * 60)

# Check if model exists
if not os.path.exists(model_path):
    print(f"✗ Model not found: {model_path}")
    print("  Training must complete first")
    sys.exit(1)

# Load test data
df_test = pd.read_csv(split_test_path).head(200)
print(f"\n✓ Loaded {len(df_test)} test samples")

# Load model
model = tf.keras.models.load_model(model_path)
print(f"✓ Loaded model: {model_path}")

# Test evaluate_2d
print("\nTesting evaluate_2d with 200 samples...")
print("-" * 60)
try:
    df_ae = evaluate_2d(model, df_test, n_classes=3, batch_size=32)
    print("-" * 60)
    print(f"\n✓ evaluate_2d COMPLETED successfully!")
    print(f"  Processed: {len(df_ae)} rows")
    print(f"\nFirst 5 results:")
    print(df_ae.head())
    print(f"\nColumn names: {list(df_ae.columns)}")
except Exception as e:
    print(f"\n✗ FAILED: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ evaluate_2d function works correctly")
print("=" * 60)
