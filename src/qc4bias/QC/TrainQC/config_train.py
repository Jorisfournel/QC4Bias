"""
Configuration for QC model training.

Adapted from the original QC/Train_QC/QC_2D_UO_1Do_ultbal.py script for:
  - Configurable number of classes (default 3: BG, class1, class2)
  - New dataframe format (GenerateQCDataset)
  - Backward compatibility with legacy format (df_2D_ultbal.csv)
  - Multi-dataframe merge + patient-level stratified split
"""

import os

# -- GPU ---------------------------------------------------------------------
GPU_ID = "0"

# -- Paths -------------------------------------------------------------------

# List of dataframes to merge for building the training dataset.
# Each entry is a dict with:
#   'path'   : absolute or relative path to the CSV
#   'format' : 'new' (GenerateQCDataset) or 'legacy' (df_2D_ultbal)
#
# 'new' DFs must contain columns:
#   image_path, gt_path, pred_path, Patient_Name, DS_Origin, dc_class0..N, mean_dc
# 'legacy' DFs must contain:
#   model_folder, names, suffix, dc_class0..N (3 classes)
#
# Train/test split is done AFTER merge, by Patient_Name (no patient
# appears in both train and test).
DF_SOURCES = [
    {
        'path':   os.path.join(os.path.dirname(__file__), '..', 'Dataframes',
                               'df_segformer_mit_b2_minimal.csv'),
        'format': 'new',
    },
    {
        'path':   os.path.join(os.path.dirname(__file__), '..', 'Dataframes',
                               'df_APHM_minimal.csv'),
        'format': 'legacy',
    },
]

# Root directories for legacy format images
# (reconstructed as OLD_IMG_ROOT / names / suffix)
OLD_IMG_ROOT  = '/home/jorfo/Documents/Données/QC_Data_2024/datas/templates_adapthist/'
OLD_DATA_ROOT = '/home/jorfo/Documents/Données/QC_Data_2024/datas/'

# Output directories (weights + results)
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# -- Train/test split --------------------------------------------------------
#
# Fraction of patients reserved for testing (e.g. 0.2 = 20% patients -> test).
# Split is stratified: same DS_Origin distribution in train and test.
TEST_PATIENT_FRACTION = 0.1

# Seed for reproducibility of the split
SPLIT_SEED = 42

# -- Source filters (optional) -----------------------------------------------
#
# Restrict to certain DS_Origin values BEFORE merge + split.
# None = keep all patients.
# Examples:
#   FILTER_DS_ORIGIN = ['ACDC', 'M&M']   -> keep ACDC and M&M only
#   FILTER_DS_ORIGIN = ['APHM']           -> keep APHM only
FILTER_DS_ORIGIN = None

# Restrict to certain pathological groups (None = all)
FILTER_PATHOLOGICAL_GROUP = None

# -- Model -------------------------------------------------------------------

# Number of segmentation classes (must match the dataframe)
N_CLASSES = 3

# Architecture choice:
#   'legacy'  — Original TF U-Net (k=45 filters, PReLU, skip connections)
#   'nnunet'  — Architecture from nnU-Net v2 planning
#               (6 stages, features [32,64,128,256,512,512], LeakyReLU, BN)
MODEL_ARCH = 'legacy'

# Legacy model parameter only
K_FILTERS = 45

IMG_SIZE = 128

# Primary class index for DSC gating of geometric augmentation
PRIMARY_CLASS = 1

# Enable slice-level positional encoding (scalar input at bottleneck)
POSITIONAL_ENCODING = False

# -- Training ----------------------------------------------------------------

BATCH_SIZE      = 24
N_EPOCHS        = 160
STEPS_PER_EPOCH = 6000

LEARNING_RATE   = 1e-3
LR_DECAY        = 1e-5

# Saved model name (best val loss)
MODEL_NAME = 'model_qc_v2'

# -- Generator ---------------------------------------------------------------

# Probability of setting image to zero (force mask-only prediction)
P_ZERO_IMAGE = 0.3

# Geometric augmentation: only apply if DSC of primary class > threshold
DSC_MIN_FOR_CROP = 0.7

# -- SynthGMM augmentation ---------------------------------------------------
SYNTH_GMM = {
    "enabled":     False,
    "p":           0.9,
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}
