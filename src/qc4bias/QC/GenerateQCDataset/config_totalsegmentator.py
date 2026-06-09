"""
Configuration for QC dataset generation on TotalSegmentator MRI dataset.

Overrides the default cardiac-specific config with TotalSegmentator organs.
Usage: import this module as `cfg` instead of `config` in run_all.py.
"""

from config import *  # inherit all defaults

# -- Paths ------------------------------------------------------------------

# DATASET_ROOT must be the parent of the DS_Origin folder.
# build_file_list() builds paths as: {DATASET_ROOT}/{DS_Origin}/{Patient_Name}/
# For TotalSegmentator: Test_Dataset_Final / TotalSegmentator / s0001 / images_3ch/
DATASET_ROOT = os.path.join(ROOT_QC4BIAS, 'Test_Dataset_Final')

# Subject-level CSV (one row per patient, with Patient_Name + DS_Origin columns)
DF_DATASET_PATH = os.path.join(ROOT_QC4BIAS, 'Test_Dataset_Final', 'TotalSegmentator',
                                'df_subjects_totalsegmentator.csv')
OUTPUT_DIR = os.path.join(ROOT_QC4BIAS, 'output_totalsegmentator')

# -- Segmentation: TotalSegmentator organs ----------------------------------
# 10 organs + background = 11 classes
# Class 0 = background
# Class 1 = liver, 2 = kidney_left, ..., 10 = lung_right

ORGAN_LIST = [
    'liver',          # 1
    'kidney_left',    # 2
    'kidney_right',   # 3
    'spleen',         # 4
    'pancreas',       # 5
    'stomach',        # 6
    'aorta',          # 7
    'heart',          # 8
    'lung_left',      # 9
    'lung_right',     # 10
]

N_CLASSES = len(ORGAN_LIST) + 1  # 11 (incl. background)
CLASS_NAMES = ['BG'] + ORGAN_LIST

# Track all non-background classes
TRACKED_CLASSES = list(range(1, N_CLASSES))  # [1, 2, ..., 10]

# Primary class for per-image bin tracking (liver = largest organ)
PRIMARY_CLASS_FOR_BALANCE = 1

IMG_SIZE = 128

# -- Generation: adjusted for more classes ----------------------------------

# Reduce target per arch (more classes = harder to balance)
N_TARGET_MASKS_PER_ARCH = 50_000

# Histogram
N_BINS = 20
MIN_COUNT_PER_BIN = N_TARGET_MASKS_PER_ARCH / N_BINS
MIN_BIN_COVERAGE = 0.80  # less strict since some organs are rare

# -- Phase 1: no pathological split for TotalSegmentator -------------------
PHASE1_SPLIT_KEY = None
PHASE1A_TRAIN_VALUES = None

# -- Architectures: use fewer for initial testing --------------------------
ARCHITECTURES_TO_RUN = [
    ("unet",      "resnet34",        "imagenet"),
    ("unet",      "efficientnet-b4", "imagenet"),
    ("segformer", "mit_b2",          "imagenet"),
]
