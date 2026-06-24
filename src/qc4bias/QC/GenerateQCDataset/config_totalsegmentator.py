"""
Configuration for QC dataset generation on TotalSegmentator MRI dataset.

Overrides the default cardiac-specific config with TotalSegmentator organs.
Usage: import this module as `cfg` instead of `config` in run_all.py.
"""

from config import *  # inherit all defaults

# -- Paths ------------------------------------------------------------------

DATASET_ROOT = '/home/fournel/Documents/Codage/Jupyter_Clean/QC4Bias/QC4Bias_DTU/Hors_Package/2_TS_IRM/dataset/'
DATASET_ROOT = '/disk01/Joris/Data/QC4Bias/TS/dataset/'
# Subject-level CSV (one row per patient, with Patient_Name + DS_Origin columns)
DF_DATASET_PATH = os.path.join(DATASET_ROOT, 'df_totalsegmentator.csv')

OUTPUT_DIR = os.path.join(DATASET_ROOT, '../TS_QCDS')

# -- Segmentation: TotalSegmentator organs ----------------------------------
# 10 organs + background = 11 classes
# Class 0 = background
# Class 1 = liver, 2 = kidney_left, ..., 10 = lung_right
TS = True
ORGAN_LIST = [
    'all',     # 1
]


IN_CHANNELS = 3

N_CLASSES = len(ORGAN_LIST) + 1  # 2 (incl. background)
CLASS_NAMES = ['BG'] + ORGAN_LIST

# Track all non-background classes
TRACKED_CLASSES = list(range(1, N_CLASSES))  # [1, 2, ..., 10]

# Primary class for per-image bin tracking (liver = largest organ)
#liver_val = ORGAN_LIST.index('liver') + 1
PRIMARY_CLASS_FOR_BALANCE = 1

IMG_SIZE = 352

# -- Generation: adjusted for more classes ----------------------------------

# Reduce target per arch (more classes = harder to balance)
#N_TARGET_MASKS_PER_ARCH = 50_000

N_TARGET_MASKS_PER_ARCH = 200_000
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

BATCH_SIZE = 8

# If True: only save a mask (PNG + DF row) when its DSC bin is new for that
# image. Avoids accumulating (image, bin) duplicates and fills df_minimal
# more efficiently. Disabled by default for compatibility.
ONLY_NEW_BINS = False