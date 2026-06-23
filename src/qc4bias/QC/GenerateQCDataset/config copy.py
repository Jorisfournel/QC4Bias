"""
Central configuration for QC multi-architecture dataset generation.

Parameters can be modified before launching run_all.py.

All segmentation-related defaults (N_CLASSES, CLASS_NAMES, TRACKED_CLASSES,
PRIMARY_CLASS_FOR_BALANCE) are set for a cardiac segmentation task but can be
overridden by a TaskConfig or by modifying the values below before launching.
"""

import os

# -- Paths --------------------------------------------------------------------

# QC4Bias project root
ROOT_QC4BIAS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)

# Input dataset (folder containing sub-folders ACDC/, M&M/, etc.)
DATASET_ROOT = os.path.join(ROOT_QC4BIAS, 'Test_Dataset_Final')

# Dataset metadata file
DF_DATASET_PATH = os.path.join(DATASET_ROOT, 'df_dataset.csv')

# Output folder for predictions and dataframes
OUTPUT_DIR = os.path.abspath(
    os.path.join('/disk01/Joris/Training/QC_DS_Archs', 'output')
)

# Old QC dataset to optionally merge (set to None to ignore)
OLD_QC_DATASET_PATH = '/disk01/Joris/Training/UK_QC/df_2D_ultbal.csv'

# -- Dataset filters -----------------------------------------------------------

# Restrict to certain DS_Origin values (None = all)
# Examples: ['ACDC', 'M&M'] or ['APHM']
FILTER_DS_ORIGIN = None  # type: list[str] | None

# Restrict to certain pathological groups (None = all)
# Examples: ['Healthy', 'HCM']
FILTER_PATHOLOGICAL_GROUP = None  # type: list[str] | None

# -- Segmentation (task-specific defaults, overridable) ------------------------
#
# These defaults are configured for cardiac MRI segmentation:
#   0 = Background, 1 = LVM (Myocardium), 2 = LVC+ (Cavity)
# Override them for other segmentation tasks (e.g., brain, lung, etc.).

# Number of segmentation classes (including background).
# Default: 3 (cardiac: BG, LVM, LVC+). Override for other tasks.
N_CLASSES = 3

# Human-readable names for each class.
# Default: cardiac classes. Override for other tasks.
CLASS_NAMES = ['BG', 'LVM', 'LVC+']

# Non-background class indices to track in the DSC histogram (skip class 0).
# Default: [1, 2] (cardiac: LVM, LVC+). Override for other tasks.
TRACKED_CLASSES = [1, 2]

# Primary class index used for histogram balancing.
# Default: 1 (cardiac: LVM, most critical). Override for other tasks.
PRIMARY_CLASS_FOR_BALANCE = 1  # dc_class1

# Input image size (height and width in pixels).
IMG_SIZE = 128

BATCH_SIZE = 16

# -- Architectures to generate ------------------------------------------------
# Format: (arch, encoder_name, encoder_weights)
# DINOv2/MedSAM architectures are excluded (specific setup required).

ARCHITECTURES_TO_RUN = [
    # -- Segformer: transformer-based with various MiT encoders ----------------
    ("segformer",     "mit_b0",             "imagenet"),   # Very lightweight
    ("segformer",     "mit_b2",             "imagenet"),   # Balanced
    ("segformer",     "mit_b4",             "imagenet"),   # More powerful

    # -- U-Net: very different encoder families --------------------------------
    ("unet",          "resnet34",           "imagenet"),   # Classic ResNet
    ("unet",          "efficientnet-b4",    "imagenet"),   # EfficientNet (compound scaling)
    ("unet",          "mobilenet_v2",       "imagenet"),   # Mobile, very lightweight
    ("unet",          "densenet121",        "imagenet"),   # DenseNet (dense connections)
    ("unet",          "vgg16",              "imagenet"),   # VGG (simple convolutions)

    # -- U-Net++: different encoder from U-Net ---------------------------------
    ("unetplusplus",  "efficientnet-b2",    "imagenet"),

    # -- FPN: multi-scale architecture -----------------------------------------
    ("fpn",           "resnet50",           "imagenet"),   # Deeper ResNet
    ("fpn",           "resnext50_32x4d",    "imagenet"),   # ResNeXt (grouped conv)

    # -- DeepLabV3+: atrous convolutions ---------------------------------------
    ("deeplabv3plus", "xception65",         "imagenet"),   # Xception (depthwise separable)
    # ("deeplabv3plus", "efficientnet-b4",    "imagenet"),

    # # -- MAnet: multi-scale attention ----------------------------------------
    # ("manet",         "se_resnext50_32x4d", "imagenet"),   # Squeeze-Excitation ResNeXt

    # # -- PSPNet: pyramid pooling ---------------------------------------------
    # ("pspnet",        "resnet50",           "imagenet"),

    # # -- PAN + Linknet: lightweight/different encoders -----------------------
    # ("pan",           "efficientnet-b2",    "imagenet"),
    # ("linknet",       "resnext50_32x4d",    "imagenet"),


]

# -- Generation: hyperparameters ----------------------------------------------

# Target number of masks (rows in the dataframe) per architecture
N_TARGET_MASKS_PER_ARCH = 100_000

LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-5

# Phase 1: training with dice_loss_target (low/medium quality)
# Epochs where predictions are sampled at every epoch (maximum variance)
DENSE_SAMPLING_EPOCHS = 20  # dense sampling over the first N epochs

# DSC target sequence (Phase 3, brute-force iteration)
TARGET_DSC_SEQUENCE = [0.3, 0.5, 0.7, 0.8]

# Number of epochs per DSC target in the sequence (Phase 3)
EPOCHS_PER_TARGET = 30

# Enable brute-force iteration over TARGET_DSC_SEQUENCE (Phase 3)
# Disabled by default: Phase 1 (hq from init) + Phase 2 (adaptive) are usually sufficient
USE_TARGET_SEQUENCE = False

# Phase 1: train / inference split to simulate realistic errors
# ------------------------------------------------------------------------------
# Principle: the model is trained on a subset (group A) and performs inference
# on the other (group B, unseen). Errors are thus realistic because they occur
# on unknown data (different scanner / pathology).
# Then the roles are swapped (Phase 1B: train on B, inference on A).
# Phase 2 (fine-tuning by target) always uses the FULL dataset.
#
# Usage examples:
#   PHASE1_SPLIT_KEY      = 'Pathological_Group'
#   PHASE1A_TRAIN_VALUES  = ['Healthy']   # Phase 1A: train on healthy only
#   PHASE1_SPLIT_KEY      = 'DS_Origin'
#   PHASE1A_TRAIN_VALUES  = ['ACDC']      # Phase 1A: train on ACDC only

# Metadata key for the split (None = no split)
PHASE1_SPLIT_KEY      = 'Pathological_Group'   # 'Pathological_Group' | 'DS_Origin' | None

# Group A values (training Phase 1A). Everything else goes to group B.
PHASE1A_TRAIN_VALUES  = ['Healthy']   # e.g. ['Healthy'] | ['ACDC', 'M&M'] | None

# Number of training epochs for each sub-phase (1A and 1B).
# If None, uses N_EPOCHS_HIGH_QUALITY.
PHASE1_EPOCHS_PER_SUBPHASE = None  # e.g. 50

# Phase 2: training with weighted_bce_dice_loss (high quality)
N_EPOCHS_HIGH_QUALITY = 100
SAMPLING_INTERVAL_HIGH = 10  # save predictions every N epochs

# Number of additional "adaptive target" phases if histogram is incomplete
# (kept for reference, but the Phase 2 loop is now while not is_balanced())
MAX_ADAPTIVE_PHASES = 3
EPOCHS_PER_ADAPTIVE_PHASE = 40

# -- Blockage protection in Phase 2 -------------------------------------------
# If the same target_dsc repeats for more than N consecutive phases,
# the model weights are reinitialized and stochasticity is added.
# This prevents infinite loops on bins that are impossible to fill.
MAX_PHASES_SAME_TARGET = 5  # Number of identical phases before corrective action

# -- Minimal DF: per-image tracking --------------------------------------------

# If True: only save a mask (PNG + DF row) when its DSC bin is new for that
# image. Avoids accumulating (image, bin) duplicates and fills df_minimal
# more efficiently. Disabled by default for compatibility.
ONLY_NEW_BINS = True

# -- Histogram -----------------------------------------------------------------

N_BINS = 20                      # bins between [0, 1]
MIN_COUNT_PER_BIN = N_TARGET_MASKS_PER_ARCH / N_BINS   # fill threshold per bin
MIN_BIN_COVERAGE = 0.90          # minimum fraction of filled bins to stop

# -- Device --------------------------------------------------------------------

DEVICE = 'cuda'   # 'cuda' or 'cpu'
GPU_ID  = 0       # If multiple GPUs, which one to use
