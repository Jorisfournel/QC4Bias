"""
Config expérience : legacy + image adapt hist 16-bit (images_ada, sans GMM)
Dataset : df_merged_aphm_ada.csv (mêmes paires que df_merged_aphm.csv,
          mais image_path → images_ada/ au lieu de images_3ch/)

Lancer d'abord : python prepare_merged_df_ada.py (sur le serveur)
"""
import os

GPU_ID = '0'

# ── Racine du projet sur le serveur ──────────────────────────────────────────
_SERVER_ROOT = '/disk01/Joris/Training/qc4bias'

# ── Dataset ──────────────────────────────────────────────────────────────────
DF_SOURCES = [{
    'path':   '/disk01/Joris/Data/QC4Bias/TS/TS_QCDS/df_global.csv',
    'format': 'new',
}]

# ── Sorties ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = '/disk01/Joris/Experiments/QC4Bias/TS/Liver_AllOrgans_2D/'
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_PATIENT_FRACTION     = 0.1
SPLIT_SEED                = 42
FILTER_DS_ORIGIN          = None
FILTER_PATHOLOGICAL_GROUP = None

# ── Modèle ────────────────────────────────────────────────────────────────────
N_CLASSES  = 2
MODEL_ARCH = 'legacy'
K_FILTERS  = 45
IMG_SIZE   = 352
DIMENSION = '2D'

# ── Entraînement ──────────────────────────────────────────────────────────────
BATCH_SIZE      = 12
N_EPOCHS        = 160
STEPS_PER_EPOCH = 6000
LEARNING_RATE   = 1e-3
LR_DECAY        = 1e-5
MODEL_NAME      = 'QCUNet_2D_TS'

# ── Générateur ────────────────────────────────────────────────────────────────
P_ZERO_IMAGE     = 0.5
DSC_MIN_FOR_CROP = 0.7

# ── SynthGMM désactivé ────────────────────────────────────────────────────────
SYNTH_GMM = {
    'enabled':     False,
    'p':           1.0,
    'mu_range':    (0.0, 1.0),
    'sigma_range': (0.0, 35.0 / 255.0),
    'apply_bias':  True,
}
