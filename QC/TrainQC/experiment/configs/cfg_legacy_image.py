"""
Config expérience : legacy + image 3ch réelle (sans GMM)
Dataset : df_merged_aphm.csv (new minimal DFs APHM + df_2D_ultbal_APHM convertis)

Lancer d'abord : python scripts/prepare_merged_df.py (sur le serveur)
"""
import os

GPU_ID = '0'

# ── Racine du projet sur le serveur ──────────────────────────────────────────
_SERVER_ROOT = '/disk01/Joris/Training/qc4bias'

# ── Dataset ──────────────────────────────────────────────────────────────────
DF_SOURCES = [{
    'path':   os.path.join(_SERVER_ROOT, 'QC', 'Dataframes', 'df_merged_aphm.csv'),
    'format': 'new',
}]
OLD_IMG_ROOT  = ''
OLD_DATA_ROOT = ''

# ── Sorties ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = os.path.join(_SERVER_ROOT, 'QC', 'TrainQC', 'experiment')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_PATIENT_FRACTION     = 0.1
SPLIT_SEED                = 42
FILTER_DS_ORIGIN          = None
FILTER_PATHOLOGICAL_GROUP = None

# ── Modèle ────────────────────────────────────────────────────────────────────
N_CLASSES  = 3
MODEL_ARCH = 'legacy'
K_FILTERS  = 45
IMG_SIZE   = 128

# ── Entraînement ──────────────────────────────────────────────────────────────
BATCH_SIZE      = 24
N_EPOCHS        = 160
STEPS_PER_EPOCH = 6000
LEARNING_RATE   = 1e-3
LR_DECAY        = 1e-5
MODEL_NAME      = 'legacy_image_merged'

# ── Générateur ────────────────────────────────────────────────────────────────
# P_ZERO_IMAGE = 0.0 : l'image 3ch réelle est TOUJOURS fournie au modèle.
P_ZERO_IMAGE     = 0.0
DSC_MIN_FOR_CROP = 0.7

# ── SynthGMM désactivé ────────────────────────────────────────────────────────
SYNTH_GMM = {
    'enabled':     False,
    'p':           1.0,
    'mu_range':    (0.0, 1.0),
    'sigma_range': (0.0, 35.0 / 255.0),
    'apply_bias':  True,
}
