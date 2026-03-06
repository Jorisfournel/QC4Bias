"""
Config entraînement court — APHM TDF uniquement, GMM, nnunet.
"""

import os

# ── GPU ───────────────────────────────────────────────────────────────────────
GPU_ID = "0"

# ── Sources ───────────────────────────────────────────────────────────────────
DF_SOURCES = [
    {
        'path':   os.path.join(os.path.dirname(__file__), '..', 'Dataframes',
                               'df_APHM_tdf.csv'),
        'format': 'new',
    },
]

OLD_IMG_ROOT  = ''
OLD_DATA_ROOT = ''

# ── Sorties ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output_aphm_test')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_PATIENT_FRACTION = 0.2
SPLIT_SEED            = 42

# ── Filtres ───────────────────────────────────────────────────────────────────
FILTER_DS_ORIGIN          = None
FILTER_PATHOLOGICAL_GROUP = None

# ── Modèle ────────────────────────────────────────────────────────────────────
N_CLASSES  = 5
MODEL_ARCH = 'nnunet'
K_FILTERS  = 45
IMG_SIZE   = 128

# ── Entraînement court ────────────────────────────────────────────────────────
BATCH_SIZE      = 2
N_EPOCHS        = 5
STEPS_PER_EPOCH = 150

LEARNING_RATE = 1e-3
LR_DECAY      = 1e-5
MODEL_NAME    = 'model_qc_aphm_test'

# ── Générateur ────────────────────────────────────────────────────────────────
P_ZERO_IMAGE     = 0.3    # 30 % mask-only
DSC_MIN_FOR_CROP = 0.7

# ── SynthGMM actif — remplace l'IRM par image synthétique ────────────────────
SYNTH_GMM = {
    "enabled":     True,
    "p":           1.0,          # toujours GMM quand pas mask-only
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}
