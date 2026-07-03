from qc4bias.QC.TrainQC.config_train import *

GPU_ID = '0'

# ── Racine du projet sur le serveur ──────────────────────────────────────────
SERVER_ROOT = '/disk01/Joris/Training/qc4bias'

# ── Dataset ──────────────────────────────────────────────────────────────────
DF_SOURCES = [{
    'path':   '/disk01/Joris/Data/QC4Bias/TS/TS_QCDS/df_global_pos_corrected.csv',
    #'path':   '/TS_QCDS/df_global.csv',
    'format': 'new',
}]

# ── Sorties ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = '/disk01/Joris/Experiments/QC4Bias/TS/Liver_AllOrgans_2D_Corrected/'
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_PATIENT_FRACTION     = 0.1
SPLIT_SEED                = 42
FILTER_DS_ORIGIN          = None
FILTER_PATHOLOGICAL_GROUP = None

TEST_MAGNETIC_STRENGTH = [3.00]

# ── Modèle ────────────────────────────────────────────────────────────────────
N_CLASSES  = 2
PRIMARY_CLASS = 1
MODEL_ARCH = 'legacy'
K_FILTERS  = 45
IMG_SIZE  = 192 # 356 - > 192
DIMENSION = '2D'
POSITIONAL_ENCODING = True

# ── Entraînement ──────────────────────────────────────────────────────────────
BATCH_SIZE      = 12
N_EPOCHS        = 1#150
STEPS_PER_EPOCH = 3000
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
