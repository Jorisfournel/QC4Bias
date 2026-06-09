"""
Config de base partagée pour les 3 expériences de comparaison.
Ne pas importer directement — utilisé par compare_archs.py via copie.
"""
import os

GPU_ID = "0"

DF_SOURCES = [
    {
        'path':   os.path.join(os.path.dirname(__file__), '..', 'Dataframes',
                               'df_APHM_tdf.csv'),
        'format': 'new',
    },
]

OLD_IMG_ROOT  = ''
OLD_DATA_ROOT = ''

OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output_compare')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# Split identique pour toutes les expériences
TEST_PATIENT_FRACTION = 0.2
SPLIT_SEED            = 42

FILTER_DS_ORIGIN          = None
FILTER_PATHOLOGICAL_GROUP = None

N_CLASSES  = 5
K_FILTERS  = 45
IMG_SIZE   = 128

BATCH_SIZE      = 8
N_EPOCHS        = 10
STEPS_PER_EPOCH = 300

LEARNING_RATE = 1e-3
LR_DECAY      = 1e-5

P_ZERO_IMAGE     = 0.3
DSC_MIN_FOR_CROP = 0.7
