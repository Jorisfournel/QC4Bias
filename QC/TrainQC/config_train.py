"""
Configuration pour l'entraînement du modèle QC.

Adapté du script original QC/Train_QC/QC_2D_UO_1Do_ultbal.py pour :
  - 5 classes (BG, Myo, Tra, Cav, MP) au lieu de 3
  - Nouveau format de dataframe (GenerateQCDataset)
  - Compatibilité avec l'ancien format (df_2D_ultbal.csv)
"""

import os

# ── GPU ───────────────────────────────────────────────────────────────────────
GPU_ID = "0"

# ── Chemins ───────────────────────────────────────────────────────────────────

# Dossier contenant les dataframes QC générés par GenerateQCDataset
QC_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'GenerateQCDataset', 'output')
)

# Dataframe principal (nouveau format)
DF_TRAIN_PATH = os.path.join(QC_DATA_DIR, 'df_train_global.csv')
DF_TEST_PATH  = os.path.join(QC_DATA_DIR, 'df_test_global.csv')

# Ancien format (optionnel, pour la rétro-compatibilité)
# Mettre None pour ne pas l'utiliser.
OLD_DF_TRAIN_PATH = '/home/jorfo/Documents/Données/QC_Data_2024/datas/df_train_2DQC.csv'
OLD_DF_TEST_PATH  = '/home/jorfo/Documents/Données/QC_Data_2024/datas/df_test_2DQC.csv'
# Dossier racine relatif aux colonnes 'model_folder' + 'suffix' de l'ancien format
OLD_DATA_ROOT = '/home/jorfo/Documents/Données/QC_Data_2024/datas/'
OLD_IMG_ROOT  = '/home/jorfo/Documents/Données/QC_Data_2024/datas/templates_adapthist/'

# Dossier de sortie (poids + résultats)
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Modèle ────────────────────────────────────────────────────────────────────

# Nombre de classes de segmentation (doit correspondre au dataframe)
N_CLASSES = 5   # BG, Myo, Tra, Cav, MP

# Nombre de filtres de base du U-Net (k=45 dans l'original)
K_FILTERS = 45

IMG_SIZE = 128

# ── Entraînement ──────────────────────────────────────────────────────────────

BATCH_SIZE     = 24
N_EPOCHS       = 160
STEPS_PER_EPOCH = 6000     # identique à l'original

LEARNING_RATE  = 1e-3
LR_DECAY       = 1e-5

# Nom du modèle sauvegardé (best val loss)
MODEL_NAME = 'model_qc_v2'

# ── Générateur ────────────────────────────────────────────────────────────────

# Probabilité que l'image soit mise à zéro (pour forcer la prédiction masque-only)
P_ZERO_IMAGE = 0.3

# Augmentation géométrique : n'appliquer le crop que si DSC_Myo > seuil
# (le crop peut rendre le label incohérent pour de très mauvaises prédictions)
DSC_MIN_FOR_CROP = 0.3

# ── Filtres dataset (optionnel) ────────────────────────────────────────────────

# Restreindre à certains DS_Origin pour l'entraînement (None = tous)
# Exemples : ['ACDC', 'M&M']
FILTER_TRAIN_DS_ORIGIN = None

# Restreindre à certains groupes pathologiques (None = tous)
FILTER_TRAIN_GROUPS = None

# ── Augmentation SynthGMM ──────────────────────────────────────────────────────
#
# Remplace l'IRM en entrée par une image synthétique SynthSeg-style générée
# depuis le masque de segmentation disponible (prédit pour le QC, GT pour la seg).
# Permet d'entraîner un modèle robuste aux changements de contraste inter-domaines.
#
# Paramètres :
#   enabled   — activer/désactiver l'augmentation
#   p         — probabilité d'appliquer SynthGMM à chaque sample (0=jamais, 1=toujours)
#   mu_range  — plage d'échantillonnage de μ par région (normalisé [0,1])
#   sigma_range — plage de σ (normalisé ; 35/255 ≈ 0.137 selon SynthSeg)
#   apply_bias — multiplier par un champ de biais lisse après GMM
SYNTH_GMM = {
    "enabled":     False,
    "p":           0.5,
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}
