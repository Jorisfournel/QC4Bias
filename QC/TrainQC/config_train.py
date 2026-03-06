"""
Configuration pour l'entraînement du modèle QC.

Adapté du script original QC/Train_QC/QC_2D_UO_1Do_ultbal.py pour :
  - 5 classes (BG, Myo, Tra, Cav, MP) au lieu de 3
  - Nouveau format de dataframe (GenerateQCDataset)
  - Compatibilité avec l'ancien format (df_2D_ultbal.csv)
  - Fusion de plusieurs dataframes + split stratifié par Patient_Name
"""

import os

# ── GPU ───────────────────────────────────────────────────────────────────────
GPU_ID = "0"

# ── Chemins ───────────────────────────────────────────────────────────────────

# Liste des dataframes à fusionner pour construire le dataset d'entraînement.
# Chaque entrée est un dict avec :
#   'path'   : chemin absolu ou relatif vers le CSV
#   'format' : 'new' (GenerateQCDataset) ou 'legacy' (df_2D_ultbal)
#
# Les DFs 'new' doivent contenir les colonnes :
#   image_path, gt_path, pred_path, Patient_Name, DS_Origin, dc_class0..N, mean_dc
# Les DFs 'legacy' doivent contenir :
#   model_folder, names, suffix, dc_class0..N (3 classes)
#
# Le split train/test est fait APRÈS fusion, par Patient_Name (aucun patient
# ne se retrouve à la fois dans train et test).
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

# Dossier racine pour les images de l'ancien format
# (reconstruit comme OLD_IMG_ROOT / names / suffix)
OLD_IMG_ROOT  = '/home/jorfo/Documents/Données/QC_Data_2024/datas/templates_adapthist/'
OLD_DATA_ROOT = '/home/jorfo/Documents/Données/QC_Data_2024/datas/'

# Dossier de sortie (poids + résultats)
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output')
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, 'weights')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Split train/test ───────────────────────────────────────────────────────────
#
# Fraction des patients réservée au test (ex: 0.2 = 20% des patients → test).
# Le split est stratifié : même distribution de DS_Origin dans train et test
# (si possible).
TEST_PATIENT_FRACTION = 0.2

# Graine pour la reproductibilité du split
SPLIT_SEED = 42

# ── Filtres sur les sources (optionnel) ───────────────────────────────────────
#
# Restreindre à certaines valeurs de DS_Origin AVANT fusion + split.
# None = garder tous les patients.
# Exemples :
#   FILTER_DS_ORIGIN = ['ACDC', 'M&M']   → garder ACDC et M&M uniquement
#   FILTER_DS_ORIGIN = ['APHM']           → garder APHM uniquement
FILTER_DS_ORIGIN = None

# Restreindre à certains groupes pathologiques (None = tous)
FILTER_PATHOLOGICAL_GROUP = None

# ── Modèle ────────────────────────────────────────────────────────────────────

# Nombre de classes de segmentation (doit correspondre au dataframe)
N_CLASSES = 5   # BG, Myo, Tra, Cav, MP

# Choix de l'architecture :
#   'legacy'  — U-Net TF original (k=45 filtres, PReLU, connexions latérales)
#   'nnunet'  — Architecture issue de la planification nnU-Net v2
#               (6 stages, features [32,64,128,256,512,512], LeakyReLU, BN)
MODEL_ARCH = 'nnunet'

# Paramètres du modèle legacy uniquement
K_FILTERS = 45

IMG_SIZE = 128

# ── Entraînement ──────────────────────────────────────────────────────────────

BATCH_SIZE      = 24
N_EPOCHS        = 160
STEPS_PER_EPOCH = 6000     # identique à l'original

LEARNING_RATE   = 1e-3
LR_DECAY        = 1e-5

# Nom du modèle sauvegardé (best val loss)
MODEL_NAME = 'model_qc_v2'

# ── Générateur ────────────────────────────────────────────────────────────────

# Probabilité que l'image soit mise à zéro (pour forcer la prédiction masque-only)
P_ZERO_IMAGE = 0.3

# Augmentation géométrique : n'appliquer le crop que si DSC_Myo > seuil
DSC_MIN_FOR_CROP = 0.7

# ── Augmentation SynthGMM ──────────────────────────────────────────────────────
SYNTH_GMM = {
    "enabled":     False,
    "p":           0.5,
    "mu_range":    (0.0, 1.0),
    "sigma_range": (0.0, 35.0 / 255.0),
    "apply_bias":  True,
}
