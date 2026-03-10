"""
Configuration centrale pour la génération de la base de données QC multi-architectures.

Paramètres modifiables avant de lancer run_all.py.
"""

import os

# ── Chemins ──────────────────────────────────────────────────────────────────

# Racine du projet QC4Bias
ROOT_QC4BIAS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)

# Dataset d'entrée (dossier contenant les sous-dossiers ACDC/, M&M/, etc.)
DATASET_ROOT = os.path.join(ROOT_QC4BIAS, 'Test_Dataset_Final')

# Fichier de métadonnées du dataset
DF_DATASET_PATH = os.path.join(DATASET_ROOT, 'df_dataset.csv')

# Dossier de sortie pour les prédictions et dataframes
OUTPUT_DIR = os.path.abspath(
    os.path.join('/disk01/Joris/Training/QC_DS_Archs', 'output')
)

# Ancien dataset QC à fusionner en option (laisser None pour ignorer)
OLD_QC_DATASET_PATH = '/disk01/Joris/Training/UK_QC/df_2D_ultbal.csv'

# ── Filtres dataset ───────────────────────────────────────────────────────────

# Restreindre à certains DS_Origin (None = tous)
# Exemples : ['ACDC', 'M&M'] ou ['APHM']
FILTER_DS_ORIGIN = None  # type: list[str] | None

# Restreindre à certains groupes pathologiques (None = tous)
# Exemples : ['Healthy', 'HCM']
FILTER_PATHOLOGICAL_GROUP = None  # type: list[str] | None

# ── Segmentation ──────────────────────────────────────────────────────────────

# Classes uniformes (3 pour tous les datasets) :
# 0=BG, 1=LVM (Myocardium), 2=LVC+ (Cavity, assemblé depuis labels 2/3/4 en APHM)
N_CLASSES = 3
CLASS_NAMES = ['BG', 'LVM', 'LVC+']

# Classes non-BG à tracker pour l'histogramme DSC (skip class 0)
TRACKED_CLASSES = [1, 2]

# Classe principale pour l'équilibrage de l'histogramme (LVM = la plus critique)
PRIMARY_CLASS_FOR_BALANCE = 1  # dc_class1

IMG_SIZE = 128
BATCH_SIZE = 16

# ── Architectures à générer ───────────────────────────────────────────────────
# Format : (arch, encoder_name, encoder_weights)
# Les architectures DINOv2/MedSAM sont exclues (setup spécifique requis).

ARCHITECTURES_TO_RUN = [
        # ── Segformer : transformeurs avec encodeurs MiT variés ──────────────────
    ("segformer",     "mit_b0",             "imagenet"),   # Très léger
    ("segformer",     "mit_b2",             "imagenet"),   # Équilibré
    ("segformer",     "mit_b4",             "imagenet"),   # Plus puissant

    # ── U-Net : familles d'encodeurs très différentes ────────────────────────
    ("unet",          "resnet34",           "imagenet"),   # ResNet classique
    ("unet",          "efficientnet-b4",    "imagenet"),   # EfficientNet (compound scaling)
    ("unet",          "mobilenet_v2",       "imagenet"),   # Mobile, très léger
    ("unet",          "densenet121",        "imagenet"),   # DenseNet (connexions denses)
    ("unet",          "vgg16",              "imagenet"),   # VGG (convolutions simples)

    # ── U-Net++ : encodeur différent de U-Net ────────────────────────────────
    ("unetplusplus",  "efficientnet-b2",    "imagenet"),

    # ── FPN : architecture multi-échelle ─────────────────────────────────────
    ("fpn",           "resnet50",           "imagenet"),   # ResNet plus profond
    ("fpn",           "resnext50_32x4d",    "imagenet"),   # ResNeXt (grouped conv)

    # ── DeepLabV3+ : atrous convolutions ─────────────────────────────────────
    ("deeplabv3plus", "xception65",         "imagenet"),   # Xception (depthwise separable)
    # ("deeplabv3plus", "efficientnet-b4",    "imagenet"),

    # # ── MAnet : attention multi-échelle ──────────────────────────────────────
    # ("manet",         "se_resnext50_32x4d", "imagenet"),   # Squeeze-Excitation ResNeXt

    # # ── PSPNet : pooling pyramidal ────────────────────────────────────────────
    # ("pspnet",        "resnet50",           "imagenet"),

    # # ── PAN + Linknet : encodeurs légers/différents ───────────────────────────
    # ("pan",           "efficientnet-b2",    "imagenet"),
    # ("linknet",       "resnext50_32x4d",    "imagenet"),


]

# ── Génération : hyperparamètres ──────────────────────────────────────────────

# Nombre cible de masques (lignes dans le dataframe) par architecture
N_TARGET_MASKS_PER_ARCH = 100_000

LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-5

# Phase 1 : entraînement avec dice_loss_target (basse/moyenne qualité)
# Epochs où l'on sample les prédictions à chaque époque (variance maximale)
DENSE_SAMPLING_EPOCHS = 20  # échantillonnage dense sur les N premières époques

# Séquence de targets DSC (Phase 3, itération brute)
TARGET_DSC_SEQUENCE = [0.3, 0.5, 0.7, 0.8]

# Nombre d'époques par target DSC dans la séquence (Phase 3)
EPOCHS_PER_TARGET = 30

# Activer l'itération brute sur TARGET_DSC_SEQUENCE (Phase 3)
# Désactivé par défaut : Phase 1 (hq depuis init) + Phase 2 (adaptatif) suffisent généralement
USE_TARGET_SEQUENCE = False

# Phase 1 : division train / inférence pour simuler des erreurs réalistes
# ──────────────────────────────────────────────────────────────────────────────
# Principe : le modèle est entraîné sur un sous-ensemble (groupe A) et effectue
# l'inférence sur l'autre (groupe B, non vu). Les erreurs sont ainsi réalistes
# car elles surviennent sur des données inconnues (scanner / pathologie différents).
# Puis les rôles s'inversent (Phase 1B : entraînement sur B, inférence sur A).
# Phase 2 (affinage par target) utilise toujours TOUT le dataset.
#
# Exemples d'utilisation :
#   PHASE1_SPLIT_KEY      = 'Pathological_Group'
#   PHASE1A_TRAIN_VALUES  = ['Healthy']   # Phase 1A : entraîner sur les sains seulement
#   PHASE1_SPLIT_KEY      = 'DS_Origin'
#   PHASE1A_TRAIN_VALUES  = ['ACDC']      # Phase 1A : entraîner sur ACDC seulement

# Clé de métadonnées sur laquelle effectuer le split (None = pas de split)
PHASE1_SPLIT_KEY      = 'Pathological_Group'   # 'Pathological_Group' | 'DS_Origin' | None

# Valeurs du groupe A (entraînement Phase 1A). Tout le reste va en groupe B.
PHASE1A_TRAIN_VALUES  = ['Healthy']   # ex. ['Healthy'] | ['ACDC', 'M&M'] | None

# Nombre d'epochs d'entraînement pour chaque sous-phase (1A et 1B).
# Si None, utilise N_EPOCHS_HIGH_QUALITY.
PHASE1_EPOCHS_PER_SUBPHASE = None  # ex. 50

# Phase 2 : entraînement avec weighted_bce_dice_loss (haute qualité)
N_EPOCHS_HIGH_QUALITY = 100
SAMPLING_INTERVAL_HIGH = 10  # sauvegarder prédictions tous les N epochs

# Nombre de phases "cibles adaptatives" supplémentaires si histogramme incomplet
# (conservé pour référence, mais la boucle Phase 2 est désormais while not is_balanced())
MAX_ADAPTIVE_PHASES = 3
EPOCHS_PER_ADAPTIVE_PHASE = 40

# ── Protection contre les blocages en Phase 2 ──────────────────────────────────
# Si le même target_dsc se répète pendant plus de N phases consécutives,
# on réinitialise les poids du modèle et on ajoute de la stochasticité.
# Cela évite les boucles infinies sur des bins impossibles à remplir.
MAX_PHASES_SAME_TARGET = 5  # Nombre de phases identiques avant action corrective

# ── DF minimal : suivi par image ───────────────────────────────────────────────

# Si True : ne sauvegarde un masque (PNG + ligne DF) que si sa bin DSC est nouvelle
# pour cette image. Évite d'accumuler des doublons (image, bin) et remplit df_minimal
# plus efficacement. Désactivé par défaut pour compatibilité.
ONLY_NEW_BINS = True

# ── Histogramme ───────────────────────────────────────────────────────────────

N_BINS = 20                      # bins entre [0, 1]
MIN_COUNT_PER_BIN = N_TARGET_MASKS_PER_ARCH / N_BINS   # seuil de remplissage par bin
MIN_BIN_COVERAGE = 0.90          # fraction minimale de bins remplis pour stopper

# ── Device ────────────────────────────────────────────────────────────────────

DEVICE = 'cuda'   # 'cuda' ou 'cpu'
GPU_ID  = 0       # Si plusieurs GPU, lequel utiliser
