#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_env.sh — Installation de QC4Bias sur une nouvelle machine
#
# Usage :
#   bash setup_env.sh                  # installe tout (PyTorch + TF + SMP + ...)
#   bash setup_env.sh --pytorch-only   # PyTorch + SMP uniquement (sans TF)
#   bash setup_env.sh --tf-only        # TensorFlow uniquement (sans PyTorch)
#
# Pré-requis :
#   - Miniforge/Miniconda installé (https://github.com/conda-forge/miniforge)
#   - CUDA 11.8 disponible sur la machine pour PyTorch GPU
#   - Ce script doit être lancé depuis le dossier QC4Bias/ (ou adapté)
#
# Environnement créé : qc4bias (Python 3.10)
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

ENV_NAME="qc4bias"
PYTHON_VERSION="3.10"
CUDA_VERSION="11.8"   # correspondant à cu118

MODE="all"
for arg in "$@"; do
    case $arg in
        --pytorch-only) MODE="pytorch" ;;
        --tf-only)      MODE="tf"      ;;
        --all)          MODE="all"     ;;
    esac
done

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  Installation de l'environnement QC4Bias"
echo "  Mode : $MODE  |  Env : $ENV_NAME  |  Python $PYTHON_VERSION"
echo "══════════════════════════════════════════════════════════════"
echo ""

# ── 1. Créer l'environnement conda ────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "[1/5] L'environnement '$ENV_NAME' existe déjà — réutilisation."
else
    echo "[1/5] Création de l'environnement conda '$ENV_NAME' (Python $PYTHON_VERSION) ..."
    conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
fi

# Chemin vers le python de l'env (fonctionne avec conda et miniforge)
PYTHON="$(conda run -n $ENV_NAME which python)"
PIP="$(conda run -n $ENV_NAME which pip)"

echo "    Python : $PYTHON"
echo ""

# ── 2. PyTorch avec CUDA ──────────────────────────────────────────────────────
if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    echo "[2/5] Installation de PyTorch $CUDA_VERSION (cu118) ..."
    conda run -n "$ENV_NAME" pip install \
        torch torchvision torchaudio \
        --index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION//./}"
    echo "    PyTorch installé."
else
    echo "[2/5] PyTorch ignoré (mode=$MODE)."
fi
echo ""

# ── 3. TensorFlow GPU ─────────────────────────────────────────────────────────
if [[ "$MODE" == "all" || "$MODE" == "tf" ]]; then
    echo "[3/5] Installation de TensorFlow (GPU via nvidia wheels) ..."
    # tensorflow[and-cuda] installe automatiquement les nvidia-cuda-* wheels
    conda run -n "$ENV_NAME" pip install "tensorflow[and-cuda]>=2.12"
    echo "    TensorFlow installé."
else
    echo "[3/5] TensorFlow ignoré (mode=$MODE)."
fi
echo ""

# ── 4. Installation du package QC4Bias + ses dépendances ─────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[4/5] Installation de qc4bias depuis : $SCRIPT_DIR"

if [[ "$MODE" == "all" ]]; then
    # segmentation-models-pytorch, timm, segment-anything inclus
    conda run -n "$ENV_NAME" pip install -e "$SCRIPT_DIR[pytorch,medsam,dinov2]"
elif [[ "$MODE" == "pytorch" ]]; then
    conda run -n "$ENV_NAME" pip install -e "$SCRIPT_DIR[pytorch,tf]"
elif [[ "$MODE" == "tf" ]]; then
    conda run -n "$ENV_NAME" pip install -e "$SCRIPT_DIR[tf]"
fi
echo "    qc4bias installé en mode éditable."
echo ""

# ── 5. Vérification rapide ────────────────────────────────────────────────────
echo "[5/5] Vérification ..."
if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    conda run -n "$ENV_NAME" python -c "
import torch
print(f'  PyTorch  : {torch.__version__}')
print(f'  CUDA dispo : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU      : {torch.cuda.get_device_name(0)}')
import segmentation_models_pytorch as smp
print(f'  SMP      : {smp.__version__}')
"
fi

if [[ "$MODE" == "all" || "$MODE" == "tf" ]]; then
    conda run -n "$ENV_NAME" python -c "
import tensorflow as tf
print(f'  TensorFlow : {tf.__version__}')
gpus = tf.config.list_physical_devices(\"GPU\")
print(f'  GPU(s) TF  : {[g.name for g in gpus]}')
"
fi

conda run -n "$ENV_NAME" python -c "
import qc4bias
print(f'  qc4bias importé OK')
"

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  Environnement prêt."
echo ""
echo "  Pour activer :"
echo "    conda activate $ENV_NAME"
echo ""
if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    echo "  Pour générer les données QC (GenerateQCDataset) :"
    echo "    cd $(dirname "$SCRIPT_DIR")/GenerateQCDataset"
    echo "    python run_all.py --output_dir output/"
    echo ""
fi
if [[ "$MODE" == "all" || "$MODE" == "tf" ]]; then
    echo "  Pour entraîner le modèle QC (TrainQC) :"
    echo "    cd $(dirname "$SCRIPT_DIR")/TrainQC"
    echo "    python train_qc.py"
    echo ""
fi
echo "  Optionnel — poids MedSAM :"
echo "    mkdir -p $SCRIPT_DIR/Weights"
echo "    wget -O $SCRIPT_DIR/Weights/medsam_vit_b.pth \\"
echo "      https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
echo "══════════════════════════════════════════════════════════════"
echo ""
