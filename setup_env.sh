#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_env.sh — Installation de QC4Bias sur une nouvelle machine
#
# Usage (SANS sudo, en tant qu'utilisateur normal) :
#   bash setup_env.sh                  # installe tout (PyTorch + TF + SMP + ...)
#   bash setup_env.sh --pytorch-only   # PyTorch + SMP uniquement (sans TF)
#   bash setup_env.sh --tf-only        # TensorFlow uniquement (sans PyTorch)
#
# Si conda donne une erreur de permission sur son cache :
#   sudo chown -R "$USER":"$USER" ~/anaconda3/pkgs/   (ou ~/miniforge3/pkgs/)
#   puis relancer SANS sudo : bash setup_env.sh ...
#
# Pré-requis :
#   - Anaconda / Miniforge installé pour l'utilisateur courant
#   - CUDA 11.8 disponible sur la machine pour PyTorch GPU
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

ENV_NAME="qc4bias"
PYTHON_VERSION="3.10"
CUDA_TAG="cu118"   # wheel index PyTorch (CUDA 11.8)

MODE="all"
WITH_NNUNET=0
for arg in "$@"; do
    case $arg in
        --pytorch-only) MODE="pytorch"  ;;
        --tf-only)      MODE="tf"       ;;
        --all)          MODE="all"      ;;
        --with-nnunet)  WITH_NNUNET=1   ;;
    esac
done

# ── Trouver conda ─────────────────────────────────────────────────────────────
# Cherche conda dans les emplacements courants ; initialise le shell si besoin.
_find_conda() {
    for candidate in \
        "$HOME/anaconda3/bin/conda" \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/miniforge3/bin/conda" \
        "/opt/anaconda3/bin/conda" \
        "/opt/miniconda3/bin/conda" \
        "/opt/miniforge3/bin/conda" \
        "$(which conda 2>/dev/null || true)"
    do
        if [[ -x "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    echo ""
}

CONDA_EXE="$(_find_conda)"
if [[ -z "$CONDA_EXE" ]]; then
    echo "ERREUR : conda introuvable. Installez Miniforge3 :"
    echo "  https://github.com/conda-forge/miniforge/releases/latest"
    exit 1
fi

CONDA_BASE="$(dirname "$(dirname "$CONDA_EXE")")"
# Sourcer conda.sh pour que 'conda activate' fonctionne dans ce script
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  Installation de l'environnement QC4Bias"
echo "  Mode : $MODE  |  Env : $ENV_NAME  |  Python $PYTHON_VERSION  |  nnU-Net: $([[ $WITH_NNUNET -eq 1 ]] && echo oui || echo non)"
echo "  conda : $CONDA_EXE"
echo "══════════════════════════════════════════════════════════════"
echo ""

# ── 1. Créer l'environnement conda ────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} \|^${ENV_NAME}$"; then
    echo "[1/5] L'environnement '$ENV_NAME' existe déjà — réutilisation."
else
    echo "[1/5] Création de l'environnement conda '$ENV_NAME' (Python $PYTHON_VERSION) ..."
    conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
fi

# Chemin vers pip de l'env
ENV_PIP="$(conda run -n "$ENV_NAME" which pip)"
echo "    pip : $ENV_PIP"
echo ""

# ── 2. PyTorch avec CUDA ──────────────────────────────────────────────────────
if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    echo "[2/5] Installation de PyTorch ($CUDA_TAG) ..."
    conda run -n "$ENV_NAME" pip install \
        torch torchvision torchaudio \
        --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
    echo "    PyTorch installé."
else
    echo "[2/5] PyTorch ignoré (mode=$MODE)."
fi
echo ""

# ── 3. TensorFlow GPU ─────────────────────────────────────────────────────────
if [[ "$MODE" == "all" || "$MODE" == "tf" ]]; then
    echo "[3/5] Installation de TensorFlow (GPU via nvidia wheels) ..."
    conda run -n "$ENV_NAME" pip install "tensorflow[and-cuda]>=2.12"
    echo "    TensorFlow installé."
else
    echo "[3/5] TensorFlow ignoré (mode=$MODE)."
fi
echo ""

# ── 4. Installation du package QC4Bias ───────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[4/5] Installation de qc4bias depuis : $SCRIPT_DIR"

if [[ "$MODE" == "all" ]]; then
    conda run -n "$ENV_NAME" pip install -e "${SCRIPT_DIR}[pytorch,medsam,dinov2]"
elif [[ "$MODE" == "pytorch" ]]; then
    conda run -n "$ENV_NAME" pip install -e "${SCRIPT_DIR}[pytorch]"
elif [[ "$MODE" == "tf" ]]; then
    conda run -n "$ENV_NAME" pip install -e "${SCRIPT_DIR}[tf]"
fi
echo "    qc4bias installé en mode éditable."
echo ""

# ── 5. nnU-Net v2 (optionnel) ────────────────────────────────────────────────
if [[ "$WITH_NNUNET" -eq 1 ]]; then
    echo "[5/6] Installation de nnU-Net v2 ..."
    conda run -n "$ENV_NAME" pip install -e "${SCRIPT_DIR}[nnunet]"
    echo "    nnunetv2 installé."
else
    echo "[5/6] nnU-Net v2 ignoré (relancer avec --with-nnunet pour l'ajouter)."
fi
echo ""

# ── 6. Vérification rapide ────────────────────────────────────────────────────
echo "[6/6] Vérification ..."

if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    conda run -n "$ENV_NAME" python -c "
import torch
print(f'  PyTorch    : {torch.__version__}')
print(f'  CUDA dispo : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU        : {torch.cuda.get_device_name(0)}')
import segmentation_models_pytorch as smp
print(f'  SMP        : {smp.__version__}')
"
fi

if [[ "$MODE" == "all" || "$MODE" == "tf" ]]; then
    conda run -n "$ENV_NAME" python -c "
import tensorflow as tf
print(f'  TensorFlow : {tf.__version__}')
gpus = tf.config.list_physical_devices('GPU')
print(f'  GPU(s) TF  : {[g.name for g in gpus]}')
"
fi

conda run -n "$ENV_NAME" python -c "import qc4bias; print('  qc4bias    : OK')"
conda run -n "$ENV_NAME" python -c "import nibabel; print(f'  nibabel    : {nibabel.__version__}')"
conda run -n "$ENV_NAME" python -c "import SimpleITK; print(f'  SimpleITK  : {SimpleITK.Version()}')"
if [[ "$WITH_NNUNET" -eq 1 ]]; then
    conda run -n "$ENV_NAME" python -c "import nnunetv2; print(f'  nnunetv2   : OK')"
fi

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  Environnement prêt."
echo ""
echo "  Activer :"
echo "    conda activate $ENV_NAME"
echo ""
if [[ "$MODE" == "all" || "$MODE" == "pytorch" ]]; then
    PARENT_DIR="$(dirname "$SCRIPT_DIR")"
    echo "  Générer les données QC :"
    echo "    cd $PARENT_DIR/GenerateQCDataset"
    echo "    python run_all.py --output_dir output/"
    echo ""
    echo "  Entraîner le modèle QC :"
    echo "    cd $PARENT_DIR/TrainQC"
    echo "    python train_qc.py"
    echo ""
fi
echo "  Optionnel — nnU-Net v2 (pour get_nnunet_plan.py) :"
echo "    bash setup_env.sh --with-nnunet"
echo ""
echo "  Optionnel — poids MedSAM :"
echo "    mkdir -p $SCRIPT_DIR/Weights"
echo "    wget -O $SCRIPT_DIR/Weights/medsam_vit_b.pth \\"
echo "      https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
echo "══════════════════════════════════════════════════════════════"
echo ""
