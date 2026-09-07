# QC4Bias — Quality Control for Bias Detection in Medical Image Segmentation

QC4Bias is a framework for training lightweight **quality control (QC) models** that estimate the segmentation quality of segmented images *without ground truth*, and for studying how segmentation errors distribute across patient subgroups (bias detection and mitigation).

This repository accompanies our paper submission. It provides:
- Tools to **prepare your own QC training dataset** 
- A **QC model training pipeline** (default: real image as input, no synthetic augmentation)
- Scripts to **compare segmentation architectures** and quantify bias

---

![plot](./images/visual_abstract.png)

## Table of Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Dataset Preparation](#dataset-preparation)
4. [Generate a QC Training Dataset](#generate-a-qc-training-dataset)
5. [Train a QC Model](#train-a-qc-model)
6. [Run Experiments](#run-experiments)
7. [Project Structure](#project-structure)

---

## Requirements

- Linux (tested on Ubuntu 22.04)
- CUDA 11.8 compatible GPU (≥ 8 GB VRAM recommended)
- Anaconda / Miniforge ([install Miniforge](https://github.com/conda-forge/miniforge/releases/latest))
- Python 3.10

The QC training uses **TensorFlow 2**. The segmentation architectures and QC dataset generation use **PyTorch** via [`segmentation-models-pytorch`](https://github.com/qubvel/segmentation_models.pytorch).

---

## Installation

Clone the repository and run the setup script (no `sudo` required):

```bash
git clone https://gitlab.com/jorisfournell/qc4bias.git
cd qc4bias

# Install everything (PyTorch + TensorFlow + SMP)
bash setup_env.sh

# Or: PyTorch only (for dataset generation and segmentation experiments)
bash setup_env.sh --pytorch-only

# Or: TensorFlow only (for QC model training)
bash setup_env.sh --tf-only

# Activate the environment
conda activate qc4bias
```

The setup script creates a conda environment named `qc4bias`, installs PyTorch (CUDA 11.8), TensorFlow GPU, and the `qc4bias` package in editable mode.

**Manual installation** (if you prefer pip):

```bash
conda create -n qc4bias python=3.10
conda activate qc4bias

# PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# TensorFlow GPU
pip install "tensorflow[and-cuda]>=2.12"

# QC4Bias package (core + PyTorch extras)
pip install -e ".[pytorch]"
```

**Verify the installation:**

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
python -c "import qc4bias; print('qc4bias: OK')"
```

## Example of usage with Total Segmentator MR dataset

### 1. Dataset preparation

```bash
python scripts_datasets/TS/generate_TS_liver_DS.py
```

### 2. Generate QC dataset

```bash
cd src/qc4bias/QC/GenerateQCDataset
python run_all.py --config config_totalsegmentator
```

### 3. Train QC model

```bash
cd src/qc4bias/QC/TrainQC
python train_qc.py --config cfg_legacy_TS_Liver
```

### 4. Bias discovery/mitigation experiment

YAML configuration in experiments/config_xp1.yaml

```bash
python experiments/exp_TS.py 
```

---

## Dataset Preparation

---

### Expected dataset structure 

```
your_dataset/
├── df_dataset.csv # Necessary for bias discovery, optional to train QC model
└── {PatientID}/
    ├── images/          
    │   ├── slice_000.png
    │   └── ...
    └── segmentations/    # single-channel PNG, uint8 (class indices)
        ├── slice_000.png
        └── ...
```

**df_dataset.csv:** a dataframe with the meta-informations for all subjects.
**Images:** 3-channel PNG, pixel values [0, 255], normalized (CLAHE or min-max recommended).
**Masks:** single-channel PNG, pixel value = class index (0 = background, 1 = class 1, ...).


#### Total Segmentator example

python scripts_datasets/TS/generate_TS_liver_DS.py

#### Cardiac public datasets (ACDC, M&Ms, EMIDEC)

Use the extraction functions in `src/qc4bias/ds_creation/extract_infos.py` to build a standardized metadata dataframe from the raw dataset folders, then call `CreateQC4BiasDataset()` to convert everything to the unified PNG format.

#### Step 1 — Extract metadata

```python
from qc4bias.ds_creation.extract_infos import (
    ExtractInfosACDC,
    ExtractInfosMM,
    ExtractInfosEmidec,
)
import pandas as pd

# ACDC — requires root/patient*/ folders + Base_100_Magnet.txt + MICCAI_Poids_Taille_VOK.xlsx
df_acdc = ExtractInfosACDC('/path/to/ACDC/')

# M&M — requires Updated_Dataset_information.csv in root
df_mm = ExtractInfosMM('/path/to/MandM/')

# EMIDEC
df_emidec = ExtractInfosEmidec('/path/to/EMIDEC/')

# Merge multiple datasets
df_infos = pd.concat([df_acdc, df_mm], ignore_index=True)
```

Each extraction function returns a dataframe with columns: `Patient_Name`, `DS_Origin`, `Path_Image_Origin`, `Path_Mask_Origin`, `Data_Format_Origin` (`'3DNifti'`, `'4DNifti'`, or `'PNG Preprocessed'`), `Has_Mask` (`'GT'`, `'NN'`, or `None`), `Machine`, `Pathological_Group`, `Age`, `Sex`, `Weight`, `Height`.

#### Step 2 — Convert to unified PNG format

```python
from qc4bias.ds_creation.creation import CreateQC4BiasDataset

df_dataset = CreateQC4BiasDataset(
    df_infos=df_infos,
    root_ds_final='/path/to/output_dataset/',
)
# Saves df_dataset.csv and all PNGs under root_ds_final/
```

This handles Nifti resampling, histogram equalization, and saving in the expected folder structure.

---


#### Metadata CSV (`df_dataset.csv`)

`df_dataset.csv` is the **patient-level** metadata file produced by `CreateQC4BiasDataset()`. It has one row per patient (or per ED/ES frame), not one row per slice.

Example for cardiac segmentation: 

| Column | Description |
|--------|-------------|
| `Patient_Name` | Unique patient identifier |
| `DS_Origin` | Source dataset (e.g. `"ACDC"`, `"MyDataset"`) |
| `Path_Patient_DS` | Path to the patient's folder in the unified dataset |
| `Has_Mask` | `'GT'` (ground truth), `'NN'` (predicted mask), or `None` |
| `Machine` | MRI scanner (e.g. `"Siemens 1.5T"`) |
| `Pathological_Group` | Clinical group (e.g. `"Healthy"`, `"HCM"`, `"DCM"`) |
| `Age`, `Sex`, `Weight`, `Height` | Patient demographics |
| `Age_group`, `Weight_group`, `Height_group` | Derived quartile groups (auto-computed) |
| `Number_Slices` | Number of 2D slices for this patient |

This file is used by `extract_experience_subsets()` to split patients into DA/DB/DC. It does **not** contain Dice scores or per-slice paths — those are in the QC training CSV, produced automatically by `GenerateQCDataset/run_all.py` (see next section).



## Generate a QC Training Dataset with target DSC Loss

The QC model requires a training set with **diverse segmentation quality** (Dice scores uniformly spread across [0, 1]). The `GenerateQCDataset` pipeline creates this by training multiple segmentation architectures with varying objectives and collecting their predictions.

### Quick start

```bash
cd src/qc4bias/QC/GenerateQCDataset
python run_all.py --config /path/to/config_file 
```

This script:
1. Trains segmentation architectures (Segformer, U-Net, FPN, DeepLabV3+, ...) on your dataset
2. Iteratively steers each model toward target Dice values to fill all histogram bins
3. Saves predictions + Dice labels
4. Builds a final dataframe 

### Configuration

Edit a config file (example in `QC/GenerateQCDataset/config_totalsegmentator`) to adjust:

```python

DATASET_ROOT = '/path_to_dataset/'

# Subject-level CSV (one row per patient, with Patient_Name + DS_Origin columns)
DF_DATASET_PATH = os.path.join(DATASET_ROOT, 'df_totalsegmentator.csv')

# Architectures to use (subset for faster runs)
ARCHITECTURES_TO_RUN = [
    ('unet',       'resnet34',        'imagenet'),
    ('segformer',  'mit_b0',          'imagenet'),
    ('fpn',        'efficientnet-b4', 'imagenet'),
]

# Target number of masks per architecture
N_TARGET_MASKS_PER_ARCH = 100_000

# Number of histogram bins (target: uniform coverage)
N_BINS = 20

# Minimum bin coverage before stopping
MIN_BIN_COVERAGE = 0.90

# If True: only save a mask (PNG + DF row) when its DSC bin is new for that
# image. Avoids accumulating (image, bin) duplicates and fills df_minimal
# more efficiently. Disabled by default for compatibility.
ONLY_NEW_BINS = False

```

### Expected outputs

```
output/
├────── figures/segformer_mit_b2/ # Visual reports of generated masks and DSC distribution
│   ├── histograms/ #Json objects to track and balance DSC histogram
│   ├── predictions/segformer_mit_b2/      # PNG ground truth masks
│   └── dataframes/segformer_mit_b2.csv   # Metrics scores per image
└── df_global.csv     # Merged dataframe over different archs (ready for QC training)
```

---

## Train a QC Model

The QC model takes as input an image + its segmentation prediction and outputs an estimated Dice score per class.

**Default mode: real image as input** (no synthetic augmentation, no image zeroing). 

```bash
cd src/qc4bias/QC/TrainQC
python train_qc.py --config cfg_legacy_TS_Liver
```

### 1. Configure your dataset

Edit `QC/TrainQC/config_train.py`:

```python
# Point to your QC dataset CSV
DF_SOURCES = [
    {
        'path':   '/path/to/your/df_qc_dataset.csv',
        'format': 'new',     # 'new' = GenerateQCDataset format
    },
]

# Number of segmentation classes (background included)
N_CLASSES = 3   # adjust to your dataset

# Model architecture: 'legacy' (U-Net) or 'nnunet'
MODEL_ARCH = 'legacy'

# Default: use real image as input (no zeroing)
P_ZERO_IMAGE = 0.3      # 0.0 = always use real image

# No synthetic augmentation (default)
SYNTH_GMM = {"enabled": False}
```

### 2. Train

```bash
cd QC/TrainQC
python train_qc.py
```

Optional CLI arguments:

```bash
python train_qc.py \
    --n_classes 3 \
    --epochs 160 \
    --batch_size 24 \
    --steps 6000 \
    --model_name my_qc_model
```

### 3. Outputs

```
QC/TrainQC/output/
├── weights/
│   ├── my_qc_model_best.keras    # best validation loss
│   └── my_qc_model_final.keras   # end of training
├── figures/
│   └── training_curve.png
└── results/
    └── df_ae_2D_my_qc_model.csv  # absolute errors on test set
```

### Other training modes

| Mode | `P_ZERO_IMAGE` | `SYNTH_GMM.enabled` | Description |
|------|---------------|---------------------|-------------|
| **Real image (default)** | `0.0` | `False` | Image + prediction as input |
| Mask only | `1.0` | `False` | Prediction mask only (no image) |
| Mixed | `0.3` | `False` | 30% mask-only, 70% real image |
| SynthGMM | `0.3` | `True` | Synthetic images from masks (GMM) |



---

## Run Experiments

An example of script and configuration to run a bias discovery experiment can be found at [experiments/exp_TS.py](experiments/exp_TS.py) goes with config_xp1.yaml.

```bash
python experiments/exp_TS.py
```

### Experimental design

The experiment follows a 3-way split on your dataset:

| Split | Role |
|-------|------|
| **DA** | Training set — one subgroup, with ground truth |
| **DB** | Test set — the rest of the data (GT not required) |
| **DC** | Subset of DB with GT — reference for validating QC estimates |

It then runs a bias detection + mitigation loop:

```
Step 0 : train on DA → infer on DB+DC → QC evaluation → bias boxplots
Step 1 : add QC-filtered pseudo-labels from DB to DA → retrain → re-evaluate
...
Step N : idem
```

### Outputs

```
Experiments/my_experiment/
├── df_experiment.csv        # DA/DB/DC assignment
├── step_0/
│   ├── Predictions/         # PNG segmentation masks on DB+DC
│   ├── Weights/             # model checkpoint
│   ├── Quality/             # QC output CSV (estimated Dice per slice)
│   ├── Metrics/             # GT metrics on DC (Dice, HD)
│   └── Plots/               # bias boxplots per subgroup
├── step_1/
│   └── ...                  # after 1st pseudo-label injection
└── step_N/
    └── ...
```

---

## Project Structure

```
qc4bias/
├── src/qc4bias/                  # Python package
│   ├── ds_creation/              # Dataset creation & Nifti→PNG conversion
│   ├── segmentation/             # PyTorch segmentation (models, training, inference)
│   ├── evaluation/               # QC models (TF) + GT metrics
│   ├── mitigation/               # Pseudo-labeling for bias mitigation
│   ├── integration/              # Experiment orchestration utilities
│   ├── visualization/            # Plotting utilities
│   └── synth_gmm.py              # SynthSeg-style augmentation (optional)
│
├── src/qc4bias/QC/
│   ├── GenerateQCDataset/        # QC training data generation (PyTorch)
│   │   ├── run_all.py            # Main entry point
│   │   ├── config.py             # Architectures, phases, bins
│   │   └── ...
│   └── TrainQC/                  # QC model training (TensorFlow)
│       ├── train_qc.py           # Main entry point
│       ├── compare_archs.py      # Multi-experiment launcher
│       ├── config_train.py       # Dataset paths and training config
│       └── ...
│
├── experiments/
│   └── run_experiment.py         # Template: bias detection + mitigation
│   └── config_experiment.yaml

├── setup_env.sh                  # One-command environment setup
├── pyproject.toml                # Package metadata & dependencies
└── README.md
```

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{qc4bias2026,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {2025},
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
