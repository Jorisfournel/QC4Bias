# QC4Bias — Quality Control for Bias Detection in Medical Image Segmentation

QC4Bias is a framework for training lightweight **quality control (QC) models** that estimate the segmentation quality of segmented images *without ground truth*, and for studying how segmentation errors distribute across patient subgroups (bias detection and mitigation).

This repository accompanies our paper submission. It provides:
- Tools to **prepare your own QC training dataset** 
- A **QC model training pipeline** (default: real image as input, no synthetic augmentation)
- Scripts to **compare segmentation architectures** and quantify bias

---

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

---

## Dataset Preparation

QC4Bias provides built-in extraction functions for several public cardiac MRI datasets, and supports any custom dataset as long as the data is in the expected format.

---

### Option A — Supported public datasets (ACDC, M&Ms, EMIDEC)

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

### Option B — Custom dataset or non-cardiac task

If your data is not one of the above, build `df_infos` manually and call `CreateQC4BiasDataset()`, or produce the PNG files directly and write a CSV matching the expected format.

#### Folder structure

```
your_dataset/
├── df_dataset.csv
└── {PatientID}/
    ├── images_3ch/          # 3-channel PNG (RGB), uint8
    │   ├── slice_000.png
    │   └── ...
    └── segmentations_gt/    # single-channel PNG, uint8 (class indices)
        ├── slice_000.png
        └── ...
```

**Images:** 3-channel PNG, pixel values [0, 255], normalized (CLAHE or min-max recommended).
**Masks:** single-channel PNG, pixel value = class index (0 = background, 1 = class 1, ...).

#### Metadata CSV (`df_dataset.csv`)

`df_dataset.csv` is the **patient-level** metadata file produced by `CreateQC4BiasDataset()`. It has one row per patient (or per ED/ES frame), not one row per slice.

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

#### Building df_infos manually

```python
import pandas as pd

rows = []
for patient_id, path_image, path_mask in your_data_iterator:
    rows.append({
        'Patient_Name':       patient_id,
        'DS_Origin':          'MyDataset',
        'Path_Image_Origin':  path_image,        # Nifti or PNG folder
        'Path_Mask_Origin':   path_mask,         # Nifti or PNG folder
        'Data_Format_Origin': '3DNifti',         # '3DNifti', '4DNifti', or 'PNG Preprocessed'
        'Has_Mask':           'GT',              # 'GT', 'NN' (predicted), or None
        'Machine':            'Siemens 1.5T',
        'Pathological_Group': 'Healthy',
        'Age': 45, 'Sex': 'M', 'Weight': 70.0, 'Height': 175.0,
    })

df_infos = pd.DataFrame(rows)
```

---


## Generate a QC Training Dataset

The QC model requires a training set with **diverse segmentation quality** (Dice scores uniformly spread across [0, 1]). The `GenerateQCDataset` pipeline creates this by training multiple segmentation architectures with varying objectives and collecting their predictions.

### Quick start

```bash
cd QC/GenerateQCDataset
python run_all.py --data_dir /path/to/your_dataset --output_dir output/
```

This script:
1. Trains 11 segmentation architectures (Segformer, U-Net, FPN, DeepLabV3+, ...) on your dataset
2. Iteratively steers each model toward target Dice values to fill all histogram bins
3. Saves predictions + Dice labels in `output/`
4. Builds a final dataframe `output/df_qc_dataset.csv`

### Configuration

Edit `QC/GenerateQCDataset/config.py` to adjust:

```python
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
```

### Expected outputs

```
output/
├── {arch_name}/
│   ├── images/           # PNG predictions
│   ├── masks/            # PNG ground truth masks
│   └── df_minimal.csv    # Dice scores per image
└── df_qc_dataset.csv     # Merged dataframe (ready for QC training)
```

---

## Train a QC Model

The QC model takes as input an image + its segmentation prediction and outputs an estimated Dice score per class.

**Default mode: real image as input** (no synthetic augmentation, no image zeroing). 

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

To compare all modes at once:

```bash
cd QC/TrainQC
python compare_archs.py
```

This runs 3 experiments in parallel (nnunet+GMM, legacy+GMM, best+real image) and saves results in `output_compare/`.

---

## Run Experiments

The file [experiments/run_experiment.py](experiments/run_experiment.py) is a ready-to-use template for a full bias detection + mitigation experiment. Copy it, edit the configuration block at the top, and run it.

```bash
python experiments/run_experiment.py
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

### Configuration to edit

Open `experiments/run_experiment.py`. Everything to change is in **section 1** (lines ~30–70):

```python
DF_DATASET_PATH = "/path/to/your/df_dataset.csv"  # your metadata CSV

BIAS_AXIS      = "Pathological_Group"  # column to measure bias on
GROUP_TRAIN_DA = "Healthy"             # subgroup used for initial training
N_TRAIN_DA     = 100                   # number of training slices in DA
CONDITION_DA   = lambda df: df["DS_Origin"] == "MyDataset"  # optional filter on DA

ARCH      = "unet"      # segmentation arch: 'unet', 'segformer', 'fpn', 'deeplabv3plus', ...
ENCODER   = "resnet34"  # encoder backbone — see segmentation-models-pytorch docs
N_CLASSES = 3

QC_WEIGHTS_PATH = "QC/TrainQC/output/weights/my_qc_model_best.keras"

N_MITIGATION_STEPS = 3   # 0 = detection only, no retraining
PSEUDO_LABEL_CRITERIA = {          # see run_experiment.py for full format
    "3D_in": {}, "2D_in": {}, "2D_out": {},
    "Groups": [], "DS_Origin": [],
    "gap HCM": 0.0, "gap ES": 0.0,
}

OUTPUT_ROOT = "Experiments/my_experiment"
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
├── QC/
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
│
├── setup_env.sh                  # One-command environment setup
├── pyproject.toml                # Package metadata & dependencies
└── README.md
```

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{qc4bias2025,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {2025},
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
