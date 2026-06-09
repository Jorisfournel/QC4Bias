# TrainQC — Organization

## Root (Essential scripts only)
- **train_qc.py** — Main training script (entry point)
- **compare_archs.py** — Launcher for 3 experiments (nnunet+GMM, legacy+GMM, best+image)
- **qc_generator.py** — Data generator + augmentation functions
- **qc_model.py** — Legacy QC model architecture
- **qc_model_nnunet.py** — NNUNet architecture for QC
- **config_train.py** — Main config (can override with custom configs)

## Subdirectories

### `configs/` — Configuration files
- **config_aphm_test.py** — APHM test config (small dataset for testing)
- **config_exp_base.py** — Base config template for experiments

### `tests/` — Test scripts
- **test_train_qc.py** — Unit tests (architectures, augmentation, generator, training)
- **test_evaluate_2d.py** — Test evaluate_2d() function in isolation
- **train_aphm_test.py** — Quick training launcher with test config

### `viz/` — Visualization scripts
- **viz_qc_input.py** — Visualize QC inputs (images_3ch, masks, SynthGMM output, labels)

### `eval/` — Evaluation scripts
- **eval_quick.py** — Quick evaluation on saved weights (debug helper)

### `tools/` — Utility scripts
- **get_nnunet_plan.py** — Extract NNUNet plan for model inspection

### `old_scripts/` — Legacy/archived scripts
- QC_2D_UO_1Do_ultbal.py (and others)

## Output Structure

```
output_compare/
├── configs/           # Generated JSON configs per experiment
├── weights/           # Best .keras models (exp0, exp1, exp2)
├── results/           # CSV results from evaluate_2d
└── figures/           # training_curve.png
```

## Quick Start

### Run main experiments
```bash
cd TrainQC
python compare_archs.py
```

### Run tests
```bash
python tests/test_train_qc.py
python tests/test_evaluate_2d.py
python tests/train_aphm_test.py
```

### Visualize inputs
```bash
python viz/viz_qc_input.py
```

### Quick evaluation
```bash
python eval/eval_quick.py
```
