# Rapport de migration QC4Bias

## Résumé

1. **Restructuration complète** en package Python installable (`pip install -e .`)
2. **Backend PyTorch** pour la segmentation via `segmentation_models_pytorch` (SMP)
3. **MedSAM** comme option de segmentation supplémentaire
4. **Compatibilité TF 2.x** pour le pipeline QC existant
5. **Compatibilité pandas 2.x** (remplacement des `df.append` dépréciés)

---

## 1. Restructuration en package Python

### Avant → Après

```
AVANT (plat, sans __init__.py)      APRÈS (package installable)
├── DSCreation/                      ├── src/qc4bias/
│   └── DSCreation/                  │   ├── __init__.py
├── Evaluation_3/                    │   ├── ds_creation/
├── Integration_5/                   │   ├── evaluation/
├── MakeFigures/                     │   │   ├── models/
├── Mitigation_4/                    │   │   ├── inference/
├── Segmentation/                    │   │   ├── generator/
├── Experiment17_1Do.py              │   │   └── gt_evaluation/
└── Experiment18_1Do.py              │   ├── segmentation/
                                     │   │   ├── models/
                                     │   │   ├── training/
                                     │   │   ├── inference/
                                     │   │   ├── loss/
                                     │   │   └── generator/
                                     │   ├── mitigation/
                                     │   ├── integration/
                                     │   └── visualization/
                                     ├── experiments/
                                     ├── pyproject.toml
                                     └── setup.py
```

### Renommages de modules

| Ancien chemin | Nouveau chemin | Raison |
|---|---|---|
| `DSCreation/DSCreation/DSAnalysis.py` | `ds_creation/analysis.py` | Suppression du double imbriquement |
| `Evaluation_3/` | `evaluation/` | Suppression du numéro de version |
| `Mitigation_4/` | `mitigation/` | Idem |
| `Integration_5/` | `integration/` | Idem |
| `MakeFigures/MakePlots.py` | `visualization/plots.py` | Nom plus descriptif |

### Installation

```bash
# Conda environment (recommandé)
conda create -n qc4bias python=3.10

# Installation du package
pip install -e ".[pytorch]"    # PyTorch + SMP
pip install -e ".[tf]"         # TensorFlow (pour QC)
pip install -e ".[all]"        # Tout
pip install -e ".[medsam]"     # MedSAM
```

---

## 2. Backend PyTorch (SMP)

### Fichiers créés

| Module | Fichier | Rôle |
|---|---|---|
| `segmentation.models` | `pytorch_models.py` | Factory de modèles SMP + MedSAM |
| `segmentation.generator` | `pytorch_generator.py` | `Dataset` + `DataLoader` PyTorch |
| `segmentation.loss` | `pytorch_losses.py` | Weighted BCE + Dice (port fidèle du TF) |
| `segmentation.training` | `pytorch_trainer.py` | Boucle d'entraînement + checkpointing |
| `segmentation.inference` | `pytorch_inference.py` | Inférence PNG identique au TF |
| `segmentation.models` | `medsam_model.py` | Wrapper MedSAM multi-classes |

### Architectures disponibles

| Architecture | Clé `arch` | + Backbones |
|---|---|---|
| U-Net | `unet` | 800+ via `encoder_name` |
| U-Net++ | `unetplusplus` | ResNet, EfficientNet, MobileNet... |
| MAnet | `manet` | ConvNeXt, DenseNet... |
| LinkNet | `linknet` | |
| FPN | `fpn` | |
| PSPNet | `pspnet` | |
| PAN | `pan` | |
| DeepLabV3 | `deeplabv3` | |
| DeepLabV3+ | `deeplabv3plus` | |
| **MedSAM** | `medsam` | ViT-B (nécessite checkpoint) |

### Usage

```python
pytorch_parameters = {
    "arch": "deeplabv3plus",
    "encoder_name": "efficientnet-b4",
    "encoder_weights": "imagenet",
}
# Ou pour MedSAM:
pytorch_parameters = {
    "arch": "medsam",
    "checkpoint_path": "medsam_vit_b.pth",
    "freeze_encoder": True,
}


## 3. MedSAM

- Wrapper `MedSAMMultiClass` qui ajoute une tête convolutive multi-classes
  au-dessus du décodeur SAM binaire
- Upscale automatique 128→1024 (résolution native SAM) puis downscale
- Prompt = bounding box pleine image (pas de prompt utilisateur requis)
- Options `freeze_encoder` / `freeze_decoder` pour fine-tuning efficace

---

## 4. Compatibilité I/O

**Inchangé** : Le pipeline QC reçoit le même format de données :
- Entrée : PNG 128×128 RGB, /255
- Sortie : PNG 128×128 mono-canal, classes entières 0-4
- Post-traitement : `getLargestConnectedComponent_2D`

---

## 5. Corrections de professionnalisation

| Changement | Fichier(s) | Impact |
|---|---|---|
| Imports TF 1.x → TF 2.x (`tensorflow.python.keras` → `tensorflow.keras`) | `qc_resnet.py`, `qc_unet_uk.py` | Compatibilité TF 2.x |
| `df.append()` → `df._append()` / `pd.concat()` | `qc_inference.py`, `scoring.py`, `pseudo_labelling.py` | Compatibilité pandas 2.x |
| Suppression dépendance TF inutile | `evaluation/generator/generator.py` | Les fonctions `one_hot`/`create_x_qc` sont pure numpy |
| `np.ascontiguousarray` avant `torch.from_numpy` | `pytorch_generator.py` | Fix strides négatifs après augmentation imgaug |
| Configuration centralisée en dicts | `experiment_pytorch.py` | Lisibilité, pas de redéfinitions multiples |
| `DataLoader` avec `num_workers` + `pin_memory` | `pytorch_generator.py` | Chargement parallèle vs séquentiel Keras |
| `pyproject.toml` + `setup.py` | Racine | Installation standard PEP 517/518 |
| 16 `__init__.py` ajoutés | Tous les sous-modules | Import correct en tant que package |
| `.gitignore` étendu | `.gitignore` | `.egg-info`, `venv/`, `Experiments/`, `.vscode/` |

---

## 6. Test de validation

Pipeline complet vérifié sur `Test_Dataset_Final/` :

```
✓ pip install -e ".[pytorch]"     → qc4bias 0.1.0 installé
✓ DataLoaders PyTorch             → Train: 5 batches, Val: 2 batches
✓ Entraînement UNet (2 epochs)    → val_dice_metric: 4.48
✓ Inférence                       → 17 masques PNG générés
✓ Métriques GT                    → DSC Myo: 0.008, DSC Cav+: 0.11
✓ QC (TF ResNet)                  → QC 3D pour 2 patients
```

Sorties dans `Experiments/TEST_SHORT/` :
- `Weights/CNN_best_val.pth`, `CNN_final.pth`
- `Plots/training_curve.png`
- `Predictions_DB_DC/` (masques PNG)
- `Quality/metrics_2D.csv`, `metrics_3D.csv`, `QC_2D_*.csv`, `QC_3D_*.csv`

---

## 7. Structure finale des fichiers

Les anciens fichiers (`Segmentation/`, `Evaluation_3/`, etc.) sont conservés
tels quels pour compatibilité. Le nouveau code est dans `src/qc4bias/`.
