"""
Visualise les prédictions SegFormer (XP_PyTorch_01) vs DenseNet (XP18) pour les patients ACDC
ayant le plus grand écart entre le score QC (MC_1Do_ultbal) et le score GT.

Sortie : Experiments/Comparaison_Erreurs_ACDC/  (un PNG par patient)

Usage:
    cd /home/jorfo/Documents/Codage/Jupyter_Clean/QC4Bias
    python experiments/visualize_errors_segformer_vs_densenet.py
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from glob import glob
from natsort import natsorted
import matplotlib.gridspec as gridspec

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

FOLDER_PT  = "Experiments/XP_PyTorch_01/XP_PyTorch_01_Training_1_GT_894_PL_0"
FOLDER_DN  = "Experiments/XP18_1Do_noIM/XP18_1Do_noIM_Training_1_GT_894_PL_0"
FOLDER_GT  = "Test_Dataset_Final/ACDC"
FOLDER_OUT = "Experiments/Comparaison_Erreurs_ACDC"
N_TOP      = 8   # Nombre de patients à visualiser

os.makedirs(FOLDER_OUT, exist_ok=True)

# Palette de couleurs par classe (RGBA, alpha=0.6)
# Classes : 0=BG, 1=Myo, 2=Tra, 3=Cav, 4=MP
COLORS = np.array([
    [0,   0,   0,   0  ],   # 0 BG        — transparent
    [50,  255, 50,  160],   # 1 Myo       — vert
    [50,  50,  255, 160],   # 2 Tra/Cav+  — bleu
    [255, 80,  80,  160],   # 3 Cav       — rouge
    [255, 230, 50,  160],   # 4 MP        — jaune
], dtype=np.uint8)


def mask_to_rgba(mask):
    """Masque classe → image RGBA colorisée."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for cls in range(len(COLORS)):
        rgba[mask == cls] = COLORS[cls]
    return rgba


def overlay_mask(img_gray, mask, alpha=0.55):
    """Superpose un masque coloré sur une image en niveaux de gris. Retourne uint8 RGB."""
    # Normalise l'image
    img = img_gray.astype(np.float32)
    if img.max() > 0:
        img = img / img.max()
    bg = np.stack([img * 255] * 3, axis=-1).astype(np.uint8)

    rgba = mask_to_rgba(mask)
    color_rgb = rgba[:, :, :3]
    mask_alpha = (rgba[:, :, 3:4] / 255.0) * alpha

    out = (bg * (1 - mask_alpha) + color_rgb * mask_alpha).astype(np.uint8)
    return out


def load_slices(folder, patient):
    paths = natsorted(glob(os.path.join(folder, "ACDC", patient, "segmentations", "*.png")))
    imgs  = [cv2.imread(p, 0) for p in paths]
    return imgs, paths


def load_mri(patient):
    paths = natsorted(glob(os.path.join(FOLDER_GT, patient, "images_ada", "*.png")))
    imgs  = [cv2.imread(p, -1) for p in paths]
    return imgs


def load_gt(patient):
    paths = natsorted(glob(os.path.join(FOLDER_GT, patient, "segmentations", "*.png")))
    imgs  = [cv2.imread(p, 0) for p in paths]
    return imgs


# ═══════════════════════════════════════════════════════════════════════════════
# IDENTIFICATION DES PATIENTS À FORT ÉCART
# ═══════════════════════════════════════════════════════════════════════════════

qc3 = pd.read_csv(f"{FOLDER_PT}/Quality/QC_3D_Mix.csv", index_col=0)
gt3 = pd.read_csv(f"{FOLDER_PT}/Quality/metrics_3D.csv", index_col=0)

acdc_qc = qc3[qc3['DS_Origin'] == 'ACDC'][['Patient_Name','DSC Myo','DSC Cav+']].rename(
    columns={'DSC Myo': 'QC_Myo', 'DSC Cav+': 'QC_Cav'})
acdc_gt = gt3[gt3['DS_Origin'] == 'ACDC'][['Patient_Name','DSC Myo','DSC Cav+']].rename(
    columns={'DSC Myo': 'GT_Myo', 'DSC Cav+': 'GT_Cav'})

merged = acdc_qc.merge(acdc_gt, on='Patient_Name')
merged['gap_Myo']  = merged['QC_Myo'] - merged['GT_Myo']
merged['gap_Cav']  = merged['QC_Cav'] - merged['GT_Cav']
merged['gap_abs']  = merged['gap_Myo'].abs() + merged['gap_Cav'].abs()

# Garder seulement les patients présents dans les deux expériences
def has_preds(patient):
    return (os.path.exists(os.path.join(FOLDER_PT, "Predictions_DB_DC/ACDC", patient)) and
            os.path.exists(os.path.join(FOLDER_DN, "Predictions_DB_DC/ACDC", patient)))

merged = merged[merged['Patient_Name'].apply(has_preds)]
merged = merged.sort_values('gap_abs', ascending=False).head(N_TOP)

print(f"Patients sélectionnés ({len(merged)}) :")
print(merged[['Patient_Name','QC_Myo','GT_Myo','gap_Myo','QC_Cav','GT_Cav','gap_Cav']].to_string())

# ═══════════════════════════════════════════════════════════════════════════════
# SÉLECTION DES COUPES REPRÉSENTATIVES
# ═══════════════════════════════════════════════════════════════════════════════

def pick_slices(n_total, n_pick=5):
    """Sélectionne n_pick indices bien répartis (excl. premières/dernières)."""
    valid = list(range(1, n_total - 1))  # évite coupes apicale/basale extrêmes
    if len(valid) <= n_pick:
        return valid
    idx = np.linspace(0, len(valid) - 1, n_pick, dtype=int)
    return [valid[i] for i in idx]


# ═══════════════════════════════════════════════════════════════════════════════
# GÉNÉRATION DES FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

COL_LABELS = ["IRM", "GT", "SegFormer\n(XP_PyTorch_01)", "DenseNet\n(XP18)"]
legend_patches = [
    mpatches.Patch(facecolor=(50/255, 255/255, 50/255),  label='Myo'),
    mpatches.Patch(facecolor=(50/255, 50/255, 255/255),  label='Tra / Cav+'),
    mpatches.Patch(facecolor=(255/255, 80/255, 80/255),  label='Cav'),
    mpatches.Patch(facecolor=(255/255, 230/255, 50/255), label='MP'),
]

for _, row in merged.iterrows():
    patient = row['Patient_Name']
    print(f"\n→ {patient}")

    mri_imgs  = load_mri(patient)
    gt_masks  = load_gt(patient)
    sf_masks, _ = load_slices(FOLDER_PT + "/Predictions_DB_DC", patient)
    dn_masks, _ = load_slices(FOLDER_DN + "/Predictions_DB_DC", patient)

    n_slices  = len(mri_imgs)
    slice_ids = pick_slices(n_slices, n_pick=5)
    n_cols    = len(slice_ids)

    # Figure : 4 lignes (IRM, GT, SegFormer, DenseNet) × n_cols coupes
    fig, axes = plt.subplots(4, n_cols, figsize=(n_cols * 2.5, 4 * 2.5 + 1.2))
    fig.patch.set_facecolor('#1a1a2e')

    title = (f"{patient}  |  SegFormer → QC Myo={row['QC_Myo']:.3f}  GT Myo={row['GT_Myo']:.3f}  "
             f"Δ={row['gap_Myo']:+.3f}   |   QC Cav={row['QC_Cav']:.3f}  GT Cav={row['GT_Cav']:.3f}  "
             f"Δ={row['gap_Cav']:+.3f}")
    fig.suptitle(title, fontsize=9, color='white', y=0.99)

    for col_idx, s in enumerate(slice_ids):

        if s >= len(mri_imgs):
            continue

        mri = mri_imgs[s] if s < len(mri_imgs) else np.zeros((128, 128), np.uint8)
        gt  = gt_masks[s]  if s < len(gt_masks) else np.zeros((128, 128), np.uint8)
        sf  = sf_masks[s]  if s < len(sf_masks) else np.zeros((128, 128), np.uint8)
        dn  = dn_masks[s]  if s < len(dn_masks) else np.zeros((128, 128), np.uint8)

        mri8 = (mri.astype(np.float32) / mri.max() * 255).astype(np.uint8) if mri.max() > 0 else mri.astype(np.uint8)
        panels = [
            np.stack([mri8]*3, -1),
            overlay_mask(mri, gt),
            overlay_mask(mri, sf),
            overlay_mask(mri, dn),
        ]

        for row_idx, (ax, img) in enumerate(zip(axes[:, col_idx], panels)):
            ax.imshow(img, cmap='gray' if row_idx == 0 else None, vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor('#1a1a2e')
            for spine in ax.spines.values():
                spine.set_edgecolor('#444')
            if col_idx == 0:
                ax.set_ylabel(COL_LABELS[row_idx], color='white', fontsize=8,
                              rotation=0, labelpad=55, va='center')
            if row_idx == 0:
                ax.set_title(f"Coupe {s+1}/{n_slices}", fontsize=7, color='#aaa')

    fig.legend(handles=legend_patches, loc='lower center', ncol=4,
               framealpha=0.3, facecolor='#1a1a2e', labelcolor='white',
               fontsize=8, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    outpath = os.path.join(FOLDER_OUT, f"{patient}_comparison.png")
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"   Sauvegardé : {outpath}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE RÉCAPITULATIVE (une ligne par patient, coupes médianes)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n→ Génération de la figure récapitulative...")
n_patients = len(merged)
fig, axes = plt.subplots(n_patients, 4, figsize=(4 * 3, n_patients * 3))
fig.patch.set_facecolor('#1a1a2e')
fig.suptitle("Erreurs SegFormer vs DenseNet — ACDC (patients triés par écart QC/GT décroissant)",
             fontsize=10, color='white', y=1.002)

for p_idx, (_, row) in enumerate(merged.iterrows()):
    patient = row['Patient_Name']

    mri_imgs = load_mri(patient)
    gt_masks = load_gt(patient)
    sf_masks, _ = load_slices(FOLDER_PT + "/Predictions_DB_DC", patient)
    dn_masks, _ = load_slices(FOLDER_DN + "/Predictions_DB_DC", patient)

    s = len(mri_imgs) // 2  # Coupe médiane

    mri = mri_imgs[s]
    gt  = gt_masks[s]
    sf  = sf_masks[s]
    dn  = dn_masks[s]
    mri8 = (mri.astype(np.float32) / mri.max() * 255).astype(np.uint8) if mri.max() > 0 else mri.astype(np.uint8)

    panels = [
        np.stack([mri8]*3, -1),
        overlay_mask(mri, gt),
        overlay_mask(mri, sf),
        overlay_mask(mri, dn),
    ]

    for c, (ax, img) in enumerate(zip(axes[p_idx], panels)):
        ax.imshow(img, cmap='gray' if c == 0 else None, vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor('#1a1a2e')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')

    # Étiquette de ligne
    axes[p_idx, 0].set_ylabel(
        f"{patient}\nΔMyo={row['gap_Myo']:+.2f}\nΔCav={row['gap_Cav']:+.2f}",
        color='white', fontsize=7, rotation=0, labelpad=70, va='center')

    if p_idx == 0:
        for c, lbl in enumerate(COL_LABELS):
            axes[0, c].set_title(lbl.replace('\n',' '), color='white', fontsize=8)

fig.legend(handles=legend_patches, loc='lower center', ncol=4,
           framealpha=0.3, facecolor='#1a1a2e', labelcolor='white',
           fontsize=8, bbox_to_anchor=(0.5, -0.01))

plt.tight_layout()
recap_path = os.path.join(FOLDER_OUT, "recap_SegFormer_vs_DenseNet.png")
plt.savefig(recap_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f"   Récapitulatif : {recap_path}")
print("\nTerminé.")
