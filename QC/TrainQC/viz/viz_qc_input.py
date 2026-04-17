"""
Safety check : visualise les entrées du modèle QC telles que le générateur
les produit réellement (images_3ch + prédictions K36 + SynthGMM).

Sauvegarde QC/TrainQC/output_compare/figures/viz_qc_input.png

Usage :
    python QC/TrainQC/viz_qc_input.py
"""

import os, sys, random
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Add parent (root) directory to path
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

from QC.TrainQC.qc_generator_2D import QCGenerator, _load_new, detect_format
try:
    from qc4bias.synth_gmm import SynthGMMAugment
except ImportError:
    sys.path.insert(0, os.path.join(_root, '..', '..', 'src'))
    from qc4bias.synth_gmm import SynthGMMAugment

# ── Paramètres ────────────────────────────────────────────────────────────────

_HERE    = _root
DF_PATH  = os.path.join(_HERE, '../Dataframes', 'df_APHM_tdf.csv')
OUT_DIR  = os.path.join(_HERE, 'output_compare', 'figures')
OUT_FILE = os.path.join(OUT_DIR, 'viz_qc_input.png')

N_CLASSES  = 3
N_SAMPLES  = 6   # colonnes de la figure
SEED       = 0

# SynthGMM identique à compare_archs.py
SYNTH_GMM_CFG = dict(
    enabled=True, p=1.0,
    mu_range=(0.0, 1.0), sigma_range=(0.0, 35.0 / 255.0), apply_bias=True,
)

MASK_COLORS = np.array([
    [0.15, 0.15, 0.15],   # 0 = BG    gris foncé
    [1.00, 0.40, 0.10],   # 1 = Myo   orange
    [0.20, 0.60, 1.00],   # 2 = Cav+  bleu
], dtype=np.float32)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convertit un masque entier (H,W) en image RGB (H,W,3)."""
    m = np.clip(mask, 0, N_CLASSES - 1)
    return MASK_COLORS[m]


def load_sample(row):
    """Renvoie (img_gray, img_3ch_rgb, mask_pred, mask_gt_otsu) pour une ligne du DF."""
    img_bgr = cv2.imread(row['image_path'], cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mask = cv2.imread(row['pred_path'], cv2.IMREAD_GRAYSCALE)
    mask = np.clip(mask, 0, N_CLASSES - 1)
    gt_otsu = cv2.imread(row['gt_otsu_path'], cv2.IMREAD_GRAYSCALE)
    return img_gray, img_rgb, mask, gt_otsu


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED)

    df = pd.read_csv(DF_PATH)
    # Sélectionner N_SAMPLES lignes avec dc_class1 > 0.3 (masque non trivial)
    df_good = df[df['dc_class1'] > 0.3].sample(N_SAMPLES, random_state=SEED)

    synth = SynthGMMAugment(
        mu_range    = SYNTH_GMM_CFG['mu_range'],
        sigma_range = SYNTH_GMM_CFG['sigma_range'],
        apply_bias  = SYNTH_GMM_CFG['apply_bias'],
    )

    # ── Figure ────────────────────────────────────────────────────────────────
    # Lignes : 1=image_3ch, 2=grayscale→canal0, 3=masque K36 (coloré),
    #          4=masque GT+Otsu, 5=SynthGMM depuis GT+Otsu, 6=label dc (Myo/Cav)
    N_ROWS = 6
    fig, axes = plt.subplots(N_ROWS, N_SAMPLES,
                             figsize=(N_SAMPLES * 2.5, N_ROWS * 2.5),
                             squeeze=False)
    fig.suptitle('Entrées QC — safety check\n'
                 '(images_3ch → gray | masque K36 | GT+Otsu → SynthGMM)',
                 fontsize=11)

    for col, (_, row) in enumerate(df_good.iterrows()):
        img_gray, img_rgb, mask, gt_otsu = load_sample(row)
        synth_img = synth(gt_otsu)

        dc1  = float(row.get('dc_class1',  0.0) or 0.0)
        dc2  = float(row.get('dc_class2',  0.0) or 0.0)
        mv1  = float(row.get('mvsf_class1', 0.0) or 0.0)
        mv2  = float(row.get('mvsf_class2', 0.0) or 0.0)
        name = str(row.get('Patient_Name', '?'))

        axes[0, col].imshow(img_rgb)
        axes[0, col].set_title(name[:14], fontsize=7)

        axes[1, col].imshow(img_gray, cmap='gray', vmin=0, vmax=1)

        axes[2, col].imshow(mask_to_rgb(mask))

        axes[3, col].imshow(gt_otsu, cmap='tab20', interpolation='nearest')

        axes[4, col].imshow(synth_img, cmap='gray', vmin=0, vmax=1)

        # Labels sous forme de barres
        ax = axes[5, col]
        ax.bar([0, 1, 2, 3], [dc1, dc2, mv1, mv2],
               color=['#f66', '#66f', '#f99', '#99f'], width=0.6)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(['DC\nMyo', 'DC\nCav', 'MV\nMyo', 'MV\nCav'], fontsize=6)
        ax.tick_params(axis='y', labelsize=6)
        ax.set_title(f'dc1={dc1:.2f} dc2={dc2:.2f}', fontsize=7)

    # Étiquettes des lignes
    row_labels = [
        'images_3ch\n(RGB)',
        'canal 0\n(grayscale)',
        'masque K36\n(préd. clippé)',
        'GT+Otsu\n(16 régions)',
        'SynthGMM\n(depuis GT+Otsu)',
        'Labels\n(dc / mvsf)',
    ]
    for r, lbl in enumerate(row_labels):
        axes[r, 0].set_ylabel(lbl, fontsize=8, rotation=0,
                               labelpad=65, va='center')

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    # Ré-activer les ticks du panneau barres
    for col in range(N_SAMPLES):
        axes[5, col].set_xticks([0, 1, 2, 3])
        axes[5, col].set_xticklabels(['DC\nMyo', 'DC\nCav', 'MV\nMyo', 'MV\nCav'],
                                      fontsize=6)

    # Légende masque
    patches = [
        mpatches.Patch(color=MASK_COLORS[0], label='BG'),
        mpatches.Patch(color=MASK_COLORS[1], label='Myo'),
        mpatches.Patch(color=MASK_COLORS[2], label='Cav+'),
    ]
    fig.legend(handles=patches, loc='lower right', fontsize=8,
               title='Masque K36', ncol=3)

    plt.tight_layout(rect=[0.08, 0.02, 1.0, 0.96])
    fig.savefig(OUT_FILE, dpi=120, bbox_inches='tight')
    print(f"Figure sauvegardée : {OUT_FILE}")


if __name__ == '__main__':
    main()
