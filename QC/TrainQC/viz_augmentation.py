"""
Visualisation des entrées du générateur QC avec augmentation activée.

Pour chaque sample sélectionné, affiche une grille :
  - colonne 0 : image brute (sans augment)
  - colonnes 1-4 : 4 versions augmentées différentes
  - rangée du haut : canal image (img)
  - rangée du bas : masque de prédiction (pred, classe en couleur)

Usage :
    python viz_augmentation.py
    python viz_augmentation.py --n_samples 6 --n_aug 5 --dsc_range 0.0 0.5
    python viz_augmentation.py --df path/to/custom.csv
"""

import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Ajouter qc_generator au path ─────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from qc_generator import (
    _load_new, _load_old, detect_format,
    apply_intensity_augmentation, apply_geometric_augmentation,
    SynthGMMAugment,
)

# ── Couleurs pour les classes du masque ──────────────────────────────────────
_CMAP_MASK = np.array([
    [0,   0,   0  ],   # 0 BG       — noir
    [255, 80,  80 ],   # 1 Myo      — rouge
    [80,  180, 255],   # 2 Tra/Cav  — bleu
    [80,  255, 120],   # 3 classe 3 — vert
    [255, 200, 0  ],   # 4 classe 4 — jaune
], dtype=np.uint8)


def colorize_mask(mask: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Masque (H,W) uint8 → RGB (H,W,3)."""
    mask = np.clip(mask, 0, n_classes - 1)
    rgb = _CMAP_MASK[mask]
    return rgb


def augment_once(img: np.ndarray, mask: np.ndarray,
                 dc_primary: float, p_zero: float) -> tuple:
    """Retourne (img_aug, mask_aug) après une passe d'augmentation complète."""
    img_a, mask_a = apply_geometric_augmentation(
        img.copy(), mask.copy(), dc_primary=dc_primary
    )
    if random.random() < p_zero:
        img_a = np.zeros_like(img_a)
    else:
        img_a = apply_intensity_augmentation(img_a)
    return img_a, mask_a


def load_row(row: pd.Series, fmt: str,
             img_root: str = '', data_root: str = '') -> tuple:
    if fmt == 'new':
        return _load_new(row)
    return _load_old(row, img_root, data_root)


def make_figure(df: pd.DataFrame, n_samples: int, n_aug: int,
                dsc_range: tuple, p_zero: float, n_classes: int,
                img_root: str, data_root: str, out_path: str):

    fmt = detect_format(df)

    # Filtrer sur la plage DSC
    dsc_col = 'dc_class1'
    if dsc_col in df.columns:
        df = df[(df[dsc_col] >= dsc_range[0]) & (df[dsc_col] <= dsc_range[1])]

    if len(df) == 0:
        print(f"[ERREUR] Aucune ligne dans la plage DSC {dsc_range}")
        sys.exit(1)

    # Sélection aléatoire de n_samples lignes
    rows = df.sample(min(n_samples, len(df)), random_state=random.randint(0, 9999))

    n_cols = 1 + n_aug      # colonne 0 = original, colonnes 1..n_aug = augmentées
    n_rows_per_sample = 2   # rangée image + rangée masque
    total_rows = n_samples * n_rows_per_sample

    fig_w = max(12, n_cols * 2.0)
    fig_h = total_rows * 2.0
    fig, axes = plt.subplots(total_rows, n_cols, figsize=(fig_w, fig_h),
                             squeeze=False)
    fig.suptitle(
        f"QC Generator — augmentation visualisation\n"
        f"DSC range [{dsc_range[0]:.2f}, {dsc_range[1]:.2f}]   "
        f"p_zero={p_zero}   {fmt} format",
        fontsize=11, y=1.0,
    )

    for s_idx, (_, row) in enumerate(rows.iterrows()):
        try:
            img, mask = load_row(row, fmt, img_root, data_root)
        except FileNotFoundError as e:
            print(f"[WARN] Fichier manquant : {e}")
            continue

        mask = np.clip(mask, 0, n_classes - 1)
        dc_primary = float(row.get('dc_class1', 1.0) or 1.0)

        row_img  = s_idx * 2
        row_mask = s_idx * 2 + 1

        dsc_str = f"DSC={dc_primary:.2f}"

        # ── Colonne 0 : original ─────────────────────────────────────────
        ax_img  = axes[row_img,  0]
        ax_mask = axes[row_mask, 0]

        ax_img.imshow(img,  cmap='gray', vmin=0, vmax=1)
        ax_img.set_title(f"Original\n{dsc_str}", fontsize=7)
        ax_img.axis('off')

        ax_mask.imshow(colorize_mask(mask, n_classes))
        ax_mask.axis('off')

        # ── Colonnes 1..n_aug : versions augmentées ──────────────────────
        for a_idx in range(n_aug):
            img_a, mask_a = augment_once(img, mask, dc_primary, p_zero)

            ax_img_a  = axes[row_img,  1 + a_idx]
            ax_mask_a = axes[row_mask, 1 + a_idx]

            zero_flag = img_a.max() == 0.0
            title = f"Aug {a_idx+1}" + (" [zero]" if zero_flag else "")

            ax_img_a.imshow(img_a, cmap='gray', vmin=0, vmax=1)
            ax_img_a.set_title(title, fontsize=7)
            ax_img_a.axis('off')

            ax_mask_a.imshow(colorize_mask(mask_a, n_classes))
            ax_mask_a.axis('off')

    # ── Étiquettes de rangées ────────────────────────────────────────────
    for s_idx in range(n_samples):
        patient = rows.iloc[s_idx].get('Patient_Name', f'sample {s_idx}')
        if isinstance(patient, str) and len(patient) > 20:
            patient = patient[:18] + '…'
        axes[s_idx * 2, 0].set_ylabel(f"{patient}\nimage", fontsize=7, rotation=0,
                                       labelpad=60, va='center')
        axes[s_idx * 2 + 1, 0].set_ylabel("mask", fontsize=7, rotation=0,
                                            labelpad=60, va='center')

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"Figure sauvegardée : {out_path}")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    _DF_DEFAULT = os.path.join(_HERE, '..', 'Dataframes', 'df_APHM_tdf.csv')

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--df',        default=_DF_DEFAULT,
                        help='Chemin vers le CSV (format new ou legacy)')
    parser.add_argument('--n_samples', type=int, default=4,
                        help='Nombre de samples à afficher (défaut 4)')
    parser.add_argument('--n_aug',     type=int, default=4,
                        help='Nombre de versions augmentées par sample (défaut 4)')
    parser.add_argument('--dsc_range', type=float, nargs=2, default=[0.0, 1.0],
                        metavar=('MIN', 'MAX'),
                        help='Filtrer sur dc_class1 dans [MIN, MAX]')
    parser.add_argument('--p_zero',    type=float, default=0.3,
                        help='Probabilité image zéro (défaut 0.3)')
    parser.add_argument('--n_classes', type=int, default=3,
                        help='Nombre de classes (défaut 3)')
    parser.add_argument('--img_root',  default='',
                        help='Racine images (format legacy uniquement)')
    parser.add_argument('--data_root', default='',
                        help='Racine prédictions (format legacy uniquement)')
    parser.add_argument('--out', default=os.path.join(_HERE, 'output',
                                                       'viz_augmentation.png'),
                        help='Chemin de sortie de la figure')
    args = parser.parse_args()

    df_path = os.path.realpath(args.df)
    if not os.path.exists(df_path):
        print(f"[ERREUR] Dataframe introuvable : {df_path}")
        sys.exit(1)

    df = pd.read_csv(df_path)
    print(f"Dataframe chargé : {len(df):,} lignes depuis {df_path}")

    make_figure(
        df=df,
        n_samples=args.n_samples,
        n_aug=args.n_aug,
        dsc_range=tuple(args.dsc_range),
        p_zero=args.p_zero,
        n_classes=args.n_classes,
        img_root=args.img_root,
        data_root=args.data_root,
        out_path=args.out,
    )


if __name__ == '__main__':
    main()
