"""
Visualization of QC generator inputs with augmentation enabled.

For each selected sample, displays a grid:
  - column 0: raw image (no augmentation)
  - columns 1-4: 4 different augmented versions
  - top row: image channel (img)
  - bottom row: prediction mask (pred, class in color)

Usage:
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

# ── Add qc_generator to path ─────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from QC.TrainQC.qc_generator_2D import (
    _load_new, _load_old, detect_format,
    apply_intensity_augmentation, apply_geometric_augmentation,
    SynthGMMAugment,
)

# ── Colors for mask classes ──────────────────────────────────────────────────
_CMAP_MASK = np.array([
    [0,   0,   0  ],   # 0 BG       — black
    [255, 80,  80 ],   # 1 Myo      — red
    [80,  180, 255],   # 2 Tra/Cav  — blue
    [80,  255, 120],   # 3 class 3  — green
    [255, 200, 0  ],   # 4 class 4  — yellow
], dtype=np.uint8)


def colorize_mask(mask: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Mask (H,W) uint8 -> RGB (H,W,3)."""
    mask = np.clip(mask, 0, n_classes - 1)
    rgb = _CMAP_MASK[mask]
    return rgb


def augment_once(img: np.ndarray, mask: np.ndarray,
                 dc_primary: float, p_zero: float) -> tuple:
    """Returns (img_aug, mask_aug) after a full augmentation pass."""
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

    # Filter on DSC range
    dsc_col = 'dc_class1'
    if dsc_col in df.columns:
        df = df[(df[dsc_col] >= dsc_range[0]) & (df[dsc_col] <= dsc_range[1])]

    if len(df) == 0:
        print(f"[ERROR] No rows in DSC range {dsc_range}")
        sys.exit(1)

    # Random selection of n_samples rows
    rows = df.sample(min(n_samples, len(df)), random_state=random.randint(0, 9999))

    n_cols = 1 + n_aug      # column 0 = original, columns 1..n_aug = augmented
    n_rows_per_sample = 2   # image row + mask row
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
            print(f"[WARN] Missing file: {e}")
            continue

        mask = np.clip(mask, 0, n_classes - 1)
        dc_primary = float(row.get('dc_class1', 1.0) or 1.0)

        row_img  = s_idx * 2
        row_mask = s_idx * 2 + 1

        dsc_str = f"DSC={dc_primary:.2f}"

        # ── Column 0: original ────────────────────────────────────────────
        ax_img  = axes[row_img,  0]
        ax_mask = axes[row_mask, 0]

        ax_img.imshow(img,  cmap='gray', vmin=0, vmax=1)
        ax_img.set_title(f"Original\n{dsc_str}", fontsize=7)
        ax_img.axis('off')

        ax_mask.imshow(colorize_mask(mask, n_classes))
        ax_mask.axis('off')

        # ── Columns 1..n_aug: augmented versions ─────────────────────────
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

    # ── Row labels ─────────────────────────────────────────────────────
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
    print(f"Figure saved: {out_path}")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    _DF_DEFAULT = os.path.join(_HERE, '..', 'Dataframes', 'df_APHM_tdf.csv')

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--df',        default=_DF_DEFAULT,
                        help='Path to CSV (new or legacy format)')
    parser.add_argument('--n_samples', type=int, default=4,
                        help='Number of samples to display (default 4)')
    parser.add_argument('--n_aug',     type=int, default=4,
                        help='Number of augmented versions per sample (default 4)')
    parser.add_argument('--dsc_range', type=float, nargs=2, default=[0.0, 1.0],
                        metavar=('MIN', 'MAX'),
                        help='Filter on dc_class1 in [MIN, MAX]')
    parser.add_argument('--p_zero',    type=float, default=0.3,
                        help='Zero image probability (default 0.3)')
    parser.add_argument('--n_classes', type=int, default=3,
                        help='Number of classes (default 3)')
    parser.add_argument('--img_root',  default='',
                        help='Image root (legacy format only)')
    parser.add_argument('--data_root', default='',
                        help='Prediction root (legacy format only)')
    parser.add_argument('--out', default=os.path.join(_HERE, 'output',
                                                       'viz_augmentation.png'),
                        help='Output path for the figure')
    args = parser.parse_args()

    df_path = os.path.realpath(args.df)
    if not os.path.exists(df_path):
        print(f"[ERROR] Dataframe not found: {df_path}")
        sys.exit(1)

    df = pd.read_csv(df_path)
    print(f"Dataframe loaded: {len(df):,} rows from {df_path}")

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
