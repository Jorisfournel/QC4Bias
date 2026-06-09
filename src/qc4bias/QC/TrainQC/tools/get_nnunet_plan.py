"""
Reproduit la logique de planification nnU-Net v2 (2D) pour le modèle QC,
sans aucune conversion du dataset ACDC.

Étapes :
  1. Lire le pixel spacing in-plane médian depuis les niftis 3D ACDC.
  2. Appliquer directement la logique de planification 2D de nnunetv2
     (get_pool_and_conv_props + estimation VRAM) sur des ROI 128×128.
  3. Afficher les paramètres d'architecture recommandés.

Usage :
    python get_nnunet_plan.py
    python get_nnunet_plan.py --df_dataset /path/to/df_dataset.csv
                              --roi_size   128
                              --n_classes  5
                              --n_channels 3
                              --vram_gb    8.0

Pré-requis :
    pip install -e ".[nnunet]"    # nnunetv2 + dynamic-network-architectures
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

# Importer directement les briques de planification nnunetv2
from nnunetv2.experiment_planning.experiment_planners.network_topology import get_pool_and_conv_props
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from dynamic_network_architectures.building_blocks.helper import (
    convert_dim_to_conv_op, get_matching_instancenorm
)
import torch


# ── Constantes nnunetv2 (valeurs par défaut du ExperimentPlanner) ─────────────

NNUNET_BASE_FEATURES        = 32
NNUNET_MAX_FEATURES_2D      = 512
NNUNET_FEATUREMAP_MIN_EDGE  = 4       # taille minimale de feature map en bottleneck
NNUNET_REFERENCE_VAL_2D     = 85_000_000
NNUNET_REFERENCE_BS_2D      = 12
NNUNET_REFERENCE_GB         = 8.0
NNUNET_MIN_BATCH_SIZE       = 2
NNUNET_MAX_DATASET_COVERED  = 0.05   # max 5% du dataset par batch

BLOCKS_PER_STAGE_ENC = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
BLOCKS_PER_STAGE_DEC = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)

_THIS_DIR   = Path(__file__).parent
_DF_DEFAULT = str(_THIS_DIR / '..' / '..' / 'Test_Dataset_Final' / 'df_dataset.csv')


# ── 1. Lecture du pixel spacing médian depuis les niftis ACDC ─────────────────

def get_acdc_spacing(df_dataset_path: str, ds_origin: str = 'ACDC',
                     n_samples: int = 20) -> tuple[float, float]:
    """
    Retourne (spacing_x, spacing_y) médian en mm (in-plane) sur un échantillon.
    """
    df = pd.read_csv(df_dataset_path)
    df_src = df[df['DS_Origin'] == ds_origin].dropna(subset=['Path_Image_Origin'])
    if len(df_src) == 0:
        raise ValueError(f"Aucun volume {ds_origin} dans {df_dataset_path}")

    sample = df_src.sample(min(n_samples, len(df_src)), random_state=42)
    spacings = []
    for _, row in sample.iterrows():
        path = row['Path_Image_Origin']
        if not os.path.exists(path):
            continue
        zooms = nib.load(path).header.get_zooms()   # (x, y, z)
        spacings.append((float(zooms[0]), float(zooms[1])))

    if not spacings:
        raise FileNotFoundError(
            f"Aucun nifti accessible. Premier chemin tenté : "
            f"{df_src['Path_Image_Origin'].iloc[0]}"
        )

    arr = np.array(spacings)
    med = tuple(np.median(arr, axis=0).tolist())
    print(f"[plan] Spacing médian in-plane ({len(spacings)} volumes {ds_origin}) : "
          f"{med[0]:.4f} × {med[1]:.4f} mm")
    return med


# ── 2. Calcul de la topologie réseau (logique nnunetv2) ──────────────────────

def compute_network_plan(
    spacing_xy: tuple[float, float],
    roi_size: int      = 128,
    n_channels: int    = 3,
    n_classes: int     = 5,
    vram_gb: float     = 8.0,
    n_voxels_dataset: int | None = None,
) -> dict:
    """
    Reproduit get_plans_for_configuration() de nnunetv2 pour une config 2D.

    Parameters
    ----------
    spacing_xy        : (sx, sy) pixel spacing en mm
    roi_size          : taille de l'image carrée (128 pour nos ROI)
    n_channels        : canaux d'entrée (3 pour RGB/tricanal)
    n_classes         : classes de segmentation (5 pour BG+Myo+Tra+Cav+MP)
    vram_gb           : VRAM cible en GB
    n_voxels_dataset  : nb total de voxels dans le dataset (pour cap batch size)

    Returns
    -------
    dict avec tous les paramètres d'architecture et d'entraînement
    """
    spacing     = list(spacing_xy)
    patch_size  = [roi_size, roi_size]
    median_shape = [roi_size, roi_size]

    # ── Topologie : strides, kernel sizes, nombre de stages ──────────────────
    (num_pool_per_axis,
     pool_op_kernel_sizes,
     conv_kernel_sizes,
     patch_size,
     shape_must_be_divisible_by) = get_pool_and_conv_props(
        spacing, patch_size,
        min_feature_map_size=NNUNET_FEATUREMAP_MIN_EDGE,
        max_numpool=999999
    )
    num_stages = len(pool_op_kernel_sizes)

    # ── Features par stage ────────────────────────────────────────────────────
    features_per_stage = tuple([
        min(NNUNET_MAX_FEATURES_2D, NNUNET_BASE_FEATURES * 2 ** i)
        for i in range(num_stages)
    ])

    # ── Opérateurs 2D ─────────────────────────────────────────────────────────
    unet_conv_op = convert_dim_to_conv_op(2)      # torch.nn.Conv2d
    norm_op      = get_matching_instancenorm(unet_conv_op)

    arch_kwargs = {
        'n_stages':              num_stages,
        'features_per_stage':    features_per_stage,
        'conv_op':               unet_conv_op.__module__ + '.' + unet_conv_op.__name__,
        'kernel_sizes':          conv_kernel_sizes,
        'strides':               pool_op_kernel_sizes,
        'n_conv_per_stage':      BLOCKS_PER_STAGE_ENC[:num_stages],
        'n_conv_per_stage_decoder': BLOCKS_PER_STAGE_DEC[:num_stages - 1],
        'conv_bias':             True,
        'norm_op':               norm_op.__module__ + '.' + norm_op.__name__,
        'norm_op_kwargs':        {'eps': 1e-5, 'affine': True},
        'dropout_op':            None,
        'dropout_op_kwargs':     None,
        'nonlin':                'torch.nn.LeakyReLU',
        'nonlin_kwargs':         {'inplace': True},
    }

    # ── Estimation VRAM et calcul du batch size ───────────────────────────────
    a = torch.get_num_threads()
    torch.set_num_threads(1)
    net = PlainConvUNet(
        input_channels=n_channels,
        n_stages=num_stages,
        features_per_stage=features_per_stage,
        conv_op=unet_conv_op,
        kernel_sizes=conv_kernel_sizes,
        strides=pool_op_kernel_sizes,
        n_conv_per_stage=BLOCKS_PER_STAGE_ENC[:num_stages],
        num_classes=n_classes,
        n_conv_per_stage_decoder=BLOCKS_PER_STAGE_DEC[:num_stages - 1],
        conv_bias=True,
        norm_op=norm_op,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={'inplace': True},
    )
    vram_estimate = net.compute_conv_feature_map_size(tuple(patch_size))
    torch.set_num_threads(a)

    reference = NNUNET_REFERENCE_VAL_2D * (vram_gb / NNUNET_REFERENCE_GB)
    batch_size = round((reference / vram_estimate) * NNUNET_REFERENCE_BS_2D)

    if n_voxels_dataset is not None:
        bs_5pct = round(n_voxels_dataset * NNUNET_MAX_DATASET_COVERED
                        / np.prod(patch_size, dtype=np.float64))
        batch_size = max(min(batch_size, bs_5pct), NNUNET_MIN_BATCH_SIZE)
    else:
        batch_size = max(batch_size, NNUNET_MIN_BATCH_SIZE)

    return {
        'patch_size':             list(patch_size),
        'batch_size':             batch_size,
        'spacing':                list(spacing_xy),
        'num_stages':             num_stages,
        'num_pool_per_axis':      list(num_pool_per_axis),
        'features_per_stage':     list(features_per_stage),
        'conv_kernel_sizes':      [list(k) for k in conv_kernel_sizes],
        'pool_op_kernel_sizes':   [list(k) for k in pool_op_kernel_sizes],
        'n_conv_per_stage_enc':   list(BLOCKS_PER_STAGE_ENC[:num_stages]),
        'n_conv_per_stage_dec':   list(BLOCKS_PER_STAGE_DEC[:num_stages - 1]),
        'vram_estimate_MB':       round(vram_estimate / 1e6, 1),
        'n_channels':             n_channels,
        'n_classes':              n_classes,
        'vram_target_gb':         vram_gb,
        'arch_kwargs':            arch_kwargs,
    }


# ── 3. Affichage ──────────────────────────────────────────────────────────────

def print_plan(plan: dict) -> None:
    w = 65
    print("\n" + "═" * w)
    print("  Architecture recommandée par nnU-Net v2 (2D) pour le modèle QC")
    print("═" * w)
    print(f"  Données               : {plan['n_channels']} canaux → {plan['n_classes']} classes")
    print(f"  Pixel spacing (mm)    : {plan['spacing'][0]:.4f} × {plan['spacing'][1]:.4f}")
    print(f"  Patch size            : {plan['patch_size']}")
    print(f"  Batch size suggéré    : {plan['batch_size']}")
    print(f"  Nombre de stages      : {plan['num_stages']}")
    print(f"  Pools par axe         : {plan['num_pool_per_axis']}")
    print(f"  Features par stage    : {plan['features_per_stage']}")
    print(f"  Conv kernels (enc)    : {plan['conv_kernel_sizes']}")
    print(f"  Pool strides          : {plan['pool_op_kernel_sizes']}")
    print(f"  Blocs conv/stage enc  : {plan['n_conv_per_stage_enc']}")
    print(f"  Blocs conv/stage dec  : {plan['n_conv_per_stage_dec']}")
    print(f"  Estimation VRAM (MB)  : {plan['vram_estimate_MB']:.0f}  "
          f"(pour batch_size=1, cible={plan['vram_target_gb']} GB)")
    print("═" * w + "\n")


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Planification nnU-Net v2 pour le modèle QC (sans conversion dataset).'
    )
    parser.add_argument('--df_dataset', default=_DF_DEFAULT,
                        help='Chemin vers df_dataset.csv (pour lire le spacing ACDC)')
    parser.add_argument('--ds_origin',  default='ACDC',
                        help='Source à utiliser pour le spacing (défaut: ACDC)')
    parser.add_argument('--n_samples',  type=int,   default=20,
                        help='Nombre de niftis pour estimer le spacing')
    parser.add_argument('--roi_size',   type=int,   default=128,
                        help='Taille des ROI 2D (défaut: 128)')
    parser.add_argument('--n_classes',  type=int,   default=5,
                        help='Nombre de classes (défaut: 5)')
    parser.add_argument('--n_channels', type=int,   default=3,
                        help='Nombre de canaux d\'entrée (défaut: 3)')
    parser.add_argument('--vram_gb',    type=float, default=8.0,
                        help='VRAM cible en GB (défaut: 8.0)')
    parser.add_argument('--out_json',   default=None,
                        help='Chemin JSON de sortie (optionnel)')
    args = parser.parse_args()

    # 1. Pixel spacing ACDC
    spacing = get_acdc_spacing(args.df_dataset, args.ds_origin, args.n_samples)

    # 2. Plan
    plan = compute_network_plan(
        spacing_xy=spacing,
        roi_size=args.roi_size,
        n_channels=args.n_channels,
        n_classes=args.n_classes,
        vram_gb=args.vram_gb,
    )

    # 3. Affichage
    print_plan(plan)

    # 4. Export optionnel
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump(plan, f, indent=2)
        print(f"  Plan sauvegardé : {args.out_json}")


if __name__ == '__main__':
    main()
