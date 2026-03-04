"""
Orchestrateur principal : génère la base de données QC pour toutes les architectures.

Usage :
    python run_all.py [--archs unet_resnet34 segformer_mit_b0 ...]
                      [--ds_origin ACDC M&M]
                      [--groups Healthy HCM]
                      [--n_masks 100000]
                      [--output_dir ./output]
                      [--resume]

Options :
    --archs       : liste d'identifiants "arch_encoder" à lancer (défaut : tous dans config.py)
    --ds_origin   : filtrer par dataset d'origine
    --groups      : filtrer par groupe pathologique
    --n_masks     : nombre de masques cible par architecture
    --output_dir  : répertoire de sortie
    --resume      : reprendre les architectures déjà partiellement générées
                    (les architectures avec un df CSV existant et équilibré sont ignorées)

À la fin, un dataframe global est sauvegardé dans output/df_global.csv.
"""

import os
import sys
import argparse
import importlib

import pandas as pd

# Permettre l'import des modules locaux
sys.path.insert(0, os.path.dirname(__file__))

import config as cfg
from dataset import build_file_list
from generate_per_arch import generate_for_arch
from build_final_dataframe import build_global_df


# ── Parsing des arguments ─────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Génération de la base de données QC multi-architectures.'
    )
    parser.add_argument(
        '--archs', nargs='+', default=None,
        help='Architectures à lancer (format "arch_encoder"). Ex: unet_resnet34 segformer_mit_b0'
    )
    parser.add_argument(
        '--ds_origin', nargs='+', default=None,
        help='Filtrer par DS_Origin. Ex: ACDC M&M'
    )
    parser.add_argument(
        '--groups', nargs='+', default=None,
        help='Filtrer par Pathological_Group. Ex: Healthy HCM'
    )
    parser.add_argument(
        '--n_masks', type=int, default=None,
        help=f'Nombre de masques cibles par architecture (défaut: {cfg.N_TARGET_MASKS_PER_ARCH})'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help=f'Dossier de sortie (défaut: {cfg.OUTPUT_DIR})'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Ignorer les architectures dont l\'histogramme est déjà équilibré.'
    )
    return parser.parse_args()


# ── Sélection des architectures ───────────────────────────────────────────────

def filter_archs(requested: list[str] | None) -> list[tuple]:
    """
    Retourne la liste de (arch, encoder, weights) à lancer,
    filtrée par les identifiants demandés.
    """
    all_archs = cfg.ARCHITECTURES_TO_RUN
    if requested is None:
        return all_archs

    requested_set = set(requested)
    filtered = []
    for arch, encoder, weights in all_archs:
        if f"{arch}_{encoder}" in requested_set:
            filtered.append((arch, encoder, weights))

    missing = requested_set - {f"{a}_{e}" for a, e, _ in filtered}
    if missing:
        print(f"[run_all] AVERTISSEMENT : architectures non trouvées dans config.py : {missing}")

    return filtered


# ── Vérification si une architecture est déjà terminée ───────────────────────

def is_already_done(arch: str, encoder: str, output_dir: str) -> bool:
    """
    Retourne True si le CSV de l'architecture existe ET que l'histogramme
    JSON indique qu'il est équilibré.
    """
    model_id  = f"{arch}_{encoder}"
    hist_path = os.path.join(output_dir, 'histograms', f'hist_{model_id}.json')
    df_path   = os.path.join(output_dir, 'dataframes', f'df_{model_id}.csv')

    if not os.path.exists(hist_path) or not os.path.exists(df_path):
        return False

    from histogram_tracker import HistogramTracker
    tracker = HistogramTracker.load(hist_path)
    return tracker.is_balanced()


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Surcharger config si arguments CLI ──────────────────────────────────
    output_dir = args.output_dir or cfg.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filter_ds_origin   = args.ds_origin or cfg.FILTER_DS_ORIGIN
    filter_groups      = args.groups    or cfg.FILTER_PATHOLOGICAL_GROUP

    if args.n_masks is not None:
        cfg.N_TARGET_MASKS_PER_ARCH = args.n_masks

    # ── Charger la liste des fichiers ───────────────────────────────────────
    print("[run_all] Chargement de la liste des fichiers …")
    records = build_file_list(
        dataset_root=cfg.DATASET_ROOT,
        df_dataset_path=cfg.DF_DATASET_PATH,
        filter_ds_origin=filter_ds_origin,
        filter_pathological_group=filter_groups,
    )
    print(f"[run_all] {len(records):,} slices disponibles.\n")

    if len(records) == 0:
        print("[run_all] ERREUR : aucune slice trouvée. Vérifier les chemins dans config.py.")
        sys.exit(1)

    # ── Sélectionner les architectures ──────────────────────────────────────
    archs_to_run = filter_archs(args.archs)
    print(f"[run_all] {len(archs_to_run)} architecture(s) à lancer :")
    for arch, encoder, weights in archs_to_run:
        status = ''
        if args.resume and is_already_done(arch, encoder, output_dir):
            status = ' [DÉJÀ FAIT – ignoré]'
        print(f"  • {arch} / {encoder} / {weights}{status}")
    print()

    # ── Boucle principale ───────────────────────────────────────────────────
    all_dfs = []
    failed  = []

    for arch, encoder, weights in archs_to_run:
        model_id = f"{arch}_{encoder}"

        if args.resume and is_already_done(arch, encoder, output_dir):
            # Charger le df existant pour la fusion finale
            df_path = os.path.join(output_dir, 'dataframes', f'df_{model_id}.csv')
            if os.path.exists(df_path):
                all_dfs.append(pd.read_csv(df_path))
            continue

        print(f"\n{'═'*70}")
        print(f"[run_all] ► {model_id}")
        print(f"{'═'*70}\n")

        try:
            df_arch = generate_for_arch(
                arch=arch,
                encoder_name=encoder,
                encoder_weights=weights,
                records=records,
                output_dir=output_dir,
                cfg=cfg,
            )
            all_dfs.append(df_arch)

        except Exception as e:
            import traceback
            print(f"\n[run_all] ERREUR pour {model_id} :")
            traceback.print_exc()
            failed.append(model_id)

    # ── Dataframe global ────────────────────────────────────────────────────
    if all_dfs:
        print(f"\n[run_all] Construction du dataframe global …")
        df_global = build_global_df(
            all_dfs,
            n_bins=cfg.N_BINS,
            primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
            old_dataset_path=cfg.OLD_QC_DATASET_PATH,
        )
        global_path = os.path.join(output_dir, 'df_global.csv')
        df_global.to_csv(global_path, index=False)
        print(f"[run_all] Dataframe global : {global_path}  ({len(df_global):,} lignes)")
    else:
        print("[run_all] Aucun dataframe généré.")

    if failed:
        print(f"\n[run_all] ARCHITECTURES EN ECHEC : {failed}")

    print("\n[run_all] Terminé.")


if __name__ == '__main__':
    main()
