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

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Permettre l'import des modules locaux
sys.path.insert(0, os.path.dirname(__file__))

import config as cfg
from dataset import build_file_list
from generate_per_arch import generate_for_arch
from build_final_dataframe import build_global_df
from histogram_tracker import HistogramTracker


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


def should_skip_phase1(arch: str, encoder: str, output_dir: str) -> bool:
    """
    Retourne True si au moins une salve de Phase 2 a été générée.
    Utilisé avec --resume pour reprendre directement à Phase 2.
    """
    model_id  = f"{arch}_{encoder}"
    hist_path = os.path.join(output_dir, 'histograms', f'hist_{model_id}.json')

    if not os.path.exists(hist_path):
        return False

    from histogram_tracker import HistogramTracker
    tracker = HistogramTracker.load(hist_path)

    # Vérifier si au least une salve de Phase 2 (phase='target') existe
    return any(entry['phase'] == 'target' for entry in tracker.history)


# ── Visualisation globale de la progression ───────────────────────────────────

def plot_global_progress(output_dir: str, archs_to_run: list[tuple]) -> None:
    """
    Génère une figure de progression globale agrégée sur toutes les
    architectures déjà traitées.

    Panneau gauche : heatmap architectures × bins DSC.
    Panneau droit  : histogramme agrégé (somme de tous les counts).

    Sauvegardée dans output_dir/figures/_global/global_progress_NNarchs.png.
    """
    fig_dir = os.path.join(output_dir, 'figures', '_global')
    os.makedirs(fig_dir, exist_ok=True)

    # Charger les trackers disponibles (dans l'ordre des archs planifiées)
    trackers_ordered = []
    model_ids        = []
    for arch, encoder, _ in archs_to_run:
        model_id  = f"{arch}_{encoder}"
        hist_path = os.path.join(output_dir, 'histograms', f'hist_{model_id}.json')
        if os.path.exists(hist_path):
            trackers_ordered.append(HistogramTracker.load(hist_path))
            model_ids.append(model_id)

    if not trackers_ordered:
        return

    n_archs    = len(trackers_ordered)
    n_bins     = trackers_ordered[0].n_bins
    min_count  = trackers_ordered[0].min_count_per_bin
    bin_edges  = trackers_ordered[0].bin_edges
    centers    = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    global_counts  = sum(t.counts for t in trackers_ordered)
    n_filled_global = int((global_counts >= min_count).sum())

    # Heatmap arches × bins
    heatmap = np.array([t.counts for t in trackers_ordered], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(16, max(4, 0.45 * n_archs + 2)))
    fig.suptitle(
        f'Progression globale — {n_archs}/{len(archs_to_run)} arch(s) traitées  |  '
        f'Global : {int(global_counts.sum()):,} masques, {n_filled_global}/{n_bins} bins ≥ {min_count:,}',
        fontsize=11, fontweight='bold'
    )

    # ── Panneau 1 : heatmap ──────────────────────────────────────────────────
    ax1 = axes[0]
    vmax = max(min_count * 2, int(heatmap.max()) or 1)
    im   = ax1.imshow(
        heatmap, aspect='auto', origin='upper',
        extent=[0, 1, n_archs, 0],
        cmap='YlOrRd', interpolation='nearest',
        vmin=0, vmax=vmax,
    )
    # Ligne verticale au seuil min_count (normalisée sur l'axe couleur → pas applicable,
    # mais on peut marquer les bins remplis en ajoutant un contour)
    filled_mask = (heatmap >= min_count).astype(float)
    ax1.contour(
        filled_mask,
        levels=[0.5],
        colors='green', linewidths=0.6,
        extent=[0, 1, n_archs, 0],
    )
    ax1.set_xlabel('DSC (classe primaire)')
    ax1.set_ylabel('Architecture')
    ax1.set_yticks(np.arange(n_archs) + 0.5)
    ax1.set_yticklabels(model_ids, fontsize=6)
    ax1.set_title('Couverture par architecture (vert = bin rempli)')
    plt.colorbar(im, ax=ax1, label='Nb masques', pad=0.02)

    # ── Panneau 2 : histogramme agrégé ──────────────────────────────────────
    ax2 = axes[1]
    colors = ['#5cb85c' if c >= min_count else '#d9534f' for c in global_counts]
    ax2.bar(centers, global_counts, width=1.0 / n_bins * 0.9,
            color=colors, edgecolor='white', linewidth=0.4)
    ax2.axhline(y=min_count, color='orange', linestyle='--', linewidth=1.5,
                label=f'seuil / arch = {min_count:,}')
    ax2.set_xlabel('DSC (classe primaire)')
    ax2.set_ylabel('Nb masques (toutes archs)')
    ax2.set_title('Histogramme global agrégé')
    ax2.legend(fontsize=8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))

    fig.tight_layout()
    fig_path = os.path.join(fig_dir, f'global_progress_{n_archs:02d}archs.png')
    fig.savefig(fig_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[run_all] Figure globale → {fig_path}")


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
        elif args.resume and should_skip_phase1(arch, encoder, output_dir):
            status = ' [Reprise Phase 2]'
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
            plot_global_progress(output_dir, archs_to_run)
            continue

        print(f"\n{'═'*70}")
        print(f"[run_all] ► {model_id}")
        print(f"{'═'*70}\n")

        try:
            skip_phase1 = args.resume and should_skip_phase1(arch, encoder, output_dir)
            if skip_phase1:
                print(f"[run_all] ► Reprise à partir de Phase 2 (Phase 1 déjà complétée)")

            df_arch = generate_for_arch(
                arch=arch,
                encoder_name=encoder,
                encoder_weights=weights,
                records=records,
                output_dir=output_dir,
                cfg=cfg,
                skip_phase1=skip_phase1,
            )
            all_dfs.append(df_arch)
            plot_global_progress(output_dir, archs_to_run)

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
