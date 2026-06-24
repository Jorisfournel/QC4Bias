"""
Main orchestrator: generate the QC database for all architectures.

Usage:
    python run_all.py [--archs unet_resnet34 segformer_mit_b0 ...]
                      [--ds_origin ACDC M&M]
                      [--groups Healthy HCM]
                      [--n_masks 100000]
                      [--output_dir ./output]
                      [--resume]

Options:
    --archs       : list of "arch_encoder" identifiers to run (default: all in config.py)
    --ds_origin   : filter by dataset origin
    --groups      : filter by pathological group
    --n_masks     : target number of masks per architecture
    --output_dir  : output directory
    --resume      : resume partially generated architectures
                    (architectures with an existing balanced CSV are skipped)

At the end, a global dataframe is saved in output/df_global.csv.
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

# Allow importing local modules
sys.path.insert(0, os.path.dirname(__file__))

import config as cfg
from dataset import build_file_list
from generate_per_arch import generate_for_arch
from build_final_dataframe import build_global_df
from histogram_tracker import HistogramTracker


# -- Argument parsing ----------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='QC multi-architecture dataset generation.'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Config module name to use instead of config.py '
             '(e.g. config_totalsegmentator). Must be in the same folder.'
    )
    parser.add_argument(
        '--archs', nargs='+', default=None,
        help='Architectures to run (format "arch_encoder"). E.g.: unet_resnet34 segformer_mit_b0'
    )
    parser.add_argument(
        '--ds_origin', nargs='+', default=None,
        help='Filter by DS_Origin. E.g.: ACDC M&M'
    )
    parser.add_argument(
        '--groups', nargs='+', default=None,
        help='Filter by Pathological_Group. E.g.: Healthy HCM'
    )
    parser.add_argument(
        '--n_masks', type=int, default=None,
        help=f'Target number of masks per architecture (default: {cfg.N_TARGET_MASKS_PER_ARCH})'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help=f'Output directory (default: {cfg.OUTPUT_DIR})'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Skip architectures whose histogram is already balanced.'
    )
    return parser.parse_args()


# -- Architecture selection ----------------------------------------------------

def filter_archs(requested: list[str] | None) -> list[tuple]:
    """
    Return the list of (arch, encoder, weights) to run,
    filtered by the requested identifiers.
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
        print(f"[run_all] WARNING: architectures not found in config.py: {missing}")

    return filtered


# -- Check if an architecture is already completed ----------------------------

def is_already_done(arch: str, encoder: str, output_dir: str, min_count: int = 0) -> bool:
    """
    Return True if the architecture CSV exists AND the histogram JSON
    indicates it is balanced.
    """
    model_id  = f"{arch}_{encoder}"
    hist_path = os.path.join(output_dir, 'histograms', f'hist_{model_id}.json')
    df_path   = os.path.join(output_dir, 'dataframes', f'df_{model_id}.csv')

    if not os.path.exists(hist_path) or not os.path.exists(df_path):
        return False

    from histogram_tracker import HistogramTracker
    tracker = HistogramTracker.load(hist_path, min_count)
    return tracker.is_balanced()


def should_skip_phase1(arch: str, encoder: str, output_dir: str) -> bool:
    """
    Return True if at least one Phase 2 batch has been generated.
    Used with --resume to resume directly at Phase 2.
    """
    model_id  = f"{arch}_{encoder}"
    hist_path = os.path.join(output_dir, 'histograms', f'hist_{model_id}.json')

    if not os.path.exists(hist_path):
        return False

    from histogram_tracker import HistogramTracker
    tracker = HistogramTracker.load(hist_path, cfg.MIN_COUNT_PER_BIN)

    # Check if at least one Phase 2 batch (phase='target') exists
    return any(entry['phase'] == 'target' for entry in tracker.history)


# -- Global progress visualization -------------------------------------------

def plot_global_progress(output_dir: str, archs_to_run: list[tuple]) -> None:
    """
    Generate a global progress figure aggregated over all processed
    architectures.

    Left panel : heatmap architectures x DSC bins.
    Right panel: aggregated histogram (sum of all counts).

    Saved to output_dir/figures/_global/global_progress_NNarchs.png.
    """
    fig_dir = os.path.join(output_dir, 'figures', '_global')
    os.makedirs(fig_dir, exist_ok=True)

    # Load available trackers (in the order of planned architectures)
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

    # Heatmap architectures x bins
    heatmap = np.array([t.counts for t in trackers_ordered], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(16, max(4, 0.45 * n_archs + 2)))
    fig.suptitle(
        f'Global progress -- {n_archs}/{len(archs_to_run)} arch(s) processed  |  '
        f'Global: {int(global_counts.sum()):,} masks, {n_filled_global}/{n_bins} bins >= {min_count:,}',
        fontsize=11, fontweight='bold'
    )

    # -- Panel 1: heatmap -----------------------------------------------------
    ax1 = axes[0]
    vmax = max(min_count * 2, int(heatmap.max()) or 1)
    im   = ax1.imshow(
        heatmap, aspect='auto', origin='upper',
        extent=[0, 1, n_archs, 0],
        cmap='YlOrRd', interpolation='nearest',
        vmin=0, vmax=vmax,
    )
    # Contour of filled bins (only if at least 2 architectures)
    if n_archs >= 2:
        filled_mask = (heatmap >= min_count).astype(float)
        ax1.contour(
            filled_mask,
            levels=[0.5],
            colors='green', linewidths=0.6,
            extent=[0, 1, n_archs, 0],
        )
    ax1.set_xlabel('DSC (primary class)')
    ax1.set_ylabel('Architecture')
    ax1.set_yticks(np.arange(n_archs) + 0.5)
    ax1.set_yticklabels(model_ids, fontsize=6)
    ax1.set_title('Coverage per architecture (green = bin filled)')
    plt.colorbar(im, ax=ax1, label='Nb masks', pad=0.02)

    # -- Panel 2: aggregated histogram ----------------------------------------
    ax2 = axes[1]
    colors = ['#5cb85c' if c >= min_count else '#d9534f' for c in global_counts]
    ax2.bar(centers, global_counts, width=1.0 / n_bins * 0.9,
            color=colors, edgecolor='white', linewidth=0.4)
    ax2.axhline(y=min_count, color='orange', linestyle='--', linewidth=1.5,
                label=f'threshold / arch = {min_count:,}')
    ax2.set_xlabel('DSC (primary class)')
    ax2.set_ylabel('Nb masks (all archs)')
    ax2.set_title('Aggregated global histogram')
    ax2.legend(fontsize=8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))

    fig.tight_layout()
    fig_path = os.path.join(fig_dir, f'global_progress_{n_archs:02d}archs.png')
    fig.savefig(fig_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[run_all] Global figure -> {fig_path}")


# -- Entry point ---------------------------------------------------------------

def main():
    args = parse_args()

    # -- Load config module (default: config.py) --------------------------------
    global cfg
    if args.config:
        cfg = importlib.import_module(args.config)
        print(f"[run_all] Using config: {args.config}")

    # -- Override config with CLI arguments ------------------------------------
    output_dir = args.output_dir or cfg.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filter_ds_origin   = args.ds_origin or cfg.FILTER_DS_ORIGIN
    filter_groups      = args.groups    or cfg.FILTER_PATHOLOGICAL_GROUP

    if args.n_masks is not None:
        cfg.N_TARGET_MASKS_PER_ARCH = args.n_masks

    # -- Load the file list ----------------------------------------------------
    print("[run_all] Loading the file list...")
    records = build_file_list(
        dataset_root=cfg.DATASET_ROOT,
        df_dataset_path=cfg.DF_DATASET_PATH,
        filter_ds_origin=filter_ds_origin,
        filter_pathological_group=filter_groups,
        TS=cfg.TS,
    )
    print(f"[run_all] {len(records):,} slices available.\n")

    if len(records) == 0:
        print("[run_all] ERROR: no slices found. Check paths in config.py.")
        sys.exit(1)

    # -- Select architectures --------------------------------------------------
    archs_to_run = filter_archs(args.archs)
    print(f"[run_all] {len(archs_to_run)} architecture(s) to run:")
    for arch, encoder, weights in archs_to_run:
        status = ''
        if args.resume and is_already_done(arch, encoder, output_dir, cfg.MIN_COUNT_PER_BIN):
            status = ' [ALREADY DONE - skipped]'
        elif args.resume and should_skip_phase1(arch, encoder, output_dir):
            status = ' [Resuming Phase 2]'
        print(f"  - {arch} / {encoder} / {weights}{status}")
    print()

    # -- Main loop -------------------------------------------------------------
    all_dfs = []
    failed  = []

    for arch, encoder, weights in archs_to_run:
        model_id = f"{arch}_{encoder}"
        print(cfg.MIN_COUNT_PER_BIN)
        if args.resume and is_already_done(arch, encoder, output_dir, cfg.MIN_COUNT_PER_BIN):
            # Load existing df for final merge
            df_path = os.path.join(output_dir, 'dataframes', f'df_{model_id}.csv')
            if os.path.exists(df_path):
                all_dfs.append(pd.read_csv(df_path))
            plot_global_progress(output_dir, archs_to_run)
            continue

        print(f"\n{'='*70}")
        print(f"[run_all] > {model_id}")
        print(f"{'='*70}\n")

        try:
            skip_phase1 = args.resume and should_skip_phase1(arch, encoder, output_dir)
            if skip_phase1:
                print(f"[run_all] > Resuming from Phase 2 (Phase 1 already completed)")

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
            print(f"\n[run_all] ERROR for {model_id}:")
            traceback.print_exc()
            failed.append(model_id)

    # -- Global dataframe ------------------------------------------------------
    if all_dfs:
        print(f"\n[run_all] Building the global dataframe...")
        df_global = build_global_df(
            all_dfs,
            n_bins=cfg.N_BINS,
            primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
            old_dataset_path=cfg.OLD_QC_DATASET_PATH,
        )
        global_path = os.path.join(output_dir, 'df_global.csv')
        df_global.to_csv(global_path, index=False)
        print(f"[run_all] Global dataframe: {global_path}  ({len(df_global):,} rows)")
    else:
        print("[run_all] No dataframe generated.")

    if failed:
        print(f"\n[run_all] FAILED ARCHITECTURES: {failed}")

    print("\n[run_all] Done.")


if __name__ == '__main__':
    main()
