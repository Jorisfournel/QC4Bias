"""
Generate variable-quality masks for ONE given architecture.

Strategy:
------------------------------------------------------------------------------
Phase 1 -- Maximum variance (variable target DSC)
    The model is randomly initialized.
    It is trained with DiceLossTarget(target=t) where t is decided adaptively.
    - Epochs 0..DENSE_SAMPLING_EPOCHS: save every N_DENSE_INTERVAL epochs
      (unconverged model -> very variable DSC, covers the full range).
    - Then: save every N_SPARSE_INTERVAL epochs.
    Repeat with different targets (from HistogramTracker) until sufficient
    filling or exhaustion of MAX_TARGET_PHASES phases.

Phase 2 -- High quality (WeightedBceDiceLoss)
    Re-training from Phase 1 final weights.
    Goal: fill high bins (DSC > 0.7).
    Save every N_HIGH_INTERVAL epochs.

After each prediction batch:
    -> Compute 2D metrics
    -> Update HistogramTracker
    -> Update architecture CSV dataframe
    -> Save prediction PNGs
    -> Check stopping criterion
------------------------------------------------------------------------------

Usage (called by run_all.py):
    generate_for_arch(arch, encoder_name, encoder_weights, records, df_meta,
                      output_dir, cfg)
"""

import os
import sys
import time
import numpy as np
import cv2
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add parent folder to path to import from QC4Bias
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'QC4Bias', 'src')))

from losses import DiceLossTarget, WeightedBceDiceLoss, dice_metric
from dataset import SegDataset, build_dataloader
from metrics import infer_and_compute_metrics, compute_metrics_3d
from histogram_tracker import HistogramTracker


# -- Sampling constants --------------------------------------------------------

N_DENSE_INTERVAL  = 2   # save every 2 epochs in dense phase
N_SPARSE_INTERVAL = 8   # save every 8 epochs in sparse phase
N_HIGH_INTERVAL   = 10  # save every 10 epochs in high quality phase


# -- SMP model loading ---------------------------------------------------------

def _build_model(arch: str, encoder_name: str, encoder_weights: str,
                 n_classes: int, in_channels: int) -> nn.Module:
    """Instantiate a fresh SMP model."""
    from qc4bias.segmentation.models.pytorch_models import get_seg_model_pytorch
    return get_seg_model_pytorch(
        arch=arch,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        n_classes=n_classes,
    )


# -- Saving a prediction batch and updating the DF ----------------------------

def _save_batch_and_update_df(
    model: nn.Module,
    records: list[dict],
    device,
    batch_dir: str,
    arch: str,
    encoder_name: str,
    epoch: int,
    target_dsc: float,
    phase: str,
    n_classes: int,
    tracker: HistogramTracker,
    df_arch: pd.DataFrame,
    df_minimal: pd.DataFrame,
    primary_class: int,
    batch_size: int = 32,
    only_new_bins: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    1. Run inference on all records.
    2. Per-image tracking: detect new (image, bin) pairs.
    3. Save prediction PNGs (all, or only the new ones).
    4. Update the HistogramTracker with saved masks.
    5. Return updated (df_arch, df_minimal).

    Parameters
    ----------
    df_minimal : pd.DataFrame
        DF containing one entry per unique (image, bin) -- the balanced minimal DF.
    only_new_bins : bool
        If True, only save (PNG + df_arch) masks whose bin is new for that image.
        Avoids (image, bin) duplicates in df_arch.
        If False, save everything but only feed df_minimal with new pairs.

    Returns
    -------
    Updated (df_arch, df_minimal)
    """
    os.makedirs(batch_dir, exist_ok=True)

    # Inference + metrics
    results = infer_and_compute_metrics(
        model, records, device, n_classes=n_classes, batch_size=batch_size
    )

    # -- Pre-compute DSC values and image paths --------------------------------
    image_paths_all = [res['image_path'] for res in results]
    dsc_primary_all = [res.get(f'dc_class{primary_class}', 0.0) for res in results]

    # Multi-class DSC extraction for all tracked classes
    tracked_classes = tracker.tracked_classes

    # Per-image check: which (image, bin) pairs are new?
    is_new = tracker.check_and_register_image_bins(image_paths_all, dsc_primary_all)

    # -- Compute 3D (volumetric) metrics per patient ---------------------------
    # Group results by patient, stack slices, compute volumetric DSC/MVSF.
    patient_3d: dict[str, dict] = {}
    patient_slices: dict[str, list] = {}
    for res in results:
        pid = res.get('Patient_Name', '')
        if pid not in patient_slices:
            patient_slices[pid] = []
        patient_slices[pid].append(res)

    for pid, slices in patient_slices.items():
        preds_3d = [s['pred_array'] for s in slices]
        gts_3d   = []
        for s in slices:
            gt = cv2.imread(s['gt_path'], cv2.IMREAD_GRAYSCALE)
            if gt is None:
                gt = np.zeros_like(preds_3d[0], dtype=np.uint8)
            gts_3d.append(np.clip(gt, 0, n_classes - 1).astype(np.uint8))
        m3d = compute_metrics_3d(preds_3d, gts_3d, n_classes=n_classes)
        patient_3d[pid] = m3d

    # -- Selective saving + DF row construction --------------------------------
    rows_arch    = []
    rows_minimal = []
    dsc_kept_per_class: dict[int, list[float]] = {cls: [] for cls in tracked_classes}

    for i, res in enumerate(results):
        pred = res.pop('pred_array')  # (H, W) uint8

        should_save = is_new[i] or not only_new_bins
        if not should_save:
            continue

        img_basename = os.path.basename(res['image_path'])
        pred_path    = os.path.join(batch_dir, img_basename)
        cv2.imwrite(pred_path, pred)

        row = {
            'arch':               arch,
            'encoder_name':       encoder_name,
            'model_id':           f"{arch}_{encoder_name}",
            'epoch':              epoch,
            'target_dsc':         round(target_dsc, 3),
            'phase':              phase,
            'image_path':         res['image_path'],
            'gt_path':            res['gt_path'],
            'pred_path':          pred_path,
            'Patient_Name':       res['Patient_Name'],
            'DS_Origin':          res['DS_Origin'],
            'Pathological_Group': res.get('Pathological_Group', ''),
            'ED_or_ES':           res.get('ED_or_ES', ''),
        }
        for c in range(n_classes):
            row[f'dc_class{c}']   = res.get(f'dc_class{c}', 0.0)
            row[f'mvsf_class{c}'] = res.get(f'mvsf_class{c}', 0.0)
        row['mean_dc'] = res.get('mean_dc', 0.0)

        # 3D metrics for this patient (same for every slice of the patient)
        pid = res.get('Patient_Name', '')
        m3d = patient_3d.get(pid, {})
        for c in range(n_classes):
            row[f'dc3d_class{c}']   = m3d.get(f'dc_class{c}', 0.0)
            row[f'mvsf3d_class{c}'] = m3d.get(f'mvsf_class{c}', 0.0)
        row['mean_dc3d'] = m3d.get('mean_dc', 0.0)

        rows_arch.append(row)
        for cls in tracked_classes:
            dsc_kept_per_class[cls].append(res.get(f'dc_class{cls}', 0.0))

        if is_new[i]:
            rows_minimal.append(row)

    # -- Update histogram (only with saved masks) -----------------------------
    tracker.update(dsc_kept_per_class)
    tracker.record_batch(
        epoch=epoch,
        phase=phase,
        target_dsc=target_dsc,
        n_new=len(dsc_kept_per_class[primary_class]),
    )

    # -- Update dataframes -----------------------------------------------------
    if rows_arch:
        df_arch    = pd.concat([df_arch,    pd.DataFrame(rows_arch)],    ignore_index=True)
    if rows_minimal:
        df_minimal = pd.concat([df_minimal, pd.DataFrame(rows_minimal)], ignore_index=True)

    return df_arch, df_minimal


# -- Training one epoch --------------------------------------------------------
from tqdm import tqdm

def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device,
    n_steps: int | None = None,
) -> float:
    """
    Train the model for one epoch.

    Parameters
    ----------
    n_steps : int | None
        If specified, limit the number of batches (useful for the initial dense
        phase where we don't want to spend too much time per epoch).

    Returns
    -------
    float -- average loss over the epoch
    """
    model.train()
    total_loss = 0.0
    count      = 0

    for batch_idx, (imgs, masks, _) in enumerate(tqdm(loader, desc="Training", total=n_steps)):#in enumerate(loader):
        if n_steps is not None and batch_idx >= n_steps:
            break

        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        count      += 1

    return total_loss / max(count, 1)


# -- Dataset splitting for Phase 1 --------------------------------------------

def _split_records(
    records: list[dict],
    split_key: str | None,
    train_values: list[str] | None,
) -> tuple[list[dict], list[dict]]:
    """
    Split records into two subsets based on a metadata criterion.

    Parameters
    ----------
    split_key    : dict key (e.g. 'Pathological_Group', 'DS_Origin')
    train_values : values included in group A (e.g. ['Healthy'])

    Returns
    -------
    (records_A, records_B)
        records_A -> matching train_values  (training Phase 1A)
        records_B -> everything else        (training Phase 1B)
    If split_key/train_values are None or if one group is empty:
        returns (records, []) -> no split, standard behavior.
    """
    if not split_key or not train_values:
        return records, []
    records_A = [r for r in records if r.get(split_key, '') in train_values]
    records_B = [r for r in records if r.get(split_key, '') not in train_values]
    if not records_A or not records_B:
        return records, []
    return records_A, records_B


def _run_phase1_subphase(
    sub_label: str,
    train_records: list[dict],
    infer_records: list[dict],
    arch: str,
    encoder_name: str,
    encoder_weights: str,
    device,
    pred_root: str,
    df_path: str,
    df_minimal_path: str,
    hist_path: str,
    fig_dir: str,
    model_id: str,
    tracker,
    df_arch: pd.DataFrame,
    df_minimal: pd.DataFrame,
    cfg,
    global_epoch: int,
    only_new_bins: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Execute a sub-phase of Phase 1:
    - Train a new model on train_records.
    - Save predictions on infer_records (unseen data -> realistic errors).

    Returns
    -------
    Updated (df_arch, df_minimal, global_epoch).
    """
    n_epochs = getattr(cfg, 'PHASE1_EPOCHS_PER_SUBPHASE', None) or cfg.N_EPOCHS_HIGH_QUALITY

    print(f"\n[{model_id}] -- Phase 1{sub_label}: "
          f"train={len(train_records):,} / inference={len(infer_records):,} --")
    print(f"           {tracker.summary()}")

    model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES, cfg.IN_CHANNELS)
    model = model.to(device)

    loader      = build_dataloader(
        train_records, batch_size=cfg.BATCH_SIZE,
        augment=True, n_classes=cfg.N_CLASSES, shuffle=True, num_workers=4
    )
    criterion   = WeightedBceDiceLoss(n_classes=cfg.N_CLASSES).to(device)
    optimizer   = optim.Adam(model.parameters(),
                             lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)

    total_steps = max(1, int(np.ceil(len(train_records) / cfg.BATCH_SIZE)))
    dense_steps = max(1, int(0.1 * total_steps))

    for local_epoch in range(n_epochs):
        is_dense = local_epoch < cfg.DENSE_SAMPLING_EPOCHS
        n_steps  = dense_steps if is_dense else None

        loss     = _train_one_epoch(model, loader, criterion, optimizer, device,
                                    n_steps=n_steps)
        interval = N_DENSE_INTERVAL if is_dense else N_HIGH_INTERVAL

        if local_epoch % interval == 0:
            batch_name = f"epoch{global_epoch:04d}_p1{sub_label.lower()}"
            batch_dir  = os.path.join(pred_root, batch_name)

            df_arch, df_minimal = _save_batch_and_update_df(
                model, infer_records, device, batch_dir,
                arch, encoder_name, global_epoch, 1.0,
                phase=f'high_{sub_label.lower()}',
                n_classes=cfg.N_CLASSES,
                tracker=tracker,
                df_arch=df_arch,
                df_minimal=df_minimal,
                primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                batch_size=cfg.BATCH_SIZE * 2,
                only_new_bins=only_new_bins,
            )

            df_arch.to_csv(df_path, index=False)
            df_minimal.to_csv(df_minimal_path, index=False)
            tracker.save(hist_path)
            fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_p1{sub_label.lower()}.png')
            tracker.plot_history(fig_path,
                                 title=f'{model_id} - epoch {global_epoch} [P1{sub_label}]')

            print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
            print(f"           DF  -> {df_path}  ({len(df_arch):,} rows)"
                  f"  Minimal={len(df_minimal):,}")

            if tracker.is_balanced():
                print(f"[{model_id}] Histogram balanced -> stopping Phase 1{sub_label}.")
                break

        global_epoch += 1

    del model
    if cfg.DEVICE == 'cuda':
        torch.cuda.empty_cache()

    return df_arch, df_minimal, global_epoch


# -- Main function -------------------------------------------------------------

def generate_for_arch(
    arch: str,
    encoder_name: str,
    encoder_weights: str,
    records: list[dict],
    output_dir: str,
    cfg,                  # config object (the imported config.py module)
    skip_phase1: bool = False,
) -> pd.DataFrame:
    """
    Generate variable-quality masks for one architecture.

    Parameters
    ----------
    arch, encoder_name, encoder_weights : str
        Architecture definition.
    records : list[dict]
        Image/GT pairs from build_file_list().
    output_dir : str
        Root output folder.
    cfg : module
        Imported config.py module.
    skip_phase1 : bool
        If True, skip Phase 1 and resume from Phase 2.
        Used with --resume to continue an interrupted generation at Phase 2.

    Returns
    -------
    pd.DataFrame
        Dataframe of all generated predictions, ready to be saved.
    """
    model_id         = f"{arch}_{encoder_name}"
    only_new_bins    = getattr(cfg, 'ONLY_NEW_BINS', False)

    pred_root        = os.path.join(output_dir, 'predictions', model_id)
    df_path          = os.path.join(output_dir, 'dataframes',  f'df_{model_id}.csv')
    df_minimal_path  = os.path.join(output_dir, 'dataframes',  f'df_{model_id}_minimal.csv')
    hist_path        = os.path.join(output_dir, 'histograms',   f'hist_{model_id}.json')
    fig_dir          = os.path.join(output_dir, 'figures',      model_id)

    os.makedirs(pred_root, exist_ok=True)
    os.makedirs(os.path.dirname(df_path), exist_ok=True)
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # -- Resume if applicable --------------------------------------------------
    if os.path.exists(df_path):
        print(f"[{model_id}] Resuming: loading existing dataframe.")
        df_arch = pd.read_csv(df_path)
    else:
        df_arch = pd.DataFrame()

    if os.path.exists(df_minimal_path):
        df_minimal = pd.read_csv(df_minimal_path)
    else:
        df_minimal = pd.DataFrame()

    if os.path.exists(hist_path):
        print(f"[{model_id}] Resuming: loading existing histogram.")
        tracker = HistogramTracker.load(hist_path, cfg.MIN_COUNT_PER_BIN)
    else:
        tracked_classes = getattr(cfg, 'TRACKED_CLASSES', [cfg.PRIMARY_CLASS_FOR_BALANCE])
        tracker = HistogramTracker(
            n_bins=cfg.N_BINS,
            min_count_per_bin=cfg.MIN_COUNT_PER_BIN,
            min_bin_coverage=cfg.MIN_BIN_COVERAGE,
            target_n_masks=cfg.N_TARGET_MASKS_PER_ARCH,
            primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
            tracked_classes=tracked_classes,
        )

    # -- Device ----------------------------------------------------------------
    device = torch.device(f'{cfg.DEVICE}:{cfg.GPU_ID}'
                          if cfg.DEVICE == 'cuda' else 'cpu')
    print(f"[{model_id}] Device: {device}")

    # -- Dataset / DataLoader (full, for Phase 2) ------------------------------
    train_loader = build_dataloader(
        records, batch_size=cfg.BATCH_SIZE,
        augment=True, n_classes=cfg.N_CLASSES, shuffle=True, num_workers=4
    )

    # -- Optional splitting for Phase 1 ---------------------------------------
    split_key    = getattr(cfg, 'PHASE1_SPLIT_KEY',     None)
    split_values = getattr(cfg, 'PHASE1A_TRAIN_VALUES', None)
    records_A, records_B = _split_records(records, split_key, split_values)

    global_epoch = 0

    # ==========================================================================
    # PHASE 1: WeightedBceDiceLoss from random initialization
    #   - Without split: train and inference on the full dataset (original behavior).
    #   - With split: two sub-phases with swapped train/inference to generate
    #     realistic errors (the model has not seen the inference group).
    # ==========================================================================
    if not skip_phase1:
        print(f"\n[{model_id}] == PHASE 1: High quality from random init ==")
        print(f"           {tracker.summary()}")

        if records_B:
            # -- Split mode: Phase 1A then 1B ----------------------------------
            for sub_label, train_recs, infer_recs in [
                ('A', records_A, records_B),
                ('B', records_B, records_A),
            ]:
                if tracker.is_balanced():
                    break
                df_arch, df_minimal, global_epoch = _run_phase1_subphase(
                    sub_label=sub_label,
                    train_records=train_recs,
                    infer_records=infer_recs,
                    arch=arch,
                    encoder_name=encoder_name,
                    encoder_weights=encoder_weights,
                    device=device,
                    pred_root=pred_root,
                    df_path=df_path,
                    df_minimal_path=df_minimal_path,
                    hist_path=hist_path,
                    fig_dir=fig_dir,
                    model_id=model_id,
                    tracker=tracker,
                    df_arch=df_arch,
                    df_minimal=df_minimal,
                    cfg=cfg,
                    global_epoch=global_epoch,
                    only_new_bins=only_new_bins,
                )

        else:
            # -- Standard mode: train AND inference on the full dataset ---------
            model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES, cfg.IN_CHANNELS)
            model = model.to(device)

            total_steps = max(1, int(np.ceil(len(records) / cfg.BATCH_SIZE)))
            dense_steps = max(1, int(0.1 * total_steps))

            criterion_hq = WeightedBceDiceLoss(n_classes=cfg.N_CLASSES).to(device)
            optimizer    = optim.Adam(model.parameters(),
                                      lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)

            for local_epoch in range(cfg.N_EPOCHS_HIGH_QUALITY):
                is_dense = local_epoch < cfg.DENSE_SAMPLING_EPOCHS
                n_steps  = dense_steps if is_dense else None

                loss     = _train_one_epoch(model, train_loader, criterion_hq,
                                            optimizer, device, n_steps=n_steps)
                interval = N_DENSE_INTERVAL if is_dense else N_HIGH_INTERVAL

                if local_epoch % interval == 0:
                    batch_name = f"epoch{global_epoch:04d}_hq"
                    batch_dir  = os.path.join(pred_root, batch_name)

                    df_arch, df_minimal = _save_batch_and_update_df(
                        model, records, device, batch_dir,
                        arch, encoder_name, global_epoch, 1.0,
                        phase='high',
                        n_classes=cfg.N_CLASSES,
                        tracker=tracker,
                        df_arch=df_arch,
                        df_minimal=df_minimal,
                        primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                        batch_size=cfg.BATCH_SIZE * 2,
                        only_new_bins=only_new_bins,
                    )

                    df_arch.to_csv(df_path, index=False)
                    df_minimal.to_csv(df_minimal_path, index=False)
                    tracker.save(hist_path)
                    fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_hq.png')
                    tracker.plot_history(fig_path,
                                         title=f'{model_id} - epoch {global_epoch} [hq]')

                    print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                    print(f"           DF  -> {df_path}  ({len(df_arch):,} rows)"
                          f"  Minimal={len(df_minimal):,}")

                    if tracker.is_balanced():
                        print(f"[{model_id}] Histogram balanced -> stopping Phase 1.")
                        break

                global_epoch += 1

            del model
            if cfg.DEVICE == 'cuda':
                torch.cuda.empty_cache()

    # ==========================================================================
    # PHASE 2: Adaptive targets from a fresh network
    # New model: Phase 1 served for exploration; Phase 2 must precisely target
    # empty bins with an unbiased network.
    # ==========================================================================
    print(f"\n[{model_id}] == PHASE 2: Adaptive targets (new network) ==")
    print(f"           {tracker.summary()}")

    # Fresh network (Phase 1 -- whatever its form -- already released its model;
    # we create a 3rd unbiased network here).
    if cfg.DEVICE == 'cuda':
        torch.cuda.empty_cache()
    model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES, cfg.IN_CHANNELS)
    model = model.to(device)

    # -- Blockage detection in Phase 2 -----------------------------------------
    # If the same target persists > MAX_PHASES_SAME_TARGET, add stochasticity
    max_same_target = getattr(cfg, 'MAX_PHASES_SAME_TARGET', 5)
    prev_target = None
    same_target_count = 0

    phase_idx = 0
    while not tracker.is_balanced():
        current_target = tracker.next_target_dsc()

        # -- Blockage detection: same target repeated --------------------------
        if current_target == prev_target:
            same_target_count += 1
            if same_target_count >= max_same_target:
                print(f"\n[WARNING] [{model_id}] BLOCKAGE DETECTED: target={current_target:.2f} repeated {same_target_count} phases")
                print(f"    Action: reinit weights + stochasticity")

                # Reinitialize model weights to explore differently
                model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES, cfg.IN_CHANNELS)
                model = model.to(device)
                same_target_count = 0  # Reset counter

                # Add stochasticity: random perturbation of the target
                stochastic_noise = np.random.uniform(-0.05, 0.05)  # +/-0.05
                current_target = float(np.clip(current_target + stochastic_noise, 0.05, 0.95))
                print(f"    New target = {current_target:.2f} (original + stochastic noise)")
        else:
            prev_target = current_target
            same_target_count = 1

        criterion_target = DiceLossTarget(
            target_dsc=current_target,
            n_classes=cfg.N_CLASSES,
        ).to(device)
        optimizer_adaptive = optim.Adam(model.parameters(),
                                        lr=cfg.LEARNING_RATE * 0.5,
                                        weight_decay=cfg.WEIGHT_DECAY)

        print(f"\n[{model_id}] Phase 2.{phase_idx + 1}  target_dsc={current_target:.2f}")
        print(f"           {tracker.summary()}")

        for local_epoch in range(cfg.EPOCHS_PER_ADAPTIVE_PHASE):
            loss = _train_one_epoch(model, train_loader, criterion_target,
                                    optimizer_adaptive, device)

            if local_epoch % N_SPARSE_INTERVAL == 0:
                batch_name = f"epoch{global_epoch:04d}_tgt{current_target:.2f}"
                batch_dir  = os.path.join(pred_root, batch_name)

                df_arch, df_minimal = _save_batch_and_update_df(
                    model, records, device, batch_dir,
                    arch, encoder_name, global_epoch, current_target,
                    phase='target',
                    n_classes=cfg.N_CLASSES,
                    tracker=tracker,
                    df_arch=df_arch,
                    df_minimal=df_minimal,
                    primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                    batch_size=cfg.BATCH_SIZE * 2,
                    only_new_bins=only_new_bins,
                )

                df_arch.to_csv(df_path, index=False)
                df_minimal.to_csv(df_minimal_path, index=False)
                tracker.save(hist_path)
                fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_tgt.png')
                tracker.plot_history(fig_path, title=f'{model_id} - epoch {global_epoch} [tgt={current_target:.2f}]')

                n_rows = len(df_arch)
                print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                print(f"           DF  -> {df_path}  ({n_rows:,} rows)  Minimal={len(df_minimal):,}")

                if tracker.is_balanced():
                    print(f"[{model_id}] Histogram balanced -> stopping Phase 2.")
                    break

                if tracker.target_bins_filled(current_target):
                    print(f"  Target bins for target={current_target:.2f} filled -> next target.")
                    break

            global_epoch += 1

        phase_idx += 1

    # ==========================================================================
    # PHASE 3 (optional): brute-force iteration over TARGET_DSC_SEQUENCE
    # Enabled via cfg.USE_TARGET_SEQUENCE = True
    # ==========================================================================
    if not tracker.is_balanced() and getattr(cfg, 'USE_TARGET_SEQUENCE', False):
        print(f"\n[{model_id}] == PHASE 3: Brute-force TARGET_DSC_SEQUENCE ==")
        print(f"           {tracker.summary()}")

        criterion_seq = DiceLossTarget(
            target_dsc=cfg.TARGET_DSC_SEQUENCE[0],
            n_classes=cfg.N_CLASSES,
        ).to(device)
        optimizer_seq = optim.Adam(model.parameters(),
                                   lr=cfg.LEARNING_RATE,
                                   weight_decay=cfg.WEIGHT_DECAY)

        for seq_idx, seq_target in enumerate(cfg.TARGET_DSC_SEQUENCE):
            if tracker.is_balanced():
                break

            criterion_seq.set_target(seq_target)
            print(f"\n[{model_id}] Phase 3.{seq_idx + 1}  target_dsc={seq_target:.2f}")
            print(f"           {tracker.summary()}")

            for local_epoch in range(cfg.EPOCHS_PER_TARGET):
                is_dense = (local_epoch < cfg.DENSE_SAMPLING_EPOCHS)
                n_steps  = dense_steps if is_dense else None

                loss = _train_one_epoch(model, train_loader, criterion_seq,
                                        optimizer_seq, device, n_steps=n_steps)

                interval = N_DENSE_INTERVAL if is_dense else N_SPARSE_INTERVAL
                if local_epoch % interval == 0:
                    batch_name = f"epoch{global_epoch:04d}_seq{seq_target:.2f}"
                    batch_dir  = os.path.join(pred_root, batch_name)

                    df_arch, df_minimal = _save_batch_and_update_df(
                        model, records, device, batch_dir,
                        arch, encoder_name, global_epoch, seq_target,
                        phase='sequence',
                        n_classes=cfg.N_CLASSES,
                        tracker=tracker,
                        df_arch=df_arch,
                        df_minimal=df_minimal,
                        primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                        batch_size=cfg.BATCH_SIZE * 2,
                        only_new_bins=only_new_bins,
                    )

                    df_arch.to_csv(df_path, index=False)
                    df_minimal.to_csv(df_minimal_path, index=False)
                    tracker.save(hist_path)
                    fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_seq.png')
                    tracker.plot_history(fig_path, title=f'{model_id} - epoch {global_epoch} [seq={seq_target:.2f}]')

                    n_rows = len(df_arch)
                    print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                    print(f"           DF  -> {df_path}  ({n_rows:,} rows)  Minimal={len(df_minimal):,}")

                    if tracker.is_balanced():
                        print(f"[{model_id}] Histogram balanced -> stopping Phase 3.")
                        break

                global_epoch += 1

    # ==========================================================================
    # Finalization
    # ==========================================================================
    df_arch.to_csv(df_path, index=False)
    df_minimal.to_csv(df_minimal_path, index=False)
    tracker.save(hist_path)

    # Final figure: complete history
    fig_final = os.path.join(fig_dir, 'hist_final.png')
    tracker.plot_history(fig_final, title=f'{model_id} - FINAL')

    # Simple final figure (for quick cross-architecture comparison)
    fig_simple = os.path.join(fig_dir, 'hist_final_simple.png')
    tracker.plot(fig_simple, title=f'{model_id} - FINAL')

    min_b, avg_b, n_i = tracker.per_image_stats()
    print(f"\n[{model_id}] Done. {tracker.summary()}")
    print(f"  Full DF            : {df_path}  ({len(df_arch):,} rows)")
    print(f"  Minimal DF         : {df_minimal_path}  ({len(df_minimal):,} rows)")
    print(f"  Coverage /image    : min={min_b} bins  avg={avg_b:.1f} bins  images={n_i:,}")
    print(f"  Histogram JSON     : {hist_path}")
    print(f"  History figure     : {fig_final}")
    print(f"  Simple figure      : {fig_simple}")

    return df_arch
