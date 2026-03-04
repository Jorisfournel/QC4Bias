"""
Génération de masques de qualité variable pour UNE architecture donnée.

Stratégie :
──────────────────────────────────────────────────────────────────────────────
Phase 1 – Variance maximale (target DSC variable)
    Le modèle est initialisé aléatoirement.
    On l'entraîne avec DiceLossTarget(target=t) où t est décidé adaptativement.
    • Epochs 0..DENSE_SAMPLING_EPOCHS : sauvegarde toutes les N_DENSE_INTERVAL epochs
      (modèle non convergé → DSC très variable, couvre toute la plage).
    • Ensuite : sauvegarde toutes les N_SPARSE_INTERVAL epochs.
    On répète avec différents targets (issus du HistogramTracker) jusqu'à
    remplissage suffisant ou épuisement de MAX_TARGET_PHASES phases.

Phase 2 – Haute qualité (WeightedBceDiceLoss)
    Ré-entraînement à partir des poids finaux de la Phase 1.
    Objectif : remplir les bins hauts (DSC > 0.7).
    Sauvegarde toutes les N_HIGH_INTERVAL epochs.

Après chaque salve de prédictions :
    → Calcul des métriques 2D
    → Mise à jour du HistogramTracker
    → Mise à jour du dataframe CSV de l'architecture
    → Sauvegarde PNG des prédictions
    → Vérification du critère d'arrêt
──────────────────────────────────────────────────────────────────────────────

Usage (appelé par run_all.py) :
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

# Ajouter le dossier parent au path pour pouvoir importer depuis QC4Bias
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'QC4Bias', 'src')))

from losses import DiceLossTarget, WeightedBceDiceLoss, dice_metric
from dataset import SegDataset, build_dataloader
from metrics import infer_and_compute_metrics
from histogram_tracker import HistogramTracker


# ── Constantes de sampling ────────────────────────────────────────────────────

N_DENSE_INTERVAL  = 2   # sauvegarder toutes les 2 epochs en phase dense
N_SPARSE_INTERVAL = 8   # sauvegarder toutes les 8 epochs en phase sparse
N_HIGH_INTERVAL   = 10  # sauvegarder toutes les 10 epochs en phase haute qualité


# ── Chargement du modèle SMP ──────────────────────────────────────────────────

def _build_model(arch: str, encoder_name: str, encoder_weights: str,
                 n_classes: int) -> nn.Module:
    """Instancie un modèle SMP frais."""
    from qc4bias.segmentation.models.pytorch_models import get_seg_model_pytorch
    return get_seg_model_pytorch(
        arch=arch,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        n_classes=n_classes,
    )


# ── Sauvegarde d'une salve de prédictions ─────────────────────────────────────

def _save_salve_and_update_df(
    model: nn.Module,
    records: list[dict],
    device,
    salve_dir: str,
    arch: str,
    encoder_name: str,
    epoch: int,
    target_dsc: float,
    phase: str,
    n_classes: int,
    tracker: HistogramTracker,
    df_arch: pd.DataFrame,
    primary_class: int,
    batch_size: int = 32,
    count_for_balance: bool = True,
) -> pd.DataFrame:
    """
    1. Inférence sur tous les records.
    2. Sauvegarde des prédictions en PNG.
    3. Calcul des métriques 2D.
    4. Mise à jour du HistogramTracker.
    5. Retourne un DataFrame enrichi.

    Returns
    -------
    pd.DataFrame mis à jour (df_arch + nouvelles lignes)
    """
    os.makedirs(salve_dir, exist_ok=True)

    # Inférence + métriques
    results = infer_and_compute_metrics(
        model, records, device, n_classes=n_classes, batch_size=batch_size
    )

    new_rows = []
    dsc_primary = []

    for res in results:
        pred = res.pop('pred_array')  # (H, W) uint8

        # Nom du fichier de prédiction = même basename que l'image
        img_basename = os.path.basename(res['image_path'])
        pred_path    = os.path.join(salve_dir, img_basename)
        cv2.imwrite(pred_path, pred)

        # Construire la ligne du dataframe
        row = {
            'arch':              arch,
            'encoder_name':      encoder_name,
            'model_id':          f"{arch}_{encoder_name}",
            'epoch':             epoch,
            'target_dsc':        round(target_dsc, 3),
            'phase':             phase,
            'image_path':        res['image_path'],
            'gt_path':           res['gt_path'],
            'pred_path':         pred_path,
            'Patient_Name':      res['Patient_Name'],
            'DS_Origin':         res['DS_Origin'],
            'Pathological_Group': res.get('Pathological_Group', ''),
            'ED_or_ES':          res.get('ED_or_ES', ''),
        }
        # Métriques DSC et MVSF
        for c in range(n_classes):
            row[f'dc_class{c}']   = res.get(f'dc_class{c}', 0.0)
            row[f'mvsf_class{c}'] = res.get(f'mvsf_class{c}', 0.0)
        row['mean_dc'] = res.get('mean_dc', 0.0)

        new_rows.append(row)
        dsc_primary.append(res.get(f'dc_class{primary_class}', 0.0))

    # Mise à jour de l'histogramme + enregistrement historique
    tracker.update(dsc_primary, count_for_balance=count_for_balance)
    tracker.record_salve(
        epoch=epoch,
        phase=phase,
        target_dsc=target_dsc,
        n_new=len(dsc_primary),
    )

    # Ajout au dataframe
    df_new = pd.DataFrame(new_rows)
    df_arch = pd.concat([df_arch, df_new], ignore_index=True)

    return df_arch


# ── Entraînement d'une epoch ──────────────────────────────────────────────────

def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device,
    n_steps: int | None = None,
) -> float:
    """
    Entraîne le modèle pour une epoch.

    Parameters
    ----------
    n_steps : int | None
        Si précisé, limite le nombre de batches (utile pour la phase dense
        initiale où l'on ne veut pas dépenser trop de temps par epoch).

    Returns
    -------
    float — loss moyenne sur l'epoch
    """
    model.train()
    total_loss = 0.0
    count      = 0

    for batch_idx, (imgs, masks, _) in enumerate(loader):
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


# ── Fonction principale ───────────────────────────────────────────────────────

def generate_for_arch(
    arch: str,
    encoder_name: str,
    encoder_weights: str,
    records: list[dict],
    output_dir: str,
    cfg,                  # objet config (le module config.py importé)
) -> pd.DataFrame:
    """
    Génère des masques de qualité variable pour une architecture.

    Parameters
    ----------
    arch, encoder_name, encoder_weights : str
        Définition de l'architecture.
    records : list[dict]
        Couples image/GT issus de build_file_list().
    output_dir : str
        Dossier racine de sortie.
    cfg : module
        Module config.py importé.

    Returns
    -------
    pd.DataFrame
        Dataframe de toutes les prédictions générées, prêt à être sauvegardé.
    """
    model_id    = f"{arch}_{encoder_name}"
    pred_root   = os.path.join(output_dir, 'predictions', model_id)
    df_path     = os.path.join(output_dir, 'dataframes', f'df_{model_id}.csv')
    hist_path   = os.path.join(output_dir, 'histograms',  f'hist_{model_id}.json')
    fig_dir     = os.path.join(output_dir, 'figures',     model_id)

    os.makedirs(pred_root, exist_ok=True)
    os.makedirs(os.path.dirname(df_path), exist_ok=True)
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # ── Reprise éventuelle ────────────────────────────────────────────────
    if os.path.exists(df_path):
        print(f"[{model_id}] Reprise : chargement du dataframe existant.")
        df_arch = pd.read_csv(df_path)
    else:
        df_arch = pd.DataFrame()

    if os.path.exists(hist_path):
        print(f"[{model_id}] Reprise : chargement de l'histogramme existant.")
        tracker = HistogramTracker.load(hist_path)
    else:
        tracker = HistogramTracker(
            n_bins=cfg.N_BINS,
            min_count_per_bin=cfg.MIN_COUNT_PER_BIN,
            min_bin_coverage=cfg.MIN_BIN_COVERAGE,
            target_n_masks=cfg.N_TARGET_MASKS_PER_ARCH,
            primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
        )

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device(f'{cfg.DEVICE}:{cfg.GPU_ID}'
                          if cfg.DEVICE == 'cuda' else 'cpu')
    print(f"[{model_id}] Device : {device}")

    # ── Dataset / DataLoader ──────────────────────────────────────────────
    train_loader = build_dataloader(
        records, batch_size=cfg.BATCH_SIZE,
        augment=True, n_classes=cfg.N_CLASSES, shuffle=True, num_workers=4
    )

    # ── Initialisation du modèle ──────────────────────────────────────────
    print(f"[{model_id}] Construction du modèle …")
    model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES)
    model = model.to(device)

    # Vérification rapide
    total_steps = int(np.ceil(len(records) / cfg.BATCH_SIZE))
    dense_steps = max(1, int(0.1 * total_steps))   # 10 % du dataset en phase dense

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 : WeightedBceDiceLoss depuis initialisation aléatoire
    # Le modèle traverse naturellement DSC 0→1 ; l'échantillonnage dense
    # en début de training capture tout le spectre de qualité.
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n[{model_id}] ══ PHASE 1 : Haute qualité depuis init aléatoire ══")
    print(f"           {tracker.summary()}")

    criterion_hq = WeightedBceDiceLoss(n_classes=cfg.N_CLASSES).to(device)
    optimizer = optim.Adam(model.parameters(),
                           lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)

    global_epoch = 0

    for local_epoch in range(cfg.N_EPOCHS_HIGH_QUALITY):
        is_dense = (local_epoch < cfg.DENSE_SAMPLING_EPOCHS)
        n_steps  = dense_steps if is_dense else None

        loss = _train_one_epoch(model, train_loader, criterion_hq,
                                optimizer, device, n_steps=n_steps)

        interval = N_DENSE_INTERVAL if is_dense else N_HIGH_INTERVAL
        if local_epoch % interval == 0:
            salve_name = f"epoch{global_epoch:04d}_hq"
            salve_dir  = os.path.join(pred_root, salve_name)

            df_arch = _save_salve_and_update_df(
                model, records, device, salve_dir,
                arch, encoder_name, global_epoch, 1.0,
                phase='high',
                n_classes=cfg.N_CLASSES,
                tracker=tracker,
                df_arch=df_arch,
                primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                batch_size=cfg.BATCH_SIZE * 2,
                count_for_balance=False,
            )

            df_arch.to_csv(df_path, index=False)
            tracker.save(hist_path)
            fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_hq.png')
            tracker.plot_history(fig_path, title=f'{model_id} – epoch {global_epoch} [hq]')

            n_rows = len(df_arch)
            print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
            print(f"           DF  → {df_path}  ({n_rows:,} lignes)")

            if tracker.is_balanced():
                print(f"[{model_id}] Histogramme équilibré → arrêt Phase 1.")
                break

        global_epoch += 1

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2 : Targets adaptatifs (remplir les bins encore vides)
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n[{model_id}] ══ PHASE 2 : Targets adaptatifs ══")
    print(f"           {tracker.summary()}")

    for phase_idx in range(cfg.MAX_ADAPTIVE_PHASES):
        if tracker.is_balanced():
            print(f"[{model_id}] Histogramme équilibré → arrêt Phase 2.")
            break

        current_target = tracker.next_target_dsc()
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
                salve_name = f"epoch{global_epoch:04d}_tgt{current_target:.2f}"
                salve_dir  = os.path.join(pred_root, salve_name)

                df_arch = _save_salve_and_update_df(
                    model, records, device, salve_dir,
                    arch, encoder_name, global_epoch, current_target,
                    phase='target',
                    n_classes=cfg.N_CLASSES,
                    tracker=tracker,
                    df_arch=df_arch,
                    primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                    batch_size=cfg.BATCH_SIZE * 2,
                )

                df_arch.to_csv(df_path, index=False)
                tracker.save(hist_path)
                fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_tgt.png')
                tracker.plot_history(fig_path, title=f'{model_id} – epoch {global_epoch} [tgt={current_target:.2f}]')

                n_rows = len(df_arch)
                print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                print(f"           DF  → {df_path}  ({n_rows:,} lignes)")

                if tracker.is_balanced():
                    print(f"[{model_id}] Histogramme équilibré → arrêt Phase 2.")
                    break

                if tracker.target_bins_filled(current_target):
                    print(f"  Bins cibles pour target={current_target:.2f} remplis → prochain target.")
                    break

            global_epoch += 1

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 3 (optionnelle) : itération brute sur TARGET_DSC_SEQUENCE
    # Activée via cfg.USE_TARGET_SEQUENCE = True
    # ═══════════════════════════════════════════════════════════════════════
    if not tracker.is_balanced() and getattr(cfg, 'USE_TARGET_SEQUENCE', False):
        print(f"\n[{model_id}] ══ PHASE 3 : Itération brute TARGET_DSC_SEQUENCE ══")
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
                    salve_name = f"epoch{global_epoch:04d}_seq{seq_target:.2f}"
                    salve_dir  = os.path.join(pred_root, salve_name)

                    df_arch = _save_salve_and_update_df(
                        model, records, device, salve_dir,
                        arch, encoder_name, global_epoch, seq_target,
                        phase='sequence',
                        n_classes=cfg.N_CLASSES,
                        tracker=tracker,
                        df_arch=df_arch,
                        primary_class=cfg.PRIMARY_CLASS_FOR_BALANCE,
                        batch_size=cfg.BATCH_SIZE * 2,
                    )

                    df_arch.to_csv(df_path, index=False)
                    tracker.save(hist_path)
                    fig_path = os.path.join(fig_dir, f'hist_epoch{global_epoch:04d}_seq.png')
                    tracker.plot_history(fig_path, title=f'{model_id} – epoch {global_epoch} [seq={seq_target:.2f}]')

                    n_rows = len(df_arch)
                    print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                    print(f"           DF  → {df_path}  ({n_rows:,} lignes)")

                    if tracker.is_balanced():
                        print(f"[{model_id}] Histogramme équilibré → arrêt Phase 3.")
                        break

                global_epoch += 1

    # ═══════════════════════════════════════════════════════════════════════
    # Finalisation
    # ═══════════════════════════════════════════════════════════════════════
    df_arch.to_csv(df_path, index=False)
    tracker.save(hist_path)

    # Figure finale : historique complet
    fig_final = os.path.join(fig_dir, 'hist_final.png')
    tracker.plot_history(fig_final, title=f'{model_id} – FINAL')

    # Figure simple finale (pour comparaison rapide inter-architectures)
    fig_simple = os.path.join(fig_dir, 'hist_final_simple.png')
    tracker.plot(fig_simple, title=f'{model_id} – FINAL')

    print(f"\n[{model_id}] Terminé. {tracker.summary()}")
    print(f"  DF sauvegardé      : {df_path}  ({len(df_arch):,} lignes)")
    print(f"  Histogramme JSON   : {hist_path}")
    print(f"  Figure historique  : {fig_final}")
    print(f"  Figure simple      : {fig_simple}")

    return df_arch
