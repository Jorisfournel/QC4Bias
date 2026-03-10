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
    df_minimal: pd.DataFrame,
    primary_class: int,
    batch_size: int = 32,
    only_new_bins: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    1. Inférence sur tous les records.
    2. Suivi par image : détecte les paires (image, bin) nouvelles.
    3. Sauvegarde des prédictions PNG (toutes, ou seulement les nouvelles).
    4. Mise à jour du HistogramTracker avec les masques sauvegardés.
    5. Retourne (df_arch, df_minimal) mis à jour.

    Parameters
    ----------
    df_minimal : pd.DataFrame
        DF contenant une entrée par (image, bin) unique — le DF équilibré minimal.
    only_new_bins : bool
        Si True, ne sauvegarde (PNG + df_arch) que les masques dont le bin est
        nouveau pour cette image. Évite les doublons (image, bin) dans df_arch.
        Si False, sauvegarde tout mais alimente df_minimal uniquement avec
        les paires nouvelles.

    Returns
    -------
    (df_arch, df_minimal) mis à jour
    """
    os.makedirs(salve_dir, exist_ok=True)

    # Inférence + métriques
    results = infer_and_compute_metrics(
        model, records, device, n_classes=n_classes, batch_size=batch_size
    )

    # ── Pré-calcul des DSC et chemins images ────────────────────────────────
    image_paths_all = [res['image_path'] for res in results]
    dsc_primary_all = [res.get(f'dc_class{primary_class}', 0.0) for res in results]

    # Vérification par image : quelles paires (image, bin) sont nouvelles ?
    is_new = tracker.check_and_register_image_bins(image_paths_all, dsc_primary_all)

    # ── Sauvegarde sélective + construction des lignes DF ──────────────────
    rows_arch    = []
    rows_minimal = []
    dsc_kept     = []   # DSC des masques effectivement sauvegardés

    for i, res in enumerate(results):
        pred = res.pop('pred_array')  # (H, W) uint8

        should_save = is_new[i] or not only_new_bins
        if not should_save:
            continue

        img_basename = os.path.basename(res['image_path'])
        pred_path    = os.path.join(salve_dir, img_basename)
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

        rows_arch.append(row)
        dsc_kept.append(dsc_primary_all[i])

        if is_new[i]:
            rows_minimal.append(row)

    # ── Mise à jour de l'histogramme (uniquement les masques sauvegardés) ──
    tracker.update(dsc_kept)
    tracker.record_salve(
        epoch=epoch,
        phase=phase,
        target_dsc=target_dsc,
        n_new=len(dsc_kept),
    )

    # ── Mise à jour des dataframes ─────────────────────────────────────────
    if rows_arch:
        df_arch    = pd.concat([df_arch,    pd.DataFrame(rows_arch)],    ignore_index=True)
    if rows_minimal:
        df_minimal = pd.concat([df_minimal, pd.DataFrame(rows_minimal)], ignore_index=True)

    return df_arch, df_minimal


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


# ── Découpage du dataset pour la Phase 1 ─────────────────────────────────────

def _split_records(
    records: list[dict],
    split_key: str | None,
    train_values: list[str] | None,
) -> tuple[list[dict], list[dict]]:
    """
    Divise records en deux sous-ensembles selon un critère de métadonnées.

    Parameters
    ----------
    split_key    : clé du dict (ex. 'Pathological_Group', 'DS_Origin')
    train_values : valeurs incluses dans le groupe A (ex. ['Healthy'])

    Returns
    -------
    (records_A, records_B)
        records_A → correspondant à train_values  (entraînement Phase 1A)
        records_B → tout le reste                 (entraînement Phase 1B)
    Si split_key/train_values sont None ou si l'un des groupes est vide :
        retourne (records, []) → pas de split, comportement standard.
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
    Exécute une sous-phase de la Phase 1 :
    - Entraîne un nouveau modèle sur train_records.
    - Sauvegarde les prédictions sur infer_records (données non vues → erreurs réalistes).

    Returns
    -------
    (df_arch, df_minimal, global_epoch) mis à jour.
    """
    n_epochs = getattr(cfg, 'PHASE1_EPOCHS_PER_SUBPHASE', None) or cfg.N_EPOCHS_HIGH_QUALITY

    print(f"\n[{model_id}] ── Phase 1{sub_label} : "
          f"train={len(train_records):,} / inférence={len(infer_records):,} ──")
    print(f"           {tracker.summary()}")

    model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES)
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
            salve_name = f"epoch{global_epoch:04d}_p1{sub_label.lower()}"
            salve_dir  = os.path.join(pred_root, salve_name)

            df_arch, df_minimal = _save_salve_and_update_df(
                model, infer_records, device, salve_dir,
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
                                 title=f'{model_id} – epoch {global_epoch} [P1{sub_label}]')

            print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
            print(f"           DF  → {df_path}  ({len(df_arch):,} lignes)"
                  f"  Minimal={len(df_minimal):,}")

            if tracker.is_balanced():
                print(f"[{model_id}] Histogramme équilibré → arrêt Phase 1{sub_label}.")
                break

        global_epoch += 1

    del model
    if cfg.DEVICE == 'cuda':
        torch.cuda.empty_cache()

    return df_arch, df_minimal, global_epoch


# ── Fonction principale ───────────────────────────────────────────────────────

def generate_for_arch(
    arch: str,
    encoder_name: str,
    encoder_weights: str,
    records: list[dict],
    output_dir: str,
    cfg,                  # objet config (le module config.py importé)
    skip_phase1: bool = False,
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
    skip_phase1 : bool
        Si True, saute la Phase 1 et reprend à partir de Phase 2.
        Utilisé avec --resume pour continuer une génération interrompue à Phase 2.

    Returns
    -------
    pd.DataFrame
        Dataframe de toutes les prédictions générées, prêt à être sauvegardé.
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

    # ── Reprise éventuelle ────────────────────────────────────────────────
    if os.path.exists(df_path):
        print(f"[{model_id}] Reprise : chargement du dataframe existant.")
        df_arch = pd.read_csv(df_path)
    else:
        df_arch = pd.DataFrame()

    if os.path.exists(df_minimal_path):
        df_minimal = pd.read_csv(df_minimal_path)
    else:
        df_minimal = pd.DataFrame()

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

    # ── Dataset / DataLoader (complet, pour Phase 2) ─────────────────────
    train_loader = build_dataloader(
        records, batch_size=cfg.BATCH_SIZE,
        augment=True, n_classes=cfg.N_CLASSES, shuffle=True, num_workers=4
    )

    # ── Découpage optionnel pour Phase 1 ──────────────────────────────────
    split_key    = getattr(cfg, 'PHASE1_SPLIT_KEY',     None)
    split_values = getattr(cfg, 'PHASE1A_TRAIN_VALUES', None)
    records_A, records_B = _split_records(records, split_key, split_values)

    global_epoch = 0

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 : WeightedBceDiceLoss depuis initialisation aléatoire
    #   • Sans split : train et inférence sur tout le dataset (comportement original).
    #   • Avec split : deux sous-phases avec train/inférence inversés pour générer
    #     des erreurs réalistes (le modèle n'a pas vu le groupe d'inférence).
    # ═══════════════════════════════════════════════════════════════════════
    if not skip_phase1:
        print(f"\n[{model_id}] ══ PHASE 1 : Haute qualité depuis init aléatoire ══")
        print(f"           {tracker.summary()}")

        if records_B:
            # ── Mode split : Phase 1A puis 1B ─────────────────────────────────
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
            # ── Mode standard : train ET inférence sur tout le dataset ────────
            model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES)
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
                    salve_name = f"epoch{global_epoch:04d}_hq"
                    salve_dir  = os.path.join(pred_root, salve_name)

                    df_arch, df_minimal = _save_salve_and_update_df(
                        model, records, device, salve_dir,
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
                                         title=f'{model_id} – epoch {global_epoch} [hq]')

                    print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                    print(f"           DF  → {df_path}  ({len(df_arch):,} lignes)"
                          f"  Minimal={len(df_minimal):,}")

                    if tracker.is_balanced():
                        print(f"[{model_id}] Histogramme équilibré → arrêt Phase 1.")
                        break

                global_epoch += 1

            del model
            if cfg.DEVICE == 'cuda':
                torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2 : Targets adaptatifs depuis un réseau neuf
    # Nouveau modèle : la Phase 1 a servi à explorer ; la Phase 2 doit
    # cibler précisément les bins vides avec un réseau non biaisé.
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n[{model_id}] ══ PHASE 2 : Targets adaptatifs (nouveau réseau) ══")
    print(f"           {tracker.summary()}")

    # Nouveau réseau vierge (la Phase 1 — quelle que soit sa forme — a déjà
    # libéré son modèle ; on crée ici un 3e réseau non biaisé).
    if cfg.DEVICE == 'cuda':
        torch.cuda.empty_cache()
    model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES)
    model = model.to(device)

    # ── Détection de blocage en Phase 2 ────────────────────────────────────────
    # Si le même target persiste > MAX_PHASES_SAME_TARGET, on ajoute stochasticité
    max_same_target = getattr(cfg, 'MAX_PHASES_SAME_TARGET', 5)
    prev_target = None
    same_target_count = 0

    phase_idx = 0
    while not tracker.is_balanced():
        current_target = tracker.next_target_dsc()

        # ── Détection de blocage : même target répété ──────────────────────────
        if current_target == prev_target:
            same_target_count += 1
            if same_target_count >= max_same_target:
                print(f"\n⚠️  [{model_id}] BLOCAGE DÉTECTÉ : target={current_target:.2f} répété {same_target_count} phases")
                print(f"    Action : réinit poids + stochasticité")

                # Réinitialiser les poids du modèle pour explorer différemment
                model = _build_model(arch, encoder_name, encoder_weights, cfg.N_CLASSES)
                model = model.to(device)
                same_target_count = 0  # Réinitialiser le compteur

                # Ajouter stochasticité : perturbation aléatoire du target
                stochastic_noise = np.random.uniform(-0.05, 0.05)  # ±0.05
                current_target = float(np.clip(current_target + stochastic_noise, 0.05, 0.95))
                print(f"    Nouveau target = {current_target:.2f} (original + bruit stochastique)")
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
                salve_name = f"epoch{global_epoch:04d}_tgt{current_target:.2f}"
                salve_dir  = os.path.join(pred_root, salve_name)

                df_arch, df_minimal = _save_salve_and_update_df(
                    model, records, device, salve_dir,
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
                tracker.plot_history(fig_path, title=f'{model_id} – epoch {global_epoch} [tgt={current_target:.2f}]')

                n_rows = len(df_arch)
                print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                print(f"           DF  → {df_path}  ({n_rows:,} lignes)  Minimal={len(df_minimal):,}")

                if tracker.is_balanced():
                    print(f"[{model_id}] Histogramme équilibré → arrêt Phase 2.")
                    break

                if tracker.target_bins_filled(current_target):
                    print(f"  Bins cibles pour target={current_target:.2f} remplis → prochain target.")
                    break

            global_epoch += 1

        phase_idx += 1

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

                    df_arch, df_minimal = _save_salve_and_update_df(
                        model, records, device, salve_dir,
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
                    tracker.plot_history(fig_path, title=f'{model_id} – epoch {global_epoch} [seq={seq_target:.2f}]')

                    n_rows = len(df_arch)
                    print(f"  epoch {global_epoch:4d}  loss={loss:.4f}  {tracker.summary()}")
                    print(f"           DF  → {df_path}  ({n_rows:,} lignes)  Minimal={len(df_minimal):,}")

                    if tracker.is_balanced():
                        print(f"[{model_id}] Histogramme équilibré → arrêt Phase 3.")
                        break

                global_epoch += 1

    # ═══════════════════════════════════════════════════════════════════════
    # Finalisation
    # ═══════════════════════════════════════════════════════════════════════
    df_arch.to_csv(df_path, index=False)
    df_minimal.to_csv(df_minimal_path, index=False)
    tracker.save(hist_path)

    # Figure finale : historique complet
    fig_final = os.path.join(fig_dir, 'hist_final.png')
    tracker.plot_history(fig_final, title=f'{model_id} – FINAL')

    # Figure simple finale (pour comparaison rapide inter-architectures)
    fig_simple = os.path.join(fig_dir, 'hist_final_simple.png')
    tracker.plot(fig_simple, title=f'{model_id} – FINAL')

    min_b, avg_b, n_i = tracker.per_image_stats()
    print(f"\n[{model_id}] Terminé. {tracker.summary()}")
    print(f"  DF complet         : {df_path}  ({len(df_arch):,} lignes)")
    print(f"  DF minimal         : {df_minimal_path}  ({len(df_minimal):,} lignes)")
    print(f"  Couverture /image  : min={min_b} bins  avg={avg_b:.1f} bins  images={n_i:,}")
    print(f"  Histogramme JSON   : {hist_path}")
    print(f"  Figure historique  : {fig_final}")
    print(f"  Figure simple      : {fig_simple}")

    return df_arch
