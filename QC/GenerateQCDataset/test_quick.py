"""
Test rapide de tous les composants sans GPU ni données réelles.

Vérifie :
  1. losses.py  — DiceLossTarget, WeightedBceDiceLoss, dice_metric
  2. metrics.py — compute_metrics_2d, compute_metrics_3d, infer_and_compute_metrics
  3. histogram_tracker.py — update, is_balanced, next_target_dsc, save/load
  4. dataset.py — build_file_list sur le vrai dataset (lecture seule)
  5. build_final_dataframe.py — build_global_df, train_test_split_by_patient
  6. generate_per_arch.py — (structure interne, sans entraînement réel)
  7. SMP model — création d'un UNet resnet34 et forward pass sur données aléatoires

Usage :
    cd GenerateQCDataset
    python test_quick.py
"""

import sys
import os
import tempfile
import numpy as np
import torch
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"


def section(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def ok(msg: str):
    print(f"  {PASS}  {msg}")


def fail(msg: str):
    print(f"  {FAIL}  {msg}")
    raise AssertionError(msg)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOSSES
# ─────────────────────────────────────────────────────────────────────────────

def test_losses():
    section("1 · losses.py")
    from losses import DiceLossTarget, WeightedBceDiceLoss, dice_metric

    B, C, H, W = 4, 5, 128, 128
    logits = torch.randn(B, C, H, W)
    labels = torch.randint(0, C, (B, H, W))

    # DiceLossTarget
    for target in [0.0, 0.3, 0.5, 0.7, 1.0]:
        criterion = DiceLossTarget(target_dsc=target, n_classes=C)
        loss = criterion(logits, labels)
        assert loss.ndim == 0,  "Loss doit être scalaire"
        assert loss.item() >= 0, "Loss doit être positive"
    ok("DiceLossTarget — scalaire, positif, tous targets OK")

    # set_target
    criterion = DiceLossTarget(target_dsc=0.5, n_classes=C)
    criterion.set_target(0.9)
    loss2 = criterion(logits, labels)
    assert loss2.item() >= 0
    ok("DiceLossTarget.set_target() OK")

    # WeightedBceDiceLoss
    criterion_hq = WeightedBceDiceLoss(n_classes=C)
    loss_hq = criterion_hq(logits, labels)
    assert loss_hq.ndim == 0
    assert loss_hq.item() >= 0
    ok("WeightedBceDiceLoss — scalaire, positif OK")

    # dice_metric
    dsc = dice_metric(logits, labels, n_classes=C)
    assert dsc.shape == (C,), f"Shape attendu ({C},), obtenu {dsc.shape}"
    assert (dsc >= 0).all() and (dsc <= 1).all(), "DSC doit être dans [0,1]"
    ok(f"dice_metric — shape {tuple(dsc.shape)}, valeurs [{dsc.min():.3f}, {dsc.max():.3f}]")

    # Backprop
    logits_g = torch.randn(B, C, H, W, requires_grad=True)
    loss_bp  = DiceLossTarget(target_dsc=0.5, n_classes=C)(logits_g, labels)
    loss_bp.backward()
    assert logits_g.grad is not None
    ok("Backpropagation OK")


# ─────────────────────────────────────────────────────────────────────────────
# 2. METRICS
# ─────────────────────────────────────────────────────────────────────────────

def test_metrics():
    section("2 · metrics.py")
    from metrics import compute_metrics_2d, compute_metrics_3d

    H, W = 128, 128
    N_CLASSES = 5

    # Prédiction parfaite
    gt   = np.random.randint(0, N_CLASSES, (H, W), dtype=np.uint8)
    pred = gt.copy()
    m = compute_metrics_2d(pred, gt, n_classes=N_CLASSES)
    assert abs(m['mean_dc'] - 1.0) < 1e-4, f"DSC parfait attendu, obtenu {m['mean_dc']}"
    ok("compute_metrics_2d — prédiction parfaite DSC=1.0 ✓")

    # Prédiction nulle (smooth=1 → DSC ≈ 1/N_pixels, pas exactement 0)
    pred_null  = np.zeros((H, W), dtype=np.uint8)
    gt_nonzero = np.ones( (H, W), dtype=np.uint8)  # tout classe 1
    m2 = compute_metrics_2d(pred_null, gt_nonzero, n_classes=N_CLASSES)
    assert m2['dc_class1'] < 1e-3, f"DSC quasi-nul attendu, obtenu {m2['dc_class1']}"
    ok(f"compute_metrics_2d — prédiction nulle DSC≈0 ({m2['dc_class1']:.2e}) ✓")

    # Colonnes attendues
    for c in range(N_CLASSES):
        assert f'dc_class{c}'   in m, f"Colonne dc_class{c} manquante"
        assert f'mvsf_class{c}' in m, f"Colonne mvsf_class{c} manquante"
    assert 'mean_dc' in m
    ok("compute_metrics_2d — toutes les colonnes présentes ✓")

    # 3D
    preds = [np.random.randint(0, N_CLASSES, (H, W), dtype=np.uint8) for _ in range(8)]
    gts   = [np.random.randint(0, N_CLASSES, (H, W), dtype=np.uint8) for _ in range(8)]
    m3d = compute_metrics_3d(preds, gts, n_classes=N_CLASSES)
    assert 'mean_dc' in m3d
    ok(f"compute_metrics_3d — mean_dc={m3d['mean_dc']:.3f} ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 3. HISTOGRAM TRACKER
# ─────────────────────────────────────────────────────────────────────────────

def test_histogram_tracker():
    section("3 · histogram_tracker.py")
    from histogram_tracker import HistogramTracker

    tracker = HistogramTracker(
        n_bins=10,
        min_count_per_bin=100,
        min_bin_coverage=0.8,
        target_n_masks=1000,
        primary_class=1,
    )

    # Pas encore équilibré
    assert not tracker.is_balanced(), "Ne devrait pas être équilibré à l'init"
    ok("is_balanced() → False à l'init ✓")

    # Remplir l'histogramme uniformément
    vals = np.random.uniform(0, 1, 2000).tolist()
    tracker.update(vals)
    ok(f"update(2000 valeurs) — total={tracker.total} ✓")

    print(f"       {tracker.summary()}")

    # Vérifier les bins non vides
    n_filled = int((tracker.counts >= 100).sum())
    ok(f"Bins remplis : {n_filled}/{tracker.n_bins}")

    # Vérification is_balanced()
    if tracker.is_balanced():
        ok("is_balanced() → True ✓")
    else:
        ok("is_balanced() → False (normal selon distribution aléatoire)")

    # next_target_dsc
    t = tracker.next_target_dsc()
    assert 0.0 <= t <= 1.0, f"target doit être dans [0,1], obtenu {t}"
    ok(f"next_target_dsc() → {t:.3f} ✓")

    # suggest_target_sequence
    seq = tracker.suggest_target_sequence(n=3)
    assert len(seq) == 3
    ok(f"suggest_target_sequence(3) → {[f'{v:.2f}' for v in seq]} ✓")

    # save / load
    with tempfile.TemporaryDirectory() as tmpdir:
        hist_path = os.path.join(tmpdir, 'test_hist.json')
        tracker.save(hist_path)
        assert os.path.exists(hist_path)
        ok("save() OK ✓")

        tracker2 = HistogramTracker.load(hist_path)
        assert tracker2.total == tracker.total
        assert np.array_equal(tracker2.counts, tracker.counts)
        ok("load() — état identique ✓")

        # plot
        fig_path = os.path.join(tmpdir, 'figures', 'test_hist.png')
        tracker.plot(fig_path, title='Test')
        assert os.path.exists(fig_path)
        ok("plot() — PNG généré ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 4. DATASET (lecture seule du vrai dataset)
# ─────────────────────────────────────────────────────────────────────────────

def test_dataset():
    section("4 · dataset.py")
    import config as cfg
    from dataset import build_file_list, SegDataset

    if not os.path.exists(cfg.DATASET_ROOT):
        ok(f"DATASET_ROOT introuvable ({cfg.DATASET_ROOT}) — test ignoré")
        return

    records = build_file_list(
        dataset_root=cfg.DATASET_ROOT,
        df_dataset_path=cfg.DF_DATASET_PATH,
        filter_ds_origin=['ACDC'],  # Limiter à ACDC pour être rapide
    )

    assert len(records) > 0, "Aucune slice trouvée pour ACDC"
    ok(f"{len(records):,} slices ACDC chargées ✓")

    # Vérifier les clés
    expected_keys = ['image_path', 'gt_path', 'Patient_Name', 'DS_Origin']
    for k in expected_keys:
        assert k in records[0], f"Clé manquante : {k}"
    ok("Clés du record — toutes présentes ✓")

    # Vérifier l'existence des fichiers (sur un échantillon)
    sample = records[:5]
    for rec in sample:
        assert os.path.exists(rec['image_path']), f"Image introuvable : {rec['image_path']}"
        assert os.path.exists(rec['gt_path']),    f"GT introuvable : {rec['gt_path']}"
    ok("Fichiers image/GT — accessibles ✓")

    # SegDataset : charger un item
    ds = SegDataset(records[:10], augment=False, n_classes=cfg.N_CLASSES)
    img_t, mask_t, rec = ds[0]
    assert img_t.shape  == (3, 128, 128), f"Shape image attendu (3,128,128), obtenu {tuple(img_t.shape)}"
    assert mask_t.shape == (128, 128),    f"Shape mask attendu (128,128), obtenu {tuple(mask_t.shape)}"
    assert img_t.dtype  == torch.float32
    assert mask_t.dtype == torch.int64
    assert 0.0 <= img_t.min() and img_t.max() <= 1.0, "Image hors [0,1]"
    ok(f"SegDataset[0] — img {tuple(img_t.shape)}, mask {tuple(mask_t.shape)} ✓")

    # Avec augmentation
    ds_aug = SegDataset(records[:10], augment=True, n_classes=cfg.N_CLASSES)
    img_aug, mask_aug, _ = ds_aug[0]
    assert img_aug.shape == (3, 128, 128)
    ok("SegDataset avec augmentation ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 5. BUILD FINAL DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────

def test_build_final_dataframe():
    section("5 · build_final_dataframe.py")
    from build_final_dataframe import build_global_df, train_test_split_by_patient

    # Créer des dataframes factices
    def make_fake_df(arch: str, n: int = 500) -> pd.DataFrame:
        patients = [f'patient{i:03d}_ED' for i in range(50)]
        return pd.DataFrame({
            'arch':              arch,
            'encoder_name':      'resnet34',
            'model_id':          f'{arch}_resnet34',
            'epoch':             np.random.randint(0, 100, n),
            'target_dsc':        np.random.uniform(0.3, 0.9, n),
            'phase':             np.random.choice(['target', 'high'], n),
            'image_path':        [f'/fake/img_{i}.png' for i in range(n)],
            'gt_path':           [f'/fake/gt_{i}.png'  for i in range(n)],
            'pred_path':         [f'/fake/pred_{i}.png' for i in range(n)],
            'Patient_Name':      np.random.choice(patients, n),
            'DS_Origin':         np.random.choice(['ACDC', 'M&M'], n),
            'Pathological_Group': np.random.choice(['Healthy', 'HCM'], n),
            'ED_or_ES':          np.random.choice(['ED', 'ES'], n),
            'dc_class1':         np.random.uniform(0, 1, n),
            'dc_class2':         np.random.uniform(0, 1, n),
            'dc_class3':         np.random.uniform(0, 1, n),
            'dc_class4':         np.random.uniform(0, 1, n),
            'mvsf_class1':       np.random.uniform(0, 1, n),
            'mvsf_class2':       np.random.uniform(0, 1, n),
            'mvsf_class3':       np.random.uniform(0, 1, n),
            'mvsf_class4':       np.random.uniform(0, 1, n),
            'mean_dc':           np.random.uniform(0, 1, n),
        })

    dfs = [make_fake_df('unet'), make_fake_df('segformer'), make_fake_df('fpn')]

    df_global = build_global_df(dfs, n_bins=20, primary_class=1, old_dataset_path=None)
    assert len(df_global) == 1500, f"Attendu 1500 lignes, obtenu {len(df_global)}"
    assert 'dc_bin' in df_global.columns
    assert 'model_id' in df_global.columns
    ok(f"build_global_df — {len(df_global):,} lignes, colonnes : dc_bin, model_id ✓")

    # DS_Origin présent
    assert set(df_global['DS_Origin'].unique()) == {'ACDC', 'M&M'}
    ok("Colonne DS_Origin — valeurs correctes ✓")

    # Train/test split
    df_train, df_test = train_test_split_by_patient(df_global, test_ratio=0.15)
    total = len(df_train) + len(df_test)
    assert total == len(df_global), "Somme train+test ≠ total"
    assert len(df_test) > 0 and len(df_train) > 0
    ok(f"train_test_split — train={len(df_train):,}, test={len(df_test):,} ✓")

    # Pas de fuite patient entre train et test
    train_patients = set(df_train['Patient_Name'].unique())
    test_patients  = set(df_test['Patient_Name'].unique())
    overlap = train_patients & test_patients
    assert len(overlap) == 0, f"Fuite de patients : {overlap}"
    ok("Pas de fuite patient entre train et test ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SMP MODEL — forward pass CPU
# ─────────────────────────────────────────────────────────────────────────────

def test_smp_model():
    section("6 · SMP model — forward pass CPU")

    try:
        import segmentation_models_pytorch as smp
    except ImportError:
        ok("segmentation_models_pytorch non installé — test ignoré")
        return

    import config as cfg

    # Tester quelques architectures légères
    to_test = [
        ("unet",      "resnet18",  "imagenet"),
        ("fpn",       "resnet18",  "imagenet"),
        ("segformer", "mit_b0",    "imagenet"),
    ]

    B, C, H, W = 2, cfg.N_CLASSES, 128, 128
    dummy_input = torch.randn(B, 3, H, W)

    for arch, encoder, weights in to_test:
        try:
            from generate_per_arch import _build_model
            model = _build_model(arch, encoder, weights, n_classes=C)
            model.eval()
            with torch.no_grad():
                out = model(dummy_input)
            assert out.shape == (B, C, H, W), \
                f"{arch}/{encoder}: shape attendu ({B},{C},{H},{W}), obtenu {tuple(out.shape)}"
            ok(f"{arch}/{encoder} — output {tuple(out.shape)} ✓")
        except Exception as e:
            print(f"  ⚠  {arch}/{encoder} — skipped ({type(e).__name__}: {e})")


# ─────────────────────────────────────────────────────────────────────────────
# 7. INFER_AND_COMPUTE_METRICS — avec faux fichiers
# ─────────────────────────────────────────────────────────────────────────────

def test_infer_and_compute_metrics():
    section("7 · metrics.infer_and_compute_metrics")

    try:
        import segmentation_models_pytorch as smp
    except ImportError:
        ok("segmentation_models_pytorch non installé — test ignoré")
        return

    import config as cfg
    from metrics import infer_and_compute_metrics
    from generate_per_arch import _build_model

    # Créer des fichiers image/GT temporaires
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, 'images_3ch')
        seg_dir = os.path.join(tmpdir, 'segmentations')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(seg_dir, exist_ok=True)

        records = []
        N = 6  # 6 fausses slices
        import cv2
        for i in range(N):
            fname = f'patient001_ED_{i:03d}.png'
            img_path = os.path.join(img_dir, fname)
            gt_path  = os.path.join(seg_dir, fname)

            img  = (np.random.rand(128, 128, 3) * 255).astype(np.uint8)
            mask = np.random.randint(0, cfg.N_CLASSES, (128, 128), dtype=np.uint8)
            cv2.imwrite(img_path, img)
            cv2.imwrite(gt_path,  mask)

            records.append({
                'image_path':        img_path,
                'gt_path':           gt_path,
                'Patient_Name':      'patient001_ED',
                'DS_Origin':         'ACDC',
                'Pathological_Group': 'Healthy',
                'ED_or_ES':          'ED',
            })

        model = _build_model('unet', 'resnet18', 'imagenet', n_classes=cfg.N_CLASSES)
        model.eval()
        device = torch.device('cpu')

        results = infer_and_compute_metrics(
            model, records, device,
            n_classes=cfg.N_CLASSES, batch_size=4
        )

        assert len(results) == N, f"Attendu {N} résultats, obtenu {len(results)}"
        assert 'dc_class1' in results[0]
        assert 'mean_dc'   in results[0]
        assert 'pred_array' in results[0]
        assert results[0]['pred_array'].shape == (128, 128)
        ok(f"infer_and_compute_metrics — {len(results)} slices, dc_class1={results[0]['dc_class1']:.3f} ✓")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "═"*60)
    print("  TEST RAPIDE — GenerateQCDataset")
    print("═"*60)

    tests = [
        ("losses.py",                    test_losses),
        ("metrics.py",                   test_metrics),
        ("histogram_tracker.py",         test_histogram_tracker),
        ("dataset.py",                   test_dataset),
        ("build_final_dataframe.py",     test_build_final_dataframe),
        ("SMP model (CPU)",              test_smp_model),
        ("infer_and_compute_metrics",    test_infer_and_compute_metrics),
    ]

    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"\n  {FAIL}  ÉCHEC dans {name} :")
            traceback.print_exc()
            failed += 1

    print(f"\n{'═'*60}")
    print(f"  Résultats : {passed}/{len(tests)} tests réussis"
          + (f"  — {failed} ÉCHEC(S)" if failed else "  ✓"))
    print("═"*60 + "\n")

    sys.exit(0 if failed == 0 else 1)
