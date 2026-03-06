"""
Script principal d'entraînement du modèle QC.

Les sources de données, filtres et paramètres sont définis dans config_train.py.

Usage :
    cd TrainQC
    python train_qc.py [--n_classes 5] [--epochs 160]
                       [--batch_size 24] [--steps 6000]
                       [--model_name model_qc_v2]

Sorties (dans output/) :
    weights/model_qc_v2_best.keras  — meilleur modèle (val loss)
    weights/model_qc_v2_final.keras — modèle final
    figures/training_curve.png      — courbes train/val
    results/df_ae_2D_<model_name>.csv — erreurs absolues 2D sur test set
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

sys.path.insert(0, os.path.dirname(__file__))
import config_train as cfg

os.environ['CUDA_VISIBLE_DEVICES'] = cfg.GPU_ID

import tensorflow as tf
from qc_model import build_qc_model
from qc_model import compile_model
from qc_model_nnunet import build_qc_nnunet, print_model_summary
from qc_generator import QCGenerator


def build_model(n_classes: int) -> tf.keras.Model:
    """Instancie le modèle choisi dans config_train.MODEL_ARCH et affiche ses stats."""
    arch = getattr(cfg, 'MODEL_ARCH', 'legacy')
    if arch == 'nnunet':
        model = build_qc_nnunet(n_classes=n_classes)
    else:
        model = build_qc_model(n_classes=n_classes, k=cfg.K_FILTERS)

    print(f"\n[train_qc] Architecture : {arch.upper()}")
    print_model_summary(model)
    return model


# ── Parsing CLI ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_classes',  type=int,   default=cfg.N_CLASSES)
    p.add_argument('--epochs',     type=int,   default=cfg.N_EPOCHS)
    p.add_argument('--batch_size', type=int,   default=cfg.BATCH_SIZE)
    p.add_argument('--steps',      type=int,   default=cfg.STEPS_PER_EPOCH)
    p.add_argument('--model_name', default=cfg.MODEL_NAME)
    return p.parse_args()


# ── Chargement, fusion et split patient-level ─────────────────────────────────

def load_and_split_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Charge tous les DF_SOURCES, les normalise en format 'new', applique les
    filtres de config, puis effectue un split patient-level stratifié par DS_Origin.
    """
    dfs = []
    for src in cfg.DF_SOURCES:
        df  = pd.read_csv(src['path'])
        fmt = src['format']

        # Normaliser Patient_Name
        if 'Patient_Name' not in df.columns:
            if 'names' in df.columns:
                df['Patient_Name'] = df['names'].astype(str)
            else:
                df['Patient_Name'] = os.path.splitext(os.path.basename(src['path']))[0]

        # Normaliser DS_Origin
        if 'DS_Origin' not in df.columns:
            df['DS_Origin'] = os.path.splitext(os.path.basename(src['path']))[0]

        # Convertir le format legacy → new
        if fmt == 'legacy':
            if 'image_path' not in df.columns:
                df['image_path'] = df['suffix'].apply(
                    lambda s: os.path.join(cfg.OLD_IMG_ROOT, str(s)))
            if 'pred_path' not in df.columns:
                df['pred_path'] = df.apply(
                    lambda r: os.path.join(cfg.OLD_DATA_ROOT,
                                           str(r['model_folder']), str(r['suffix'])),
                    axis=1)
            for col in list(df.columns):
                if col.startswith('vol_class'):
                    df = df.rename(columns={col: 'mvsf_class' + col[len('vol_class'):]})

        dfs.append(df)
        print(f"  {len(df):,} lignes chargées depuis {os.path.basename(src['path'])}"
              f"  (format={fmt})")

    df_all = pd.concat(dfs, ignore_index=True)

    # ── Filtres ───────────────────────────────────────────────────────────────
    if cfg.FILTER_DS_ORIGIN and 'DS_Origin' in df_all.columns:
        df_all = df_all[df_all['DS_Origin'].isin(cfg.FILTER_DS_ORIGIN)]
    if cfg.FILTER_PATHOLOGICAL_GROUP and 'Pathological_Group' in df_all.columns:
        df_all = df_all[df_all['Pathological_Group'].isin(cfg.FILTER_PATHOLOGICAL_GROUP)]

    print(f"  Total après fusion + filtres : {len(df_all):,} lignes")

    # ── Split patient-level stratifié par DS_Origin ───────────────────────────
    patients = df_all[['Patient_Name', 'DS_Origin']].drop_duplicates()
    rng      = np.random.default_rng(cfg.SPLIT_SEED)

    train_pats, test_pats = [], []
    for _, grp in patients.groupby('DS_Origin'):
        pats = grp['Patient_Name'].tolist()
        rng.shuffle(pats)
        n_test = max(1, round(len(pats) * cfg.TEST_PATIENT_FRACTION))
        test_pats.extend(pats[:n_test])
        train_pats.extend(pats[n_test:])

    df_train = df_all[df_all['Patient_Name'].isin(train_pats)].reset_index(drop=True)
    df_test  = df_all[df_all['Patient_Name'].isin(test_pats)].reset_index(drop=True)

    n_p_train = df_train['Patient_Name'].nunique()
    n_p_test  = df_test['Patient_Name'].nunique()
    print(f"  Split : {len(df_train):,} train ({n_p_train} patients)"
          f" / {len(df_test):,} test ({n_p_test} patients)")
    return df_train, df_test


# ── Courbe d'entraînement ─────────────────────────────────────────────────────

def save_training_curve(history, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history.history['loss'],     label='Train MSE', color='#3498db')
    ax.plot(history.history['val_loss'], label='Val MSE',   color='#e74c3c')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE')
    ax.set_title('Courbe d\'entraînement QC')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Courbe sauvegardée : {save_path}")


# ── Évaluation 2D sur le test set ─────────────────────────────────────────────

def evaluate_2d(model, df_test: pd.DataFrame, n_classes: int, batch_size: int = 32):
    """
    Inférence par batch sur le test set, calcul des erreurs absolues 2D.
    Le DF est toujours en format 'new' après normalisation par load_and_split_sources.
    """
    from qc_generator import _load_new, _build_target
    import cv2

    rows = []
    x_batch = []
    rows_meta = []

    for idx, (_, row) in enumerate(df_test.iterrows()):
        try:
            img, mask = _load_new(row)
        except (FileNotFoundError, Exception):
            continue

        mask = np.clip(mask, 0, n_classes - 1)
        mask_oh = np.eye(n_classes, dtype=np.float32)[mask]
        x = np.zeros((128, 128, n_classes + 1), dtype=np.float32)
        x[:, :, 0]  = img
        x[:, :, 1:] = mask_oh

        x_batch.append(x)
        rows_meta.append(row)

        # Prédiction par batch
        if len(x_batch) == batch_size or idx == len(df_test) - 1:
            x_batch_arr = np.array(x_batch)
            preds = model.predict(x_batch_arr, verbose=0)

            for pred, row_meta in zip(preds, rows_meta):
                pred_flat = pred.flatten()
                y_true = _build_target(row_meta, n_classes, 'new')
                ae = np.abs(pred_flat - y_true)

                rec = {'id': row_meta.get('pred_path', row_meta.get('suffix', ''))}
                for i in range(n_classes):
                    rec[f'ae_dc{i}']   = ae[i]
                    rec[f'ae_mvsf{i}'] = ae[n_classes + i]
                    rec[f'pred_dc{i}']   = pred_flat[i]
                    rec[f'pred_mvsf{i}'] = pred_flat[n_classes + i]
                    rec[f'true_dc{i}']   = y_true[i]
                    rec[f'true_mvsf{i}'] = y_true[n_classes + i]
                rows.append(rec)

            x_batch = []
            rows_meta = []

            if (idx + 1) % 5000 == 0:
                print(f"  {idx + 1:,} / {len(df_test):,} lignes évaluées")

    df_ae = pd.DataFrame(rows)
    print(f"\n── Résultats test 2D ──")
    print(f"  {len(df_ae):,} lignes évaluées")
    for i in range(1, n_classes):   # skip BG
        if f'ae_dc{i}' in df_ae.columns:
            print(f"  MAE DSC  class{i} : {df_ae[f'ae_dc{i}'].mean():.4f}")
            print(f"  MAE MVSF class{i} : {df_ae[f'ae_mvsf{i}'].mean():.4f}")
    return df_ae


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Dossiers de sortie
    os.makedirs(cfg.WEIGHTS_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)

    # ── Dataframes ────────────────────────────────────────────────────────
    print("Chargement et découpage des données …")
    df_train, df_test = load_and_split_sources()

    # ── Générateurs ───────────────────────────────────────────────────────
    gen_train = QCGenerator(
        df=df_train,
        n_classes=args.n_classes,
        batch_size=args.batch_size,
        augment=True,
        p_zero_image=cfg.P_ZERO_IMAGE,
        dsc_min_for_crop=cfg.DSC_MIN_FOR_CROP,
        steps_per_epoch=args.steps,
        synth_gmm_cfg=cfg.SYNTH_GMM,
    )

    val_steps = max(50, len(df_test) // args.batch_size)
    gen_val = QCGenerator(
        df=df_test,
        n_classes=args.n_classes,
        batch_size=args.batch_size,
        augment=False,
        p_zero_image=0.0,   # pas de zero-image en validation
        steps_per_epoch=val_steps,
    )

    # ── Modèle ────────────────────────────────────────────────────────────
    arch_name = getattr(cfg, 'MODEL_ARCH', 'legacy')
    print(f"\nConstruction du modèle QC ({arch_name}, n_classes={args.n_classes}) …")
    model = build_model(n_classes=args.n_classes)
    model = compile_model(model, lr=cfg.LEARNING_RATE, decay=cfg.LR_DECAY)

    # ── Callbacks ─────────────────────────────────────────────────────────
    best_path = os.path.join(cfg.WEIGHTS_DIR, f'{args.model_name}_best.keras')
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=30,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # ── Entraînement ──────────────────────────────────────────────────────
    print(f"\nEntraînement : {args.epochs} epochs × {args.steps} steps …")
    history = model.fit(
        gen_train,
        epochs=args.epochs,
        steps_per_epoch=args.steps,
        validation_data=gen_val,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Sauvegarde finale ─────────────────────────────────────────────────
    final_path = os.path.join(cfg.WEIGHTS_DIR, f'{args.model_name}_final.keras')
    model.save(final_path)
    print(f"\nModèle final : {final_path}")
    print(f"Meilleur modèle : {best_path}")

    save_training_curve(
        history,
        os.path.join(cfg.FIGURES_DIR, 'training_curve.png'),
    )

    # ── Évaluation 2D ─────────────────────────────────────────────────────
    print(f"\nÉvaluation sur le test set ({len(df_test):,} lignes) …")
    # Charger le meilleur modèle pour l'évaluation
    best_model = tf.keras.models.load_model(best_path)
    df_ae = evaluate_2d(best_model, df_test, args.n_classes)

    ae_path = os.path.join(cfg.RESULTS_DIR, f'df_ae_2D_{args.model_name}.csv')
    df_ae.to_csv(ae_path, index=False)
    print(f"Erreurs absolues 2D : {ae_path}")


if __name__ == '__main__':
    main()
