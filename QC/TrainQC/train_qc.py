"""
Script principal d'entraînement du modèle QC.

Usage :
    cd TrainQC
    python train_qc.py [--df_train PATH] [--df_test PATH]
                       [--n_classes 5] [--epochs 160]
                       [--ds_origin ACDC M&M] [--groups Healthy]
                       [--old_format]  # utiliser les anciens CSV

Sorties (dans output/) :
    weights/model_qc_v2_best.keras  — meilleur modèle (val loss)
    weights/model_qc_v2_final.keras — modèle final
    figures/training_curve.png      — courbes train/val
    results/df_ae_2D.csv            — erreurs absolues 2D sur test set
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
from qc_model import build_qc_model, compile_model
from qc_generator import QCGenerator, detect_format


# ── Parsing CLI ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--df_train',   default=None)
    p.add_argument('--df_test',    default=None)
    p.add_argument('--n_classes',  type=int,   default=cfg.N_CLASSES)
    p.add_argument('--epochs',     type=int,   default=cfg.N_EPOCHS)
    p.add_argument('--batch_size', type=int,   default=cfg.BATCH_SIZE)
    p.add_argument('--steps',      type=int,   default=cfg.STEPS_PER_EPOCH)
    p.add_argument('--ds_origin',  nargs='+',  default=cfg.FILTER_TRAIN_DS_ORIGIN)
    p.add_argument('--groups',     nargs='+',  default=cfg.FILTER_TRAIN_GROUPS)
    p.add_argument('--old_format', action='store_true',
                   help='Utiliser les anciens CSV (suffix/model_folder)')
    p.add_argument('--model_name', default=cfg.MODEL_NAME)
    return p.parse_args()


# ── Chargement et filtrage du dataframe ───────────────────────────────────────

def load_df(path: str, args) -> pd.DataFrame:
    df = pd.read_csv(path)

    if args.ds_origin and 'DS_Origin' in df.columns:
        df = df[df['DS_Origin'].isin(args.ds_origin)]
    if args.groups and 'Pathological_Group' in df.columns:
        df = df[df['Pathological_Group'].isin(args.groups)]

    print(f"  {len(df):,} lignes chargées depuis {os.path.basename(path)}")
    return df.reset_index(drop=True)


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

def evaluate_2d(model, df_test: pd.DataFrame, n_classes: int, args, fmt: str):
    """
    Inférence sur chaque ligne du test set, calcul des erreurs absolues 2D.
    Compatible nouveau et ancien format.
    """
    from qc_generator import _load_new, _load_old, _build_target
    import cv2

    rows = []
    dc_cols   = [f'dc_class{i}'   for i in range(n_classes)]
    mvsf_cols = [f'mvsf_class{i}' if fmt == 'new' else f'vol_class{i}'
                 for i in range(n_classes)]

    for _, row in df_test.iterrows():
        try:
            if fmt == 'new':
                img, mask = _load_new(row)
            else:
                img, mask = _load_old(row,
                                      cfg.OLD_IMG_ROOT,
                                      cfg.OLD_DATA_ROOT)
        except (FileNotFoundError, Exception):
            continue

        mask = np.clip(mask, 0, n_classes - 1)
        mask_oh = np.eye(n_classes, dtype=np.float32)[mask]
        x = np.zeros((1, 128, 128, n_classes + 1), dtype=np.float32)
        x[0, :, :, 0]  = img
        x[0, :, :, 1:] = mask_oh

        pred = model.predict(x, verbose=0)[0, 0, 0, :]
        y_true = _build_target(row, n_classes, fmt)

        ae = np.abs(pred - y_true)

        rec = {'id': row.get('pred_path', row.get('suffix', ''))}
        for i in range(n_classes):
            rec[f'ae_dc{i}']   = ae[i]
            rec[f'ae_mvsf{i}'] = ae[n_classes + i]
            rec[f'pred_dc{i}']   = pred[i]
            rec[f'pred_mvsf{i}'] = pred[n_classes + i]
            rec[f'true_dc{i}']   = y_true[i]
            rec[f'true_mvsf{i}'] = y_true[n_classes + i]
        rows.append(rec)

    df_ae = pd.DataFrame(rows)
    print(f"\n── Résultats test 2D ──")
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
    if args.old_format:
        df_train_path = args.df_train or cfg.OLD_DF_TRAIN_PATH
        df_test_path  = args.df_test  or cfg.OLD_DF_TEST_PATH
        img_root  = cfg.OLD_IMG_ROOT
        data_root = cfg.OLD_DATA_ROOT
    else:
        df_train_path = args.df_train or cfg.DF_TRAIN_PATH
        df_test_path  = args.df_test  or cfg.DF_TEST_PATH
        img_root  = ''
        data_root = ''

    print(f"Chargement des données …")
    df_train = load_df(df_train_path, args)
    df_test  = load_df(df_test_path,  args)

    fmt = detect_format(df_train)
    print(f"Format détecté : {fmt}")

    # ── Générateurs ───────────────────────────────────────────────────────
    gen_train = QCGenerator(
        df=df_train,
        n_classes=args.n_classes,
        batch_size=args.batch_size,
        augment=True,
        p_zero_image=cfg.P_ZERO_IMAGE,
        dsc_min_for_crop=cfg.DSC_MIN_FOR_CROP,
        steps_per_epoch=args.steps,
        img_root=img_root,
        data_root=data_root,
    )

    val_steps = max(50, len(df_test) // args.batch_size)
    gen_val = QCGenerator(
        df=df_test,
        n_classes=args.n_classes,
        batch_size=args.batch_size,
        augment=False,
        p_zero_image=0.0,   # pas de zero-image en validation
        steps_per_epoch=val_steps,
        img_root=img_root,
        data_root=data_root,
    )

    # ── Modèle ────────────────────────────────────────────────────────────
    print(f"\nConstruction du modèle QC (n_classes={args.n_classes}, k={cfg.K_FILTERS}) …")
    model = build_qc_model(n_classes=args.n_classes, k=cfg.K_FILTERS)
    model = compile_model(model, lr=cfg.LEARNING_RATE, decay=cfg.LR_DECAY)
    model.summary(line_length=100)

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
    df_ae = evaluate_2d(best_model, df_test, args.n_classes, args, fmt)

    ae_path = os.path.join(cfg.RESULTS_DIR, f'df_ae_2D_{args.model_name}.csv')
    df_ae.to_csv(ae_path, index=False)
    print(f"Erreurs absolues 2D : {ae_path}")


if __name__ == '__main__':
    main()
