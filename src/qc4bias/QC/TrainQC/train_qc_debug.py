"""
Main training script for the QC model.

Data sources, filters and parameters are defined in config_train.py
or in a TaskConfig YAML file.

Usage:
    cd TrainQC
    python train_qc.py [--config configs/tasks/brats.yaml]

Outputs (in output/):
    weights/<model_name>_best.keras  - best model (val loss)
    weights/<model_name>_final.keras - final model
    figures/training_curve.png       - train/val curves
    results/df_ae_2D_<model_name>.csv - 2D absolute errors on test set
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
import cv2
import importlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import config_train as cfg

os.environ['CUDA_VISIBLE_DEVICES'] = cfg.GPU_ID

import tensorflow as tf
from qc_model import build_qc_model, compile_model
from qc_model_nnunet import build_qc_nnunet
from qc4bias.QC.TrainQC.qc_generator_2D import QCGenerator


### 

def _get_img_size(cfg):
    """Get img_size from config, defaulting to 128."""
    return getattr(cfg, 'IMG_SIZE')


def _get_primary_class():
    """Get primary_class from config, defaulting to 1."""
    return getattr(cfg, 'PRIMARY_CLASS', 1)


def build_model(n_classes: int, img_size: int,
                positional_encoding: bool = False) -> tf.keras.Model:
    """Build the QC model selected in config."""
    arch = getattr(cfg, 'MODEL_ARCH', 'legacy')
    if arch == 'nnunet':
        model = build_qc_nnunet(
            n_classes=n_classes, img_size=img_size,
            positional_encoding=positional_encoding,
        )
    else:
        model = build_qc_model(
            n_classes=n_classes, k=cfg.K_FILTERS, img_size=img_size,
            positional_encoding=positional_encoding,
        )

    print(f"\n[train_qc] Architecture: {arch.upper()}, "
          f"img_size={img_size}, n_classes={n_classes}, "
          f"pos_enc={positional_encoding}")
    print(f"  Parameters: {model.count_params():,}")
    return model


# -- CLI parsing ---------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None,
                   help='Path to TaskConfig YAML (overrides config_train.py values)')
    return p.parse_args()


# -- Data loading and patient-level split --------------------------------

def load_and_split_sources(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all DF_SOURCES, normalise to 'new' format, apply config filters,
    then perform a patient-level split stratified by DS_Origin.
    """
    dfs = []
    for src in cfg.DF_SOURCES:
        df  = pd.read_csv(src['path'])
        fmt = src['format']

        # Normalise Patient_Name
        if 'Patient_Name' not in df.columns:
            if 'names' in df.columns:
                df['Patient_Name'] = df['names'].astype(str)
            elif 'image_id' in df.columns:
                df['Patient_Name'] = df['image_id'].astype(str)
            else:
                df['Patient_Name'] = os.path.splitext(os.path.basename(src['path']))[0]

        # Normalise DS_Origin
        if 'DS_Origin' not in df.columns:
            if 'institute' in df.columns:
                df['DS_Origin'] = df['source']
            else:
                df['DS_Origin'] = os.path.splitext(os.path.basename(src['path']))[0]

        # Convert legacy -> new format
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
        print(f"  {len(df):,} rows loaded from {os.path.basename(src['path'])}"
              f"  (format={fmt})")

    df_all = pd.concat(dfs, ignore_index=True)

    # Filters
    if cfg.FILTER_DS_ORIGIN and 'DS_Origin' in df_all.columns:
        df_all = df_all[df_all['DS_Origin'].isin(cfg.FILTER_DS_ORIGIN)]
    if cfg.FILTER_PATHOLOGICAL_GROUP and 'Pathological_Group' in df_all.columns:
        df_all = df_all[df_all['Pathological_Group'].isin(cfg.FILTER_PATHOLOGICAL_GROUP)]
    
    print(f"  Total after merge + filters: {len(df_all):,} rows")

    # CHOSE TEST
    if cfg.TEST_MAGNETIC_STRENGTH and 'magnetic_field_strength' in df_all.columns:
        #df_all = df_all[df_all['Pathological_Group'].isin(cfg.FILTER_PATHOLOGICAL_GROUP)]
        df_train = df_all[~df_all['magnetic_field_strength'].isin(cfg.TEST_MAGNETIC_STRENGTH)].reset_index(drop=True)
        df_test  = df_all[df_all['magnetic_field_strength'].isin(cfg.TEST_MAGNETIC_STRENGTH)].reset_index(drop=True)
    else:
    
        # Patient-level split stratified by DS_Origin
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
    print(f"  Split: {len(df_train):,} train ({n_p_train} patients)"
        f" / {len(df_test):,} test ({n_p_test} patients)")
    
    return df_train, df_test


# -- Training curve plot -------------------------------------------------

def save_training_curve(history, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history.history['loss'],     label='Train MSE', color='#3498db')
    ax.plot(history.history['val_loss'], label='Val MSE',   color='#e74c3c')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE')
    ax.set_title('QC Training Curve')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Training curve saved: {save_path}")


# -- 2D evaluation on test set ------------------------------------------

def evaluate_2d(model, df_test: pd.DataFrame, n_classes: int,
                img_size: int = 128, batch_size: int = 32):
    """
    Batched inference on the test set, computing 2D absolute errors.
    The DF is always in 'new' format after normalisation by load_and_split_sources.
    """
    from qc4bias.QC.TrainQC.qc_generator_2D import _load_new, _build_target

    rows = []
    x_batch = []
    rows_meta = []

    for idx, (_, row) in enumerate(df_test.iterrows()):
        try:
            img, mask = _load_new(row, img_size)
        except (FileNotFoundError, Exception):
            continue

        mask = np.clip(mask, 0, n_classes - 1)
        mask_oh = np.eye(n_classes, dtype=np.float32)[mask]
        x = np.zeros((img_size, img_size, n_classes + 1), dtype=np.float32)
        x[:, :, 0]  = img
        x[:, :, 1:] = mask_oh

        x_batch.append(x)
        rows_meta.append(row)

        # Batch prediction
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
                print(f"  {idx + 1:,} / {len(df_test):,} rows evaluated")

    df_ae = pd.DataFrame(rows)
    print(f"\n-- Test set results (2D) --")
    print(f"  {len(df_ae):,} rows evaluated")
    for i in range(1, n_classes):  # skip BG
        if f'ae_dc{i}' in df_ae.columns:
            print(f"  MAE DSC  class{i}: {df_ae[f'ae_dc{i}'].mean():.4f}")
            print(f"  MAE MVSF class{i}: {df_ae[f'ae_mvsf{i}'].mean():.4f}")
    return df_ae



def evaluate_qc_model(cfg, preds_test, df_test, n_classes):


    preds_test = preds_test[:len(df_test)+1, 0,0,:] # égaliser le vecteur de prédictions avec le nombre de cas test. 

    df_test = df_test.iloc[:len(preds_test)]
    columns = ['dc_class'+str(i) for i in range(n_classes)] + ['mvsf_class'+str(i) for i in range(n_classes)]
    df_preds = pd.DataFrame(data=preds_test, columns=columns)

    g = df_test.groupby(['model_id', 'epoch', 'target_dsc', 'Patient_Name', 'dc3d_class1'])

    preds_3D = []
    gt_3D = []

    for classe in range(n_classes):
        if classe == 0:
            continue
        
        print(f"Calculating 3D DSC for class {classe}...")

        for n, [key, df_sujet] in enumerate(g):

            idx = df_sujet.index
            preds_sujet = df_preds.iloc[idx]
            
            # if n == 4 or n==3:
            #     #print(preds_sujet)
            #     print(key, df_test.iloc[idx].pred_path.values)
            # if n > 4:
            #     break
            pred_mvsf = preds_sujet['mvsf_class'+str(classe)].values
            pred_dc   = preds_sujet['dc_class'+str(classe)].values

            mvsf = ((pred_mvsf * 2) - 1) * 2
            x = df_sujet[f'somme_pixels_class{classe}'].values
            y = x * ((2 - mvsf) / (2 + mvsf))
            X = x.sum()
            Y = y.sum()
            XuY = (pred_dc * (x + y)).sum()

            DSC_3D = XuY / (X + Y)
            preds_3D.append(DSC_3D)
            gt_3D.append(df_sujet.iloc[0].dc3d_class1)

            #print(DSC_3D, df_sujet.iloc[0].dc3d_class1)
        
    
        df_pred_3D = pd.DataFrame(data={'pred_3D': preds_3D, 'gt_3D': gt_3D})
        MAE_3D = np.abs(df_pred_3D['pred_3D'] - df_pred_3D['gt_3D']).mean()
        MAE_2D = np.abs(df_preds['dc_class1'] - df_test['dc_class1']).mean()
        print(f"MAE 2D: {MAE_2D:.4f}")
        print(f"MAE 3D: {MAE_3D:.4f}")

        for df, name in zip([df_test, df_preds, df_pred_3D], ['test', 'preds', 'pred_3D']):
            df.to_csv(os.path.join(cfg.RESULTS_DIR, f'df_{name}_{cfg.MODEL_NAME}.csv'), index=False)
            print(f"Saved: {os.path.join(cfg.RESULTS_DIR, f'df_{name}_{cfg.MODEL_NAME}.csv')}")

    # Save scatter plot of gt vs pred for 3D DSC and 2D DSC with diagonal line and correlation coefficient
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(df_test['dc_class1'], df_preds['dc_class1'], alpha=0.5)
    corr_2d = np.corrcoef(df_test['dc_class1'], df_preds['dc_class1'])[0, 1]
    plt.text(0.1, 0.9, f'Corr: {corr_2d:.2f}', transform=plt.gca().transAxes)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('GT 2D DSC')
    plt.ylabel('Pred 2D DSC')
    plt.title('2D DSC: GT vs Pred')     
    plt.subplot(1, 2, 2)
    plt.scatter(df_pred_3D['gt_3D'], df_pred_3D['pred_3D'], alpha=0.5)
    corr_3d = np.corrcoef(df_pred_3D['gt_3D'], df_pred_3D['pred_3D'])[0, 1]
    plt.text(0.1, 0.9, f'Corr: {corr_3d:.2f}', transform=plt.gca().transAxes)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('GT 3D DSC')
    plt.ylabel('Pred 3D DSC')
    plt.title('3D DSC: GT vs Pred')
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.FIGURES_DIR, f'scatter_gt_pred_{cfg.MODEL_NAME}.png'), dpi=150)
    print(f"Saved: {os.path.join(cfg.FIGURES_DIR, f'scatter_gt_pred_{cfg.MODEL_NAME}.png')}")
    plt.close()
    

def add_sums(df: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    
    sums = {}
    
    for classe in range(n_classes):
        sums[classe] = []

    for pred_path in df['pred_path']:
            
        if not os.path.exists(pred_path):
            print(f"Warning: pred_path does not exist: {pred_path}")
        
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        
        for classe in range(n_classes):
        
            pred_classe = (pred == classe).astype(np.uint8)
            sums[classe].append(pred_classe.sum())

    for classe in range(n_classes):
        df[f'somme_pixels_class{classe}'] = sums[classe]
    
    return df




# -- Main ----------------------------------------------------------------

def main():
    args = parse_args() 

    if args.config:
        cfg = importlib.import_module(args.config)
        print(f"[run_all] Using config: {args.config}")

    
    img_size = cfg.IMG_SIZE

    # Output directories
    os.makedirs(cfg.WEIGHTS_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)

    # Dataframes
    print("Loading and splitting data...")
    df_train, df_test = load_and_split_sources(cfg)
    #df_test = df_test.iloc[:12000]
    df_test = add_sums(df_test, cfg.N_CLASSES)

    # Generators
    if cfg.DIMENSION == "3D":
        from qc4bias.QC.TrainQC.qc_generator_3D import QCGenerator
    else:
        from qc4bias.QC.TrainQC.qc_generator_2D import QCGenerator
    
    
    print(args, img_size, cfg)
    gen_train = QCGenerator(
        df=df_train,
        n_classes=cfg.N_CLASSES,
        img_size=img_size,
        batch_size=cfg.BATCH_SIZE,
        augment=True,
        p_zero_image=cfg.P_ZERO_IMAGE,
        primary_class=cfg.PRIMARY_CLASS,
        dsc_min_for_crop=cfg.DSC_MIN_FOR_CROP,
        steps_per_epoch=cfg.STEPS_PER_EPOCH,
        synth_gmm_cfg=cfg.SYNTH_GMM,
        slice_position=cfg.POSITIONAL_ENCODING,
    )

    val_steps = max(50, len(df_test) // cfg.BATCH_SIZE)
    
    gen_val = QCGenerator(
        df=df_test,
        n_classes=cfg.N_CLASSES,
        img_size=img_size,
        batch_size=cfg.BATCH_SIZE,
        augment=False,
        p_zero_image=0.0,
        steps_per_epoch=val_steps,
        slice_position=cfg.POSITIONAL_ENCODING,
    )

    # Model
    positional_enc = getattr(cfg, 'POSITIONAL_ENCODING', False)
    model = build_model(cfg.N_CLASSES, img_size, positional_enc)
    model = compile_model(model, lr=cfg.LEARNING_RATE, decay=cfg.LR_DECAY)
    
    # Callbacks
    best_path = os.path.join(cfg.WEIGHTS_DIR, f'{cfg.MODEL_NAME}_best.keras')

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
        # tf.keras.callbacks.EarlyStopping(
        #     monitor='val_loss',
        #     patience=30,
        #     restore_best_weights=True,
        #     verbose=1,
        # ),
    ]

    # Training
    print(f"\nTraining: {cfg.N_EPOCHS} epochs x {cfg.STEPS_PER_EPOCH} steps...")
    history = model.fit(
        gen_train,
        epochs=cfg.N_EPOCHS,
        steps_per_epoch=cfg.STEPS_PER_EPOCH,
        validation_data=gen_val,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=2,
    )

    # # Save final model
    final_path = os.path.join(cfg.WEIGHTS_DIR, f'{cfg.MODEL_NAME}_final.keras')
    model.save(final_path)
    print(f"\nFinal model: {final_path}")
    print(f"Best model: {best_path}")

    save_training_curve(
        history,
        os.path.join(cfg.FIGURES_DIR, 'training_curve.png'),
    )

    # 2D evaluation
    print(f"\nEvaluating on test set ({len(df_test):,} rows)...")
    best_model = tf.keras.models.load_model(best_path)
    
    
    if not val_steps:
        val_steps = max(350, len(df_test) // cfg.BATCH_SIZE)

    gen_test = QCGenerator(
        df=df_test,
        n_classes=cfg.N_CLASSES,
        img_size=cfg.IMG_SIZE,
        batch_size=cfg.BATCH_SIZE,
        augment=False,
        p_zero_image=0.0,
        steps_per_epoch=val_steps,
        slice_position=cfg.POSITIONAL_ENCODING,
        idx_random=False,
    )
    
    # 2. Faire la prédiction sur le générateur test

    preds_test = best_model.predict(gen_test, verbose=1)
    print('Calculate MAE 2D and 3D...')
    evaluate_qc_model(cfg, preds_test, df_test, cfg.N_CLASSES)


    

if __name__ == '__main__':
    main()
