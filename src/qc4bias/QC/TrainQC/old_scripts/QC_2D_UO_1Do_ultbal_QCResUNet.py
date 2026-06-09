import os 
import zipfile
import functools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.image as mpimg
from PIL import Image
from keras.utils import to_categorical
import pickle
import PIL
import random
import gc
import cv2
from medpy.metric.binary import hd, dc, ravd

import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.python.keras import backend as K
from glob import glob

import SimpleITK as sitk
import scipy.ndimage as snd

os.environ["CUDA_VISIBLE_DEVICES"]="0" 

PATH_TO_X = 'datas/templates_adapthist/'
PATH_TO_PTRAIN = 'datas/QC/'

df_tot = pd.read_csv('df_2D_ultbal_APHM.csv')
bad_tar = df_tot[df_tot['names'] == 'Tar_Jea'] 
bad_tar['MMDS'] = bad_tar['model_folder'].apply(lambda el: True if 'MM_QCDS' in el else False)
bad_tar = bad_tar[bad_tar['MMDS'] == True]

df_tot = df_tot.drop(bad_tar.index)
import random

# Séparation train/test par nom de patient 
names_unique = df_tot['names'].unique()
random.shuffle(names_unique)

names_unique_noACDC = [name for name in names_unique if 'patient' not in name]

names_test = names_unique_noACDC[:35]
names_train = [name for name in names_unique if name not in names_test]

df_train = df_tot[df_tot['names'].isin(names_train)]
df_test = df_tot[df_tot['names'].isin(names_test)]
df_train = df_train.reset_index()
df_test = df_test.reset_index()

df_3D_train = pd.read_csv('df_train_3DQC.csv')
df_3D_test = pd.read_csv('df_test_3DQC.csv')

img_shape = (128, 128, 4)
epochs = 160

# ─────────────────────────────────────────────────────────────────────────────
# QCResUNet – architecture décrite dans le papier
# Encoder : ResNet-34 modifié (2D ici car les entrées sont 2D)
#   • BatchNorm remplacé par InstanceNorm (GroupNorm avec groups=1 en Keras)
#   • Spatial Dropout (p=0.3) dans chaque bloc résiduel
# Decoder : upsampling NN + skip-connections + blocs conv
# Attention ECA : corrélation features-decoder ↔ masque one-hot
# ─────────────────────────────────────────────────────────────────────────────

def instance_norm(x):
    """Instance Normalization manuelle via mean/variance par sample et canal."""
    mean, variance = tf.nn.moments(x, axes=[1, 2], keepdims=True)
    return (x - mean) / (tf.sqrt(variance) + 1e-6)


def spatial_dropout(x, rate=0.3):
    """Spatial Dropout 2D : met à zéro des canaux entiers."""
    return layers.SpatialDropout2D(rate=rate)(x)


# ── Bloc résiduel ResNet-34 ──────────────────────────────────────────────────

def resnet_residual_block(x, filters, stride=1):
    """
    Bloc résiduel standard ResNet-34 avec :
      - InstanceNorm à la place de BatchNorm
      - LeakyReLU
      - SpatialDropout2D (p=0.3)
    """
    shortcut = x

    # Première conv
    out = layers.Conv2D(filters, (3, 3), strides=stride, padding='same', use_bias=False)(x)
    out = instance_norm(out)
    out = layers.LeakyReLU()(out)

    # Deuxième conv
    out = layers.Conv2D(filters, (3, 3), strides=1, padding='same', use_bias=False)(out)
    out = instance_norm(out)

    # Spatial dropout sur les feature maps du bloc
    out = spatial_dropout(out, rate=0.3)

    # Projection du shortcut si nécessaire (changement de dimension)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), strides=stride, padding='same', use_bias=False)(shortcut)
        shortcut = instance_norm(shortcut)

    out = layers.Add()([out, shortcut])
    out = layers.LeakyReLU()(out)
    return out


def resnet34_encoder(inputs):
    """
    Encodeur ResNet-34 adapté en 2D.
    Retourne :
      - features encodées à chaque niveau (pour les skip-connections)
      - la sortie du Block 3 (features intermédiaires → entrée du décodeur)
      - la sortie du Block 4 (features finales → prédiction DSC/NSD)
    Structure ResNet-34 :
      Block 1 : 3×[64]   stride 2
      Block 2 : 4×[128]  stride 2
      Block 3 : 6×[256]  stride 2   ← entrée du décodeur
      Block 4 : 3×[512]  stride 2   ← prédiction DSC/NSD
    """
    skips = []

    # Couche initiale
    x = layers.Conv2D(64, (7, 7), strides=2, padding='same', use_bias=False)(inputs)
    x = instance_norm(x)
    x = layers.LeakyReLU()(x)
    skips.append(x)                         # skip 0 – 64×64

    x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)
    skips.append(x)                         # skip 1 – 32×32

    # Block 1 : 3 blocs, filters=64, pas de downsampling supplémentaire
    for _ in range(3):
        x = resnet_residual_block(x, 64, stride=1)
    skips.append(x)                         # skip 2 – 32×32

    # Block 2 : 4 blocs, filters=128, stride=2 au premier
    x = resnet_residual_block(x, 128, stride=2)
    for _ in range(3):
        x = resnet_residual_block(x, 128, stride=1)
    skips.append(x)                         # skip 3 – 16×16

    # Block 3 : 6 blocs, filters=256, stride=2 au premier → entrée décodeur
    x = resnet_residual_block(x, 256, stride=2)
    for _ in range(5):
        x = resnet_residual_block(x, 256, stride=1)
    block3_out = x                          # skip 4 – 8×8

    # Block 4 : 3 blocs, filters=512, stride=2 au premier → prédiction DSC/NSD
    x = resnet_residual_block(x, 512, stride=2)
    for _ in range(2):
        x = resnet_residual_block(x, 512, stride=1)
    block4_out = x                          # 4×4

    return skips, block3_out, block4_out


# ── Bloc décodeur ────────────────────────────────────────────────────────────

def decoder_conv_block(x, filters):
    """Deux blocs Conv → InstanceNorm → LeakyReLU."""
    x = layers.Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
    x = instance_norm(x)
    x = layers.LeakyReLU()(x)
    x = layers.Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
    x = instance_norm(x)
    x = layers.LeakyReLU()(x)
    return x


def decoder_block(x, skip, filters):
    """
    Upsampling (NN) × 2 + conv 1×1 + concaténation skip + deux blocs conv.
    """
    x = layers.UpSampling2D(size=(2, 2), interpolation='nearest')(x)
    x = layers.Conv2D(filters, (1, 1), padding='same')(x)
    x = layers.Concatenate()([x, skip])
    x = decoder_conv_block(x, filters)
    return x


# ── Module ECA (Efficient Channel Attention) ─────────────────────────────────

def eca_attention(x, seg_onehot, num_classes=3):
    """
    Attention ECA :
      1. Corrélation entre features du dernier niveau décodeur
         et le masque de segmentation one-hot.
      2. GlobalAveragePooling → Conv1D (1D conv sur les canaux) → Sigmoid.
      3. Application de l'attention sur x.
      4. Conv 1×1 finale → SEMs par classe tissulaire.

    x            : feature map du dernier niveau du décodeur [B, H, W, C]
    seg_onehot   : masque one-hot [B, H, W, num_classes]
    """
    C = int(x.shape[-1])

    # ── Projection du masque one-hot vers l'espace des features
    seg_proj = layers.Conv2D(C, (1, 1), padding='same')(seg_onehot)
    seg_proj = layers.LeakyReLU()(seg_proj)

    # ── Fusion features + masque projeté
    fused = layers.Multiply()([x, seg_proj])

    # ── Global Average Pooling → vecteur de canal [B, C]
    gap = layers.GlobalAveragePooling2D()(fused)      # [B, C]
    gap = layers.Reshape((C, 1))(gap)                  # [B, C, 1]

    # ── Conv1D à noyau k adaptatif (≈ log2(C) arrondi impair)
    k = int(np.ceil(np.log2(C)))
    k = k if k % 2 == 1 else k + 1
    attn = layers.Conv1D(1, kernel_size=k, padding='same', use_bias=False)(gap)  # [B, C, 1]
    attn = layers.Activation('sigmoid')(attn)
    attn = layers.Reshape((1, 1, C))(attn)             # [B, 1, 1, C]

    # ── Application de l'attention
    x_att = layers.Multiply()([x, attn])

    # ── Conv 1×1 → SEMs (une carte par classe)
    sem_out = layers.Conv2D(num_classes, (1, 1), padding='same', activation='sigmoid',
                            name='sem_output')(x_att)
    return sem_out


# ── Construction du modèle QCResUNet ─────────────────────────────────────────

def build_qcresunet(img_shape=(128, 128, 4), num_classes=3, num_metrics=6, lam=1.0):
    """
    Construit le QCResUNet.

    Sorties :
      - 'dsc_nsd_output' : vecteur [num_metrics] (DSC×3 + NSD×3 ou vol×3)
      - 'sem_output'     : carte d'erreur [H, W, num_classes]

    lam : paramètre de pondération λ dans la loss finale
          loss = MAE + λ * (DSC_loss + CE_loss)
    """
    inputs_img = layers.Input(shape=img_shape, name='image_input')
    # Masque de segmentation one-hot en entrée pour le module ECA
    inputs_seg = layers.Input(shape=(img_shape[0], img_shape[1], num_classes),
                              name='seg_onehot_input')

    # ── Encodeur ResNet-34
    skips, block3_out, block4_out = resnet34_encoder(inputs_img)
    # skips : [64×64@64, 32×32@64, 32×32@64, 16×16@128]
    # block3_out : 8×8@256   → entrée décodeur
    # block4_out : 4×4@512   → prédiction DSC/NSD

    # ── Tête de prédiction DSC / NSD (depuis block4)
    gap_dsc = layers.GlobalAveragePooling2D()(block4_out)
    dsc_nsd = layers.Dense(256, activation='relu')(gap_dsc)
    dsc_nsd = layers.Dropout(0.3)(dsc_nsd)
    dsc_nsd = layers.Dense(num_metrics, activation='sigmoid', name='dsc_nsd_output')(dsc_nsd)

    # ── Décodeur (depuis block3_out pour conserver les sémantiques universelles)
    # Les taux d'upsampling pour le cardiaque avec le dataset ACDC :
    #   [[1,2,2],[1,2,2],[1,2,2],[2,2,2]] → ici en 2D on applique les facteurs
    #   spatiaux uniquement : [2, 2, 2, 2] successifs.

    d4 = decoder_block(block3_out, skips[3], 128)   # 8×8   → 16×16  | skip[3] : 16×16@128 ✓
    d3 = decoder_block(d4,         skips[2], 64)    # 16×16 → 32×32  | skip[2] : 32×32@64  ✓
    d2 = decoder_block(d3,         skips[0], 64)    # 32×32 → 64×64  | skip[0] : 64×64@64  ✓

    # Remontée finale 64×64 → 128×128 (pas de skip disponible)
    d1 = layers.UpSampling2D(size=(2, 2), interpolation='nearest')(d2)
    d1 = layers.Conv2D(64, (1, 1), padding='same')(d1)
    d1 = decoder_conv_block(d1, 64)

    # ── Module ECA + sortie SEM
    sem_out = eca_attention(d1, inputs_seg, num_classes=num_classes)

    model = models.Model(
        inputs=[inputs_img, inputs_seg],
        outputs=[dsc_nsd, sem_out],
        name='QCResUNet'
    )
    return model


# ── Fonctions de perte ───────────────────────────────────────────────────────

def dice_loss_fn(y_true, y_pred, smooth=1e-6):
    """
    DSC loss (Drozdzal et al., 2016) :
      DSC_loss = -1/C * Σ_c  2*Σ_v(gt_c,v * pred_c,v)
                              / (Σ_v gt_c,v + Σ_v pred_c,v)
    """
    y_true_f = tf.reshape(y_true, [-1, tf.shape(y_true)[-1]])
    y_pred_f = tf.reshape(y_pred, [-1, tf.shape(y_pred)[-1]])
    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
    dsc = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f, axis=0) + tf.reduce_sum(y_pred_f, axis=0) + smooth
    )
    return tf.reduce_mean(dsc)


def ce_loss_fn(y_true, y_pred, epsilon=1e-7):
    """
    Cross-Entropy loss pixel-niveau, moyennée sur V et C.
    """
    y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
    ce = -tf.reduce_mean(y_true * tf.math.log(y_pred))
    return ce


def mae_loss_fn(y_true, y_pred):
    """MAE pour la prédiction de DSC/NSD."""
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def build_combined_loss(lam=1.0):
    """
    Retourne une fonction de loss totale :
      loss_total = MAE(dsc_nsd) + λ * (DSC_loss(sem) + CE_loss(sem))
    Compatible avec model.compile(loss=...) via un wrapper par sortie.
    """
    def dsc_nsd_loss(y_true, y_pred):
        return mae_loss_fn(y_true, y_pred)

    def sem_loss(y_true, y_pred):
        return lam * (dice_loss_fn(y_true, y_pred) + ce_loss_fn(y_true, y_pred))

    return dsc_nsd_loss, sem_loss


# ── Instanciation et compilation ─────────────────────────────────────────────

LAM = 1.0   # paramètre λ de pondération entre MAE et (DSC+CE)

model_dc = build_qcresunet(img_shape=img_shape, num_classes=3, num_metrics=6, lam=LAM)

dsc_nsd_loss, sem_loss = build_combined_loss(lam=LAM)

optimizer = optimizers.Adam(learning_rate=0.001, decay=1e-5)

model_dc.compile(
    optimizer=optimizer,
    loss={
        'dsc_nsd_output': dsc_nsd_loss,
        'sem_output':     sem_loss,
    },
    metrics={
        'dsc_nsd_output': tf.keras.metrics.MeanAbsoluteError(name='mae'),
        'sem_output':     tf.keras.metrics.MeanAbsoluteError(name='mae_sem'),
    }
)

model_dc.summary()

# ── Augmentation ─────────────────────────────────────────────────────────────

from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug
import imgaug as ia
import imgaug.augmenters as iaa

ia.seed(1)

seq = iaa.Sequential([
    iaa.Sometimes(0.5, iaa.Fliplr(1)),
    iaa.Sometimes(0.5, iaa.Flipud(1)),
    iaa.Sometimes(0.3, iaa.Crop(percent=(0.1), sample_independently=False)),
    iaa.Sometimes(0.5, iaa.Affine(
        scale={"x": (0.9, 1.1), "y": (0.9, 1.1)},
        rotate=(-25, 25))
    )], random_order=True)


# ── Utilitaires ───────────────────────────────────────────────────────────────

def one_hot(a, num_classes=3):
    return np.squeeze(np.eye(num_classes)[a.reshape(-1)])


def create_x(img, pred):
    """Construit le tenseur d'entrée [128,128,4] (image + masque one-hot 3ch)."""
    x = np.zeros((128, 128, 4))
    x[:, :, 0] = img / 65535
    x[:, :, 1:] = pred
    return x


# ── Générateur de batch ───────────────────────────────────────────────────────

def batch_generator_dc(mris, preds, values_all, batch_size=16):
    """
    Génère des batchs (inputs, outputs) pour QCResUNet.

    Entrées modèle  : [image_input (B,128,128,4), seg_onehot_input (B,128,128,3)]
    Sorties modèle  : [dsc_nsd_output (B,6),      sem_output (B,128,128,3)]

    La cible SEM est ici construite comme le masque one-hot (carte d'erreur
    binaire par classe : 0 = bonne segmentation, 1 = erreur). Dans le
    pipeline original, la vérité terrain SEM serait calculée à partir du
    GT vs prédiction ; on conserve le masque one-hot comme proxy.
    """
    while True:
        idx = np.random.randint(0, len(mris), batch_size)
        im = [cv2.imread(mris[i], -1) for i in idx]
        values = [values_all[i] for i in idx]

        pred = np.array([cv2.imread(preds[i], 0) for i in idx])
        pred[pred > 2] = 2

        for i in range(len(pred)):
            if values[i][1] > 0.65 and values[i][2] > 0.65:
                segmap = SegmentationMapsOnImage(pred[i], shape=pred[i].shape)
                resized_image, label = seq(image=im[i], segmentation_maps=segmap)
                label = label.get_arr()
                pred[i] = label
                im[i] = resized_image

        r = random.randint(0, 10)
        if r < 3:
            im = [np.zeros((128, 128), dtype=np.uint16)] * batch_size

        # Masques one-hot [B, 128, 128, 3]
        pred_onehot = np.array([one_hot(p).reshape(128, 128, 3) for p in pred])

        # Images + masques concaténés → entrée principale [B, 128, 128, 4]
        im_input = np.array([create_x(i, p) for (i, p) in zip(im, pred_onehot)])

        # Valeurs cibles DSC/NSD [B, 6]
        values_arr = np.array(values).reshape(batch_size, 6)

        # Sortie SEM cible [B, 128, 128, 3] : masque one-hot comme proxy
        sem_target = pred_onehot.copy()

        yield (
            {'image_input': im_input, 'seg_onehot_input': pred_onehot},
            {'dsc_nsd_output': values_arr, 'sem_output': sem_target}
        )


# ── Préparation des générateurs ───────────────────────────────────────────────

df = df_train.copy()
mris_train   = list(PATH_TO_X + df['suffix'])
preds_train  = list('datas/' + df['model_folder'] + df['suffix'])
d0, d1, d2   = df['dc_class0'], df['dc_class1'], df['dc_class2']
m0, m1, m2   = df['vol_class0'], df['vol_class1'], df['vol_class2']
values_train  = [(a, b, c, d, e, f) for (a, b, c, d, e, f) in zip(d0, d1, d2, m0, m1, m2)]
train_gen_dc = batch_generator_dc(mris_train, preds_train, values_train, batch_size=24)

df = df_test.copy()
mris_test    = list(PATH_TO_X + df['suffix'])
preds_test   = list('datas/' + df['model_folder'] + df['suffix'])
d0, d1, d2   = df['dc_class0'], df['dc_class1'], df['dc_class2']
m0, m1, m2   = df['vol_class0'], df['vol_class1'], df['vol_class2']
values_test   = [(a, b, c, d, e, f) for (a, b, c, d, e, f) in zip(d0, d1, d2, m0, m1, m2)]
valid_gen_dc = batch_generator_dc(mris_test, preds_test, values_test, batch_size=24)


# ── Entraînement ──────────────────────────────────────────────────────────────

save_model_path = 'poids/model_dc_2D_UO_ultbal_1Do_QCResUNet.hdf5'
cp = tf.keras.callbacks.ModelCheckpoint(
    filepath=save_model_path,
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

history_dc = model_dc.fit(
    train_gen_dc,
    epochs=epochs,
    steps_per_epoch=6000,
    validation_data=valid_gen_dc,
    validation_steps=len(df_test['suffix']) // 24,
    callbacks=[cp]
)

model_dc.save_weights("poids/model_dc_2D_UO_ultbal_1Do_QCResUNet.h5")


# ── TEST ──────────────────────────────────────────────────────────────────────

def batch_test_dc(x, y, batch_size=1):
    """Prépare un exemple de test pour QCResUNet."""
    mri  = PATH_TO_X + x
    pred = os.path.join('datas', y, x)

    pred_img = cv2.imread(pred, 0)
    pred_img[pred_img > 2] = 2
    im = cv2.imread(mri, -1)

    pred_onehot = one_hot(pred_img).reshape(128, 128, 3)
    im_input    = create_x(im, pred_onehot)

    im_input    = im_input.reshape(batch_size, 128, 128, 4)
    pred_onehot = pred_onehot.reshape(batch_size, 128, 128, 3)

    return im_input, pred_onehot


names_3D = set(df_test['model_folder'] + df_test['names'])
df_test['pred'] = df_test['model_folder'] + df_test['suffix']
df_test['pred'] = df_testest négative et qui diverge vers -∞, ce qui est un signe classique que la Dice loss n'est pas correctement borné['pred'].apply(lambda el: '_'.join(el.split('_')[:-1]))

dices = {}
from time import time

df_preds_2D = pd.DataFrame(
    columns=['ID', 'dc_class0', 'dc_class1', 'dc_class2', 'vol_class0', 'vol_class1', 'vol_class2']
)

t0 = time()

for name in names_3D:
    XuY = 0
    X   = 0
    Y   = 0
    patient = df_test[df_test['pred'] == name]

    for n, img in enumerate(patient['suffix']):
        im_input, seg_oh = batch_test_dc(
            list(patient['suffix'])[n],
            list(patient['model_folder'])[n],
            batch_size=1
        )

        # QCResUNet retourne [dsc_nsd_output, sem_output]
        pred_dsc_nsd, pred_sem = model_dc.predict(
            {'image_input': im_input, 'seg_onehot_input': seg_oh}
        )

        pred_dc   = pred_dsc_nsd[0][:3]   # DSC classes 0,1,2
        pred_mvsf = pred_dsc_nsd[0][3:]   # vol/NSD classes 0,1,2

        df_preds_2D = df_preds_2D.append({
            'ID':         name + '_' + list(patient['suffix'])[n].split('_')[-1],
            'dc_class0':  pred_dc[0],
            'dc_class1':  pred_dc[1],
            'dc_class2':  pred_dc[2],
            'vol_class0': pred_mvsf[0],
            'vol_class1': pred_mvsf[1],
            'vol_class2': pred_mvsf[2],
        }, ignore_index=True)

        mvsf = ((pred_mvsf * 2) - 1) * 2
        x = im_input[0, :, :, 1:].sum(axis=1).sum(axis=0)
        y = x * ((2 - mvsf) / (2 + mvsf))
        X   += x
        Y   += y
        XuY += pred_dc * (x + y)

    dices[name] = XuY / (X + Y)

processing_time = time() - t0

# ── Évaluation 2D ─────────────────────────────────────────────────────────────

df_preds = pd.DataFrame(
    columns=['back', 'myo', 'cav'],
    data=[list(dice) for dice in dices.values()],
    index=[name for name in dices.keys()]
)
df_preds = df_preds.sort_index().dropna()

df_label = df_3D_test
df_label['name'] = df_label['model_folder'] + df_label['names']
df_label.index   = df_label['name']
df_label = df_label.drop(['name'], axis=1).sort_index()

column_names = ['ID', 'dc0', 'dc1', 'dc2']
df_ae = pd.DataFrame(columns=column_names, dtype=object)

for name in df_label.index:
    if name in df_preds.index:
        df_ae.loc[name] = ['AE'] + list(
            np.abs(
                np.array(df_preds.loc[name]) -
                np.array(df_label.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])
            )
        )

df_label_2D = df_test.copy()
df_label_2D['name'] = df_label_2D['model_folder'] + df_label_2D['suffix']
df_label_2D.index   = df_label_2D['name']
df_label_2D = df_label_2D.drop(['name'], axis=1).sort_index()

df_ae_2D = pd.DataFrame(columns=column_names, dtype=object)
df_preds_2D.index = df_preds_2D.ID

for name in df_label_2D.index:
    if name in df_preds_2D.index:
        df_ae_2D.loc[name] = ['AE'] + list(
            np.abs(
                np.array(df_preds_2D.loc[name][['dc_class0', 'dc_class1', 'dc_class2']]) -
                np.array(df_label_2D.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])
            )
        )

df_ae_2D.to_csv('results/df_ae_2D_UO_ultbal_1Do_QCResUNet.csv')

# ── Évaluation 3D ─────────────────────────────────────────────────────────────

df_preds_3D = pd.DataFrame(
    columns=['back', 'myo', 'cav'],
    data=[list(dice) for dice in dices.values()],
    index=[name for name in dices.keys()]
)
df_preds_3D = df_preds_3D.sort_index().dropna()

df_label_3D = df_3D_test.copy()
df_label_3D['name'] = df_label_3D['model_folder'] + df_label_3D['names']
df_label_3D.index   = df_label_3D['name']
df_label_3D = df_label_3D.drop(['name'], axis=1).sort_index()

df_ae_3D = pd.DataFrame(columns=column_names, dtype=object)

for name in df_label_3D.index:
    if name in df_preds_3D.index:
        df_ae_3D.loc[name] = ['AE'] + list(
            np.abs(
                np.array(df_preds_3D.loc[name]) -
                np.array(df_label_3D.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])
            )
        )

df_ae_3D.to_csv('results/df_ae_3D2D_UO_ultbal_1Do_QCResUNet.csv')
