"""
Architecture nnU-Net-style pour le modèle QC (TensorFlow/Keras).

Paramètres d'architecture issus de la planification nnU-Net v2 sur les ROI ACDC
128×128 (spacing ~1.48 mm) :
  - 6 stages encodeur (5 downsamplings × 2)
  - features_per_stage = [32, 64, 128, 256, 512, 512]
  - conv 3×3, 2 blocs par stage, InstanceNorm (BN en pratique Keras), LeakyReLU
  - 5 stages décodeur avec skip connections
  - Tête de régression : GlobalAvgPool → Dense(2*n_classes, sigmoid)

Interface identique à build_qc_model() :
  Entrée  : (128, 128, n_classes + 1)
  Sortie  : 2 × n_classes valeurs sigmoid
             [dc_class0..N, mvsf_class0..N]
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses


# Paramètres nnunetv2 calculés par get_nnunet_plan.py (spacing ACDC 1.48 mm)
_FEATURES_PER_STAGE   = [32, 64, 128, 256, 512, 512]
_POOL_STRIDES         = [None, 2, 2, 2, 2, 2]   # None = pas de pool au stage 0
_N_CONV_PER_STAGE_ENC = 2
_N_CONV_PER_STAGE_DEC = 2


def _conv_bn_lrelu(x, filters: int, kernel_size: int = 3):
    """Conv2D + BatchNorm + LeakyReLU (nnunetv2 utilise InstanceNorm, on garde BN)."""
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.01)(x)
    return x


def _encoder_stage(x, filters: int, stride: int | None, n_convs: int):
    """
    Un stage de l'encodeur :
      - n_convs blocs ConvBNLReLU
      - MaxPool2D si stride est donné
    Retourne (feature_map_après_convs, feature_map_après_pool).
    """
    for _ in range(n_convs):
        x = _conv_bn_lrelu(x, filters)
    skip = x
    if stride is not None:
        x = layers.MaxPooling2D(pool_size=stride, strides=stride)(x)
    return x, skip


def _decoder_stage(x, skip, filters: int, stride: int, n_convs: int):
    """
    Un stage du décodeur :
      - Upsample bilinéaire (ou Conv2DTranspose)
      - Concatenation avec le skip
      - n_convs blocs ConvBNLReLU
    """
    x = layers.UpSampling2D(size=stride, interpolation='bilinear')(x)
    x = layers.Concatenate()([x, skip])
    for _ in range(n_convs):
        x = _conv_bn_lrelu(x, filters)
    return x


def build_qc_nnunet(
    n_classes: int = 5,
    features_per_stage: list[int] | None = None,
    pool_strides: list[int | None] | None = None,
    n_conv_enc: int = _N_CONV_PER_STAGE_ENC,
    n_conv_dec: int = _N_CONV_PER_STAGE_DEC,
) -> tf.keras.Model:
    """
    U-Net de régression QC, architecture nnU-Net v2 (2D, Keras).

    Parameters
    ----------
    n_classes : int
        Nombre de classes de segmentation.
    features_per_stage : list[int] | None
        Features par stage (défaut : valeurs nnunetv2 ACDC 128×128).
    pool_strides : list[int | None] | None
        Stride de pooling par stage (None = pas de pool). Longueur = n_stages.
    n_conv_enc : int
        Nombre de blocs conv par stage encodeur.
    n_conv_dec : int
        Nombre de blocs conv par stage décodeur.

    Returns
    -------
    tf.keras.Model (non compilé)
    """
    if features_per_stage is None:
        features_per_stage = _FEATURES_PER_STAGE
    if pool_strides is None:
        pool_strides = _POOL_STRIDES

    n_stages    = len(features_per_stage)
    img_shape   = (128, 128, n_classes + 1)   # image + masque one-hot
    n_outputs   = 2 * n_classes

    inputs = layers.Input(shape=img_shape, name='input')

    # ── Encodeur ──────────────────────────────────────────────────────────────
    x = inputs
    skips = []
    for stage_idx in range(n_stages):
        stride = pool_strides[stage_idx]
        x, skip = _encoder_stage(x, features_per_stage[stage_idx], stride, n_conv_enc)
        skips.append(skip)
    # x est maintenant le bottleneck

    # ── Décodeur ──────────────────────────────────────────────────────────────
    # On remonte depuis le bottleneck vers la pleine résolution.
    # A chaque étape i (de n_stages-1 à 1) :
    #   - x (à résolution du stage i+1) est upsampleé par pool_strides[i]
    #   - on concatene avec skips[i] (créé avant pooling du stage i, même résolution)
    #   - features du décodeur = features du stage i-1 (stage d'arrivée)
    for i in range(n_stages - 1, 0, -1):
        if pool_strides[i] is None:
            continue
        dec_filters = features_per_stage[i - 1]
        x = _decoder_stage(x, skips[i], dec_filters, pool_strides[i], n_conv_dec)

    # ── Tête de régression ────────────────────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(n_outputs, activation='sigmoid', name='qc_scores')(x)
    outputs = layers.Reshape((1, 1, n_outputs), name='reshape')(x)  # (batch,1,1,2n) — même format que le modèle legacy

    model = models.Model(inputs=inputs, outputs=outputs, name='QC_NNUNet')
    return model


def compile_model(
    model: tf.keras.Model,
    lr: float    = 1e-3,
    decay: float = 1e-5,
) -> tf.keras.Model:
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr, decay=decay),
        loss=losses.MeanSquaredError(),
        metrics=[losses.MeanSquaredError()],
    )
    return model


def count_params(model: tf.keras.Model) -> dict:
    """Retourne le nombre de paramètres (total, entraînables, non-entraînables)."""
    total        = model.count_params()
    trainable    = sum(tf.size(w).numpy() for w in model.trainable_weights)
    non_trainable = total - trainable
    return {
        'total':         total,
        'trainable':     trainable,
        'non_trainable': non_trainable,
    }


def print_model_summary(model: tf.keras.Model) -> None:
    stats = count_params(model)
    print(f"\n  Modèle           : {model.name}")
    print(f"  Paramètres total : {stats['total']:,}")
    print(f"    Entraînables   : {stats['trainable']:,}")
    print(f"    Figés          : {stats['non_trainable']:,}")


if __name__ == '__main__':
    import sys

    n_classes = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    from qc_model import build_qc_model

    print("\n══ Comparaison des architectures ══")

    legacy = build_qc_model(n_classes=n_classes)
    print_model_summary(legacy)

    nnunet = build_qc_nnunet(n_classes=n_classes)
    print_model_summary(nnunet)
