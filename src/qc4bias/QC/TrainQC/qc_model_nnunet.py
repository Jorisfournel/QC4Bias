"""
nnU-Net-style QC regression model (TensorFlow/Keras).

Architecture parameters from nnU-Net v2 planning:
  - 6 encoder stages (5 downsamplings x 2)
  - features_per_stage = [32, 64, 128, 256, 512, 512]
  - Conv 3x3, 2 blocks per stage, BatchNorm, LeakyReLU
  - 5 decoder stages with skip connections
  - Regression head: GlobalAvgPool -> Dense(2*n_classes, sigmoid)

Interface matches build_qc_model():
  Input  : (img_size, img_size, n_classes + 1)
  Output : (1, 1, 2 * n_classes) sigmoid values
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses


_FEATURES_PER_STAGE   = [32, 64, 128, 256, 512, 512]
_POOL_STRIDES         = [None, 2, 2, 2, 2, 2]
_N_CONV_PER_STAGE_ENC = 2
_N_CONV_PER_STAGE_DEC = 2


def _conv_bn_lrelu(x, filters: int, kernel_size: int = 3):
    """Conv2D + BatchNorm + LeakyReLU."""
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.01)(x)
    return x


def _encoder_stage(x, filters: int, stride: int | None, n_convs: int):
    for _ in range(n_convs):
        x = _conv_bn_lrelu(x, filters)
    skip = x
    if stride is not None:
        x = layers.MaxPooling2D(pool_size=stride, strides=stride)(x)
    return x, skip


def _decoder_stage(x, skip, filters: int, stride: int, n_convs: int):
    x = layers.UpSampling2D(size=stride, interpolation='bilinear')(x)
    x = layers.Concatenate()([x, skip])
    for _ in range(n_convs):
        x = _conv_bn_lrelu(x, filters)
    return x


def build_qc_nnunet(
    n_classes: int = 5,
    img_size: int = 128,
    features_per_stage: list[int] | None = None,
    pool_strides: list[int | None] | None = None,
    n_conv_enc: int = _N_CONV_PER_STAGE_ENC,
    n_conv_dec: int = _N_CONV_PER_STAGE_DEC,
    positional_encoding: bool = False,
) -> tf.keras.Model:
    """
    nnU-Net-style QC regression model.

    Parameters
    ----------
    n_classes : int
        Number of segmentation classes.
    img_size : int
        Spatial resolution (img_size x img_size).
    positional_encoding : bool
        If True, add a scalar slice-position input at the bottleneck.
    """
    if features_per_stage is None:
        features_per_stage = _FEATURES_PER_STAGE
    if pool_strides is None:
        pool_strides = _POOL_STRIDES

    n_stages  = len(features_per_stage)
    img_shape = (img_size, img_size, n_classes + 1)
    n_outputs = 2 * n_classes

    inputs = layers.Input(shape=img_shape, name='image_mask')

    # -- Encoder ---------------------------------------------------------
    x = inputs
    skips = []
    for stage_idx in range(n_stages):
        stride = pool_strides[stage_idx]
        x, skip = _encoder_stage(x, features_per_stage[stage_idx], stride, n_conv_enc)
        skips.append(skip)

    # -- Optional positional encoding ------------------------------------
    model_inputs = [inputs]
    if positional_encoding:
        pos_input = layers.Input(shape=(1,), name='slice_position')
        model_inputs.append(pos_input)
        center_h = x.shape[1]
        center_w = x.shape[2]
        pos_emb = layers.Dense(64, activation='relu')(pos_input)
        pos_emb = layers.Dense(int(center_h) * int(center_w), activation='relu')(pos_emb)
        pos_emb = layers.Reshape((int(center_h), int(center_w), 1))(pos_emb)
        x = layers.Concatenate()([x, pos_emb])
        x = _conv_bn_lrelu(x, features_per_stage[-1])

    # -- Decoder ---------------------------------------------------------
    for i in range(n_stages - 1, 0, -1):
        if pool_strides[i] is None:
            continue
        dec_filters = features_per_stage[i - 1]
        x = _decoder_stage(x, skips[i], dec_filters, pool_strides[i], n_conv_dec)

    # -- Regression head -------------------------------------------------
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(n_outputs, activation='sigmoid', name='qc_scores')(x)
    outputs = layers.Reshape((1, 1, n_outputs), name='reshape')(x)

    model = models.Model(inputs=model_inputs, outputs=outputs, name='QC_NNUNet')
    return model


def compile_model(
    model: tf.keras.Model,
    lr: float = 1e-3,
    decay: float = 1e-5,
) -> tf.keras.Model:
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr, decay=decay),
        loss=losses.MeanSquaredError(),
        metrics=[losses.MeanSquaredError()],
    )
    return model


def count_params(model: tf.keras.Model) -> dict:
    """Return parameter counts (total, trainable, non-trainable)."""
    total = model.count_params()
    trainable = sum(tf.size(w).numpy() for w in model.trainable_weights)
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable,
    }


if __name__ == '__main__':
    import sys

    n_classes = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    from qc_model import build_qc_model

    print("\n== Architecture comparison ==")

    legacy = build_qc_model(n_classes=n_classes)
    lp = count_params(legacy)
    print(f"  Legacy  : {lp['total']:,} params ({lp['trainable']:,} trainable)")

    nnunet = build_qc_nnunet(n_classes=n_classes)
    np_ = count_params(nnunet)
    print(f"  NNUNet  : {np_['total']:,} params ({np_['trainable']:,} trainable)")
