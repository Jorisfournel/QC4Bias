"""
QC U-Net regression model for segmentation quality estimation.

Input  : (img_size, img_size, n_classes + 1)
           channel 0 = grayscale image normalised to [0, 1]
           channels 1..n_classes = one-hot predicted mask

Output : (1, 1, 2 * n_classes) sigmoid values
           [dc_class0, ..., dc_class_{n-1},
            mvsf_class0, ..., mvsf_class_{n-1}]
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses


def build_qc_model(
    n_classes: int = 5,
    k: int = 45,
    img_size: int = 128,
    positional_encoding: bool = False,
) -> tf.keras.Model:
    """
    U-Net regression model for QC score prediction.

    Parameters
    ----------
    n_classes : int
        Number of segmentation classes.
    k : int
        Base number of filters.
    img_size : int
        Spatial resolution of input images (img_size x img_size).
    positional_encoding : bool
        If True, add a scalar slice-position input concatenated at the bottleneck.

    Returns
    -------
    tf.keras.Model (not compiled).
    """
    img_shape = (img_size, img_size, n_classes + 1)
    n_outputs = 2 * n_classes

    PReLU = layers.PReLU

    def conv_block(x, filters):
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = PReLU()(x)
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = PReLU()(x)
        return x

    def encoder_block(x, filters):
        skip = conv_block(x, filters)
        pool = layers.MaxPooling2D((2, 2), strides=(2, 2))(skip)
        return pool, skip

    def decoder_block(x, skip, filters):
        x = layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding='same')(x)
        x = layers.concatenate([skip, x], axis=-1)
        x = layers.BatchNormalization()(x)
        x = PReLU()(x)
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = PReLU()(x)
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = PReLU()(x)
        return x

    # -- Encoder ---------------------------------------------------------
    inputs = layers.Input(shape=img_shape, name='image_mask')

    e0_pool, e0 = encoder_block(inputs,  k)
    e1_pool, e1 = encoder_block(e0_pool, k)
    e2_pool, e2 = encoder_block(e1_pool, 2*k)
    e3_pool, e3 = encoder_block(e2_pool, 4*k)
    e4_pool, e4 = encoder_block(e3_pool, 8*k)
    e4_pool = layers.Dropout(rate=0.9)(e4_pool)

    center = conv_block(e4_pool, 16*k)

    # -- Optional positional encoding ------------------------------------
    model_inputs = [inputs]
    if positional_encoding:
        pos_input = layers.Input(shape=(1,), name='slice_position')
        model_inputs.append(pos_input)
        # Expand position to spatial dims matching center
        center_shape = center.shape[1:3]  # (H, W) at bottleneck
        pos_emb = layers.Dense(16, activation='relu')(pos_input)
        pos_emb = layers.Dense(int(center_shape[0]) * int(center_shape[1]),
                               activation='relu')(pos_emb)
        pos_emb = layers.Reshape((int(center_shape[0]),
                                  int(center_shape[1]), 1))(pos_emb)
        center = layers.Concatenate()([center, pos_emb])
        center = layers.Conv2D(16*k, (1, 1), padding='same')(center)
        center = layers.BatchNormalization()(center)
        center = PReLU()(center)

    # -- Decoder ---------------------------------------------------------
    d4 = decoder_block(center, e4, 8*k)
    d4 = layers.Dropout(rate=0.9)(d4)

    d3 = decoder_block(d4, e3, 4*k)
    d2 = decoder_block(d3, e2, 2*k)

    # Multi-scale lateral connections
    up2 = layers.Conv2D(2*k, (1, 1))(d2)
    up2 = PReLU()(up2)
    up2 = layers.UpSampling2D(size=(2, 2))(up2)

    d1 = decoder_block(d2, e1, k)
    up1 = layers.Conv2D(2*k, (1, 1))(d1)
    up1 = PReLU()(up1)
    up1 = layers.Add()([up1, up2])
    up1 = layers.UpSampling2D(size=(2, 2))(up1)

    d0 = decoder_block(d1, e0, k)
    up0 = layers.Conv2D(2*k, (1, 1))(d0)
    up0 = PReLU()(up0)
    up0 = layers.Add()([up0, up1])

    # -- Regression head -------------------------------------------------
    outputs = layers.GlobalAveragePooling2D()(up0)
    outputs = layers.Dense(n_outputs, activation='sigmoid', name='qc_scores')(outputs)
    outputs = layers.Reshape((1, 1, n_outputs))(outputs)

    model = models.Model(inputs=model_inputs, outputs=[outputs], name='QC_UNet')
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
