"""
3D QC U-Net regression model for volumetric segmentation quality estimation.

Input  : (depth, img_size, img_size, n_classes + 1)
           channel 0 = grayscale volume normalised to [0, 1]
           channels 1..n_classes = one-hot predicted mask

Output : (1, 1, 1, 2 * n_classes) sigmoid values
           [dc_class0, ..., dc_class_{n-1},
            mvsf_class0, ..., mvsf_class_{n-1}]

The volume (image + mask) is resized to (depth, img_size, img_size)
before being fed to the model.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses


def _conv3d_block(x, filters):
    """Two Conv3D + BN + LeakyReLU blocks."""
    x = layers.Conv3D(filters, (3, 3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.01)(x)
    x = layers.Conv3D(filters, (3, 3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.01)(x)
    return x


def _encoder3d(x, filters):
    skip = _conv3d_block(x, filters)
    pool = layers.MaxPooling3D((2, 2, 2), strides=(2, 2, 2))(skip)
    return pool, skip


def _decoder3d(x, skip, filters):
    x = layers.UpSampling3D(size=(2, 2, 2))(x)
    # Crop upsampled tensor if it's larger than skip due to rounding
    x = layers.Cropping3D(cropping=_crop_diff(x, skip))(x)
    x = layers.Concatenate()([x, skip])
    x = _conv3d_block(x, filters)
    return x


def _crop_diff(upsampled, skip):
    """Compute cropping needed so upsampled matches skip's spatial dims."""
    # Returns ((d_front, d_back), (h_top, h_bot), (w_left, w_right))
    diffs = []
    for i in range(1, 4):  # dims 1,2,3 are depth, height, width
        up_dim = upsampled.shape[i]
        sk_dim = skip.shape[i]
        if up_dim is None or sk_dim is None:
            diffs.append((0, 0))
        else:
            diff = up_dim - sk_dim
            diffs.append((0, max(0, diff)))
    return tuple(diffs)


def build_qc_model_3d(
    n_classes: int = 3,
    img_size: int = 128,
    depth: int = 64,
    k: int = 16,
) -> tf.keras.Model:
    """
    3D U-Net regression model for volumetric QC score prediction.

    Parameters
    ----------
    n_classes : int
        Number of segmentation classes.
    img_size : int
        Spatial resolution per slice (img_size x img_size).
    depth : int
        Number of depth slices (volumes are resized to this).
    k : int
        Base number of filters (lower than 2D due to memory).

    Returns
    -------
    tf.keras.Model (not compiled).
    """
    vol_shape = (depth, img_size, img_size, n_classes + 1)
    n_outputs = 2 * n_classes

    inputs = layers.Input(shape=vol_shape, name='volume_mask')

    # -- Encoder (4 stages) ----------------------------------------------
    e0_pool, e0 = _encoder3d(inputs,  k)       # depth/2
    e1_pool, e1 = _encoder3d(e0_pool, 2*k)     # depth/4
    e2_pool, e2 = _encoder3d(e1_pool, 4*k)     # depth/8
    e3_pool, e3 = _encoder3d(e2_pool, 8*k)     # depth/16
    e3_pool = layers.Dropout(rate=0.5)(e3_pool)

    center = _conv3d_block(e3_pool, 16*k)

    # -- Decoder ---------------------------------------------------------
    d3 = _decoder3d(center, e3, 8*k)
    d3 = layers.Dropout(rate=0.5)(d3)
    d2 = _decoder3d(d3, e2, 4*k)
    d1 = _decoder3d(d2, e1, 2*k)
    d0 = _decoder3d(d1, e0, k)

    # -- Regression head -------------------------------------------------
    x = layers.GlobalAveragePooling3D()(d0)
    x = layers.Dense(n_outputs, activation='sigmoid', name='qc_scores')(x)
    outputs = layers.Reshape((1, 1, 1, n_outputs))(x)

    model = models.Model(inputs=[inputs], outputs=[outputs], name='QC_UNet_3D')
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


if __name__ == '__main__':
    model = build_qc_model_3d(n_classes=3, img_size=64, depth=32, k=8)
    model.summary()
