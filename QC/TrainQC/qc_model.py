"""
Architecture du modèle QC — identique à QC/Train_QC/QC_2D_UO_1Do_ultbal.py,
généralisée pour n_classes quelconque.

Entrée  : (128, 128, n_classes + 1)
            canal 0   = image IRM en niveaux de gris, normalisée [0, 1]
            canaux 1..n_classes = one-hot du masque prédit

Sortie  : 2 × n_classes valeurs sigmoid
            [dc_class0, ..., dc_class_{n-1},
             mvsf_class0, ..., mvsf_class_{n-1}]
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses


def build_qc_model(n_classes: int = 5, k: int = 45) -> tf.keras.Model:
    """
    U-Net de régression pour l'évaluation de la qualité de segmentation.

    Parameters
    ----------
    n_classes : int
        Nombre de classes de segmentation (default 5 pour BG/Myo/Tra/Cav/MP).
    k : int
        Nombre de filtres de base (default 45, identique à l'original).

    Returns
    -------
    tf.keras.Model compilé avec Adam + MSE.
    """
    img_shape   = (128, 128, n_classes + 1)   # grayscale + one-hot
    n_outputs   = 2 * n_classes               # dc × n_classes + mvsf × n_classes

    PReLU = layers.PReLU

    # ── Blocs ─────────────────────────────────────────────────────────────────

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

    # ── Encodeur ──────────────────────────────────────────────────────────────

    inputs = layers.Input(shape=img_shape)   # 128×128

    e0_pool, e0 = encoder_block(inputs,  k)      # → 64
    e1_pool, e1 = encoder_block(e0_pool, k)      # → 32
    e2_pool, e2 = encoder_block(e1_pool, 2*k)    # → 16
    e3_pool, e3 = encoder_block(e2_pool, 4*k)    # → 8
    e4_pool, e4 = encoder_block(e3_pool, 8*k)    # → 4
    e4_pool = layers.Dropout(rate=0.9)(e4_pool)

    center = conv_block(e4_pool, 16*k)

    # ── Décodeur ──────────────────────────────────────────────────────────────

    d4 = decoder_block(center, e4, 8*k)
    d4 = layers.Dropout(rate=0.9)(d4)           # 8×8

    d3 = decoder_block(d4, e3, 4*k)             # 16×16
    d2 = decoder_block(d3, e2, 2*k)             # 32×32

    # Connexions latérales multi-échelle (identiques à l'original)
    up2 = layers.Conv2D(2*k, (1, 1))(d2)
    up2 = PReLU()(up2)
    up2 = layers.UpSampling2D(size=(2, 2))(up2)

    d1 = decoder_block(d2, e1, k)               # 64×64
    up1 = layers.Conv2D(2*k, (1, 1))(d1)
    up1 = PReLU()(up1)
    up1 = layers.Add()([up1, up2])
    up1 = layers.UpSampling2D(size=(2, 2))(up1)

    d0 = decoder_block(d1, e0, k)               # 128×128
    up0 = layers.Conv2D(2*k, (1, 1))(d0)
    up0 = PReLU()(up0)
    up0 = layers.Add()([up0, up1])

    # ── Tête de régression ────────────────────────────────────────────────────

    outputs = layers.AveragePooling2D(pool_size=(128, 128))(up0)
    outputs = layers.Dense(
        n_outputs, activation='sigmoid', name='qc_scores'
    )(outputs)

    model = models.Model(inputs=[inputs], outputs=[outputs], name='QC_UNet')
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
