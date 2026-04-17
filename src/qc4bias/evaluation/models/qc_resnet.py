"""
QC ResNet regression model.

3 residual blocks at increasing scales -> GlobalAveragePooling2D ->
Dense(2*n_classes, sigmoid).
"""

import tensorflow as tf
from tensorflow.keras import layers, models

he = tf.keras.initializers.HeNormal(seed=None)


def _residual_block(inputs, k, ker):
    inputs = layers.BatchNormalization()(inputs)

    layer = layers.Conv2D(k[0], (1, 1), padding='same',
                          kernel_initializer=he, bias_initializer=he)(inputs)
    layer = layers.Activation('relu')(layer)
    layer = layers.BatchNormalization()(layer)
    layer1 = layers.Conv2D(k[1], (ker[0], ker[1]), padding='same',
                           kernel_initializer=he, bias_initializer=he)(layer)
    layer = layers.Activation('relu')(layer1)
    layer = layers.Conv2D(k[2], (1, 1), padding='same',
                          kernel_initializer=he, bias_initializer=he)(layer)
    layer = layers.Activation('relu')(layer)
    layer = layers.BatchNormalization()(layer)
    proj = layers.Conv2D(k[2], (1, 1), padding='same',
                         kernel_initializer=he, bias_initializer=he)(inputs)
    proj = layers.Activation('relu')(proj)
    layer = layers.Add()([layer, proj])
    return layer


def get_QC_resnet(n_classes=5, k=20, img_size=128, weights_path=None):
    """
    Build QC ResNet and optionally load weights.

    Parameters
    ----------
    n_classes : int
        Number of segmentation classes.
    k : int
        Base number of filters.
    img_size : int
        Spatial resolution (img_size x img_size).
    weights_path : str or None
        Path to .h5 weights. If None, returns model without weights.
    """
    img_shape = (img_size, img_size, n_classes + 1)

    inputs = layers.Input(shape=img_shape)

    conv2_1 = _residual_block(inputs, [k, k, 4*k], [3, 3, 3])
    conv2_2 = _residual_block(conv2_1, [k, k, 4*k], [3, 3, 3])
    conv2_3 = _residual_block(conv2_2, [k, k, 4*k], [3, 3, 3])

    conv3_1 = layers.MaxPooling2D((2, 2))(conv2_3)
    conv3_1 = _residual_block(conv3_1, [2*k, 2*k, 8*k], [3, 3, 3])
    conv3_2 = _residual_block(conv3_1, [2*k, 2*k, 8*k], [3, 3, 3])
    conv3_3 = _residual_block(conv3_2, [2*k, 2*k, 8*k], [3, 3, 3])
    conv3_4 = _residual_block(conv3_3, [2*k, 2*k, 8*k], [3, 3, 3])

    conv4_1 = layers.MaxPooling2D((2, 2))(conv3_4)
    conv4_1 = _residual_block(conv4_1, [4*k, 4*k, 16*k], [3, 3, 3])
    conv4_2 = _residual_block(conv4_1, [4*k, 4*k, 16*k], [3, 3, 3])
    conv4_3 = _residual_block(conv4_2, [4*k, 4*k, 16*k], [3, 3, 3])
    conv4_4 = _residual_block(conv4_3, [4*k, 4*k, 16*k], [3, 3, 3])
    conv4_5 = _residual_block(conv4_4, [4*k, 4*k, 16*k], [3, 3, 3])
    conv4_6 = _residual_block(conv4_5, [4*k, 4*k, 16*k], [3, 3, 3])

    conv5_1 = layers.MaxPooling2D((2, 2))(conv4_6)
    conv5_1 = _residual_block(conv5_1, [4*k, 4*k, 16*k], [3, 3, 3])
    conv5_2 = _residual_block(conv5_1, [4*k, 4*k, 16*k], [3, 3, 3])
    conv5_3 = _residual_block(conv5_2, [4*k, 4*k, 16*k], [3, 3, 3])

    pool = layers.GlobalAveragePooling2D()(conv5_3)
    outputs = layers.Dense(n_classes * 2, activation='sigmoid',
                           name='predictions')(pool)
    model_dc = models.Model(inputs=[inputs], outputs=[outputs])

    if weights_path is not None:
        model_dc.load_weights(weights_path)

    return model_dc
