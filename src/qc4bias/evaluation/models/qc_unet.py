"""
Legacy QC U-Net model (inference-time wrapper).

This module provides get_QC_unet() for backward compatibility with existing
evaluation code. Internally delegates to QC/TrainQC/qc_model.build_qc_model().
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers import PReLU


def get_QC_unet(n_classes=3, k=40, img_size=128, seg_proxy=False, weights_path=None):
    """
    Build the legacy QC U-Net and optionally load weights.

    Parameters
    ----------
    n_classes : int
        Number of segmentation classes.
    k : int
        Base number of filters.
    img_size : int
        Spatial resolution (img_size x img_size).
    seg_proxy : bool
        Whether to use segmentation proxy.
    weights_path : str or None
        Path to .h5 weights file. If None, returns model without weights.
    """
    img_shape = (img_size, img_size, n_classes + 1)

    def conv_block(input_tensor, num_filters):
        encoder = layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
        encoder = layers.BatchNormalization()(encoder)
        encoder = PReLU()(encoder)
        encoder = layers.Conv2D(num_filters, (3, 3), padding='same')(encoder)
        encoder = layers.BatchNormalization()(encoder)
        encoder = PReLU()(encoder)
        return encoder

    def encoder_block(input_tensor, num_filters):
        encoder = conv_block(input_tensor, num_filters)
        encoder_pool = layers.MaxPooling2D((2, 2), strides=(2, 2))(encoder)
        return encoder_pool, encoder

    def decoder_block(input_tensor, concat_tensor, num_filters):
        decoder = layers.Conv2DTranspose(num_filters, (2, 2), strides=(2, 2),
                                         padding='same')(input_tensor)
        decoder = layers.concatenate([concat_tensor, decoder], axis=-1)
        decoder = layers.BatchNormalization()(decoder)
        decoder = PReLU()(decoder)
        decoder = layers.Conv2D(num_filters, (3, 3), padding='same')(decoder)
        decoder = layers.BatchNormalization()(decoder)
        decoder = PReLU()(decoder)
        decoder = layers.Conv2D(num_filters, (3, 3), padding='same')(decoder)
        decoder = layers.BatchNormalization()(decoder)
        decoder = PReLU()(decoder)
        return decoder

    inputs = layers.Input(shape=img_shape)

    encoder0_pool, encoder0 = encoder_block(inputs, k)
    encoder1_pool, encoder1 = encoder_block(encoder0_pool, k)
    encoder2_pool, encoder2 = encoder_block(encoder1_pool, 2*k)
    encoder3_pool, encoder3 = encoder_block(encoder2_pool, 4*k)
    encoder4_pool, encoder4 = encoder_block(encoder3_pool, 8*k)
    encoder4_pool = layers.Dropout(rate=0.9)(encoder4_pool)

    center = conv_block(encoder4_pool, 16*k)

    decoder4 = decoder_block(center, encoder4, 8*k)
    decoder4 = layers.Dropout(rate=0)(decoder4)
    decoder3 = decoder_block(decoder4, encoder3, 4*k)
    decoder2 = decoder_block(decoder3, encoder2, 2*k)

    up_decoder2 = layers.Conv2D(2*k, (1, 1))(decoder2)
    up_decoder2 = PReLU()(up_decoder2)
    up_decoder2 = layers.UpSampling2D(size=(2, 2))(up_decoder2)

    decoder1 = decoder_block(decoder2, encoder1, k)
    up_decoder1 = layers.Conv2D(2*k, (1, 1))(decoder1)
    up_decoder1 = PReLU()(up_decoder1)
    up_decoder1 = layers.Add()([up_decoder1, up_decoder2])
    up_decoder1 = layers.UpSampling2D(size=(2, 2))(up_decoder1)

    decoder0 = decoder_block(decoder1, encoder0, k)
    up_decoder0 = layers.Conv2D(2*k, (1, 1))(decoder0)
    up_decoder0 = PReLU()(up_decoder0)
    up_decoder0 = layers.Add()([up_decoder0, up_decoder1])

    if not seg_proxy:
        outputs = layers.GlobalAveragePooling2D()(up_decoder0)
        outputs = layers.Dense(n_classes * 2, activation='sigmoid',
                            name='predictions')(outputs)
        model_dc = models.Model(inputs=[inputs], outputs=[outputs])
    else:
        outputs_dsc = layers.AveragePooling2D(pool_size=(128,128))(up_decoder0)
        outputs_dsc = layers.Dense(n_classes * 2, activation='sigmoid', name='predictions')(outputs_dsc)

        outputs_seg = layers.Conv2D(n_classes, (1,1), activation='softmax', name='segmentation')(decoder0)

        model_dc = models.Model(inputs=[inputs], outputs=[outputs_dsc, outputs_seg])

    if weights_path is not None:
        model_dc.load_weights(weights_path)

    return model_dc
