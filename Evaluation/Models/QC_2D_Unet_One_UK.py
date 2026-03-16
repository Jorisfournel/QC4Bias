import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.python.keras import backend as K
from glob import glob


img_shape = (128,128,4)
epochs = 150
inputs = layers.Input(shape=img_shape)

he = tf.compat.v1.keras.initializers.he_normal(seed=None)

from tensorflow.python.keras.layers.advanced_activations import PReLU

def conv_block(input_tensor, num_filters):
    encoder = layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    encoder = layers.BatchNormalization()(encoder)    
    encoder = PReLU()(encoder)
    encoder = layers.Conv2D(num_filters, (3,3), padding='same')(encoder)
    encoder = layers.BatchNormalization()(encoder)
    encoder = PReLU()(encoder)
    return encoder

def encoder_block(input_tensor, num_filters):
    encoder = conv_block(input_tensor, num_filters)
    
    encoder_pool = layers.MaxPooling2D((2, 2), strides=(2, 2))(encoder)
    
    return encoder_pool, encoder

def decoder_block(input_tensor, concat_tensor, num_filters):
    decoder = layers.Conv2DTranspose(num_filters, (2, 2), strides=(2, 2), padding='same')(input_tensor)
    decoder = layers.concatenate([concat_tensor, decoder], axis=-1)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    decoder = layers.Conv2D(num_filters, (3,3), padding='same')(decoder)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    decoder = layers.Conv2D(num_filters, (3,3), padding='same')(decoder)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    return decoder
    


def get_QC_unet(n_classes=3, k=40, img_shape=(128,128,4), weights_path='Evaluation_3/Weights/model_dc_2D_Unet_One_UK_DA.hdf5'):

    inputs = layers.Input(shape=img_shape)
    #128

    encoder0_pool, encoder0 = encoder_block(inputs, k)
    #64

    encoder1_pool, encoder1 = encoder_block(encoder0_pool, k)
#32

    encoder2_pool, encoder2 = encoder_block(encoder1_pool, 2*k)
#16

    encoder3_pool, encoder3 = encoder_block(encoder2_pool, 4*k)
#8

    encoder4_pool, encoder4 = encoder_block(encoder3_pool, 8*k)
    encoder4_pool = layers.Dropout(rate=0.9)(encoder4_pool)
#4

    center = conv_block(encoder4_pool, 16*k)
# center

    decoder4 = decoder_block(center, encoder4, 8*k)
    decoder4 = layers.Dropout(rate=0)(decoder4)
#8

    decoder3 = decoder_block(decoder4, encoder3, 4*k)
#16

    decoder2 = decoder_block(decoder3, encoder2, 2*k)
#32
    up_decoder2 = layers.Conv2D(2*k, (1,1))(decoder2)
    up_decoder2 = PReLU()(up_decoder2)
    up_decoder2 = layers.UpSampling2D(size=(2, 2))(up_decoder2)

    decoder1 = decoder_block(decoder2, encoder1, k)
#64
    up_decoder1 = layers.Conv2D(2*k, (1,1))(decoder1)
    up_decoder1 = PReLU()(up_decoder1)
    up_decoder1 = layers.Add()([up_decoder1, up_decoder2])
    up_decoder1 = layers.UpSampling2D(size=(2, 2))(up_decoder1)

    decoder0 = decoder_block(decoder1, encoder0, k)
#128
    up_decoder0 = layers.Conv2D(2*k, (1,1))(decoder0)
    up_decoder0 = PReLU()(up_decoder0)
    up_decoder0 = layers.Add()([up_decoder0, up_decoder1])

    outputs = layers.AveragePooling2D(pool_size=(128,128))(up_decoder0)
    outputs = layers.Dense(n_classes*2, activation='sigmoid', name='predictions')(outputs)
    model_dc = models.Model(inputs=[inputs], outputs=[outputs])
    
    if weights_path != None:
        model_dc.load_weights(weights_path) 
    
    return model_dc


