import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.python.keras import backend as K
from glob import glob


img_shape = (128,128,6)
epochs = 150
inputs = layers.Input(shape=img_shape)

he = tf.compat.v1.keras.initializers.he_normal(seed=None)

img_shape = (128,128,8,6)

from tensorflow.python.keras.layers.advanced_activations import PReLU

def conv_block(input_tensor, num_filters):
    encoder = layers.Conv3D(num_filters, (3, 3, 3), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(input_tensor)
    encoder = layers.BatchNormalization()(encoder)    
    encoder = PReLU()(encoder)
    encoder = layers.Conv3D(num_filters, (3, 3, 3), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(encoder)
    encoder = layers.BatchNormalization()(encoder)
    encoder = PReLU()(encoder)
    return encoder

def encoder_block(input_tensor, num_filters):
    encoder = conv_block(input_tensor, num_filters)
    
    encoder_pool = layers.MaxPooling3D((2, 2, 1))(encoder)
    
    return encoder_pool, encoder

def decoder_block(input_tensor, concat_tensor, num_filters):
    decoder = layers.Conv3DTranspose(num_filters, (3, 3, 3), strides=(2, 2, 1), padding='same',
                               kernel_initializer=he, 
                          bias_initializer=he)(input_tensor)
    decoder = layers.concatenate([concat_tensor, decoder], axis=-1)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    decoder = layers.Conv3D(num_filters, (3, 3, 3), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(decoder)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    decoder = layers.Conv3D(num_filters, (3, 3, 3), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(decoder)
    decoder = layers.BatchNormalization()(decoder)
    decoder = PReLU()(decoder)
    return decoder
    
k = 40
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
decoder4 = layers.Dropout(rate=0.9)(decoder4)
#8

decoder3 = decoder_block(decoder4, encoder3, 4*k)
#16

decoder2 = decoder_block(decoder3, encoder2, 2*k)
#32
up_decoder2 = layers.Conv3D(2*k, (1,1,1))(decoder2)
up_decoder2 = PReLU()(up_decoder2)
up_decoder2 = layers.UpSampling3D(size=(2, 2, 1))(up_decoder2)

decoder1 = decoder_block(decoder2, encoder1, k)
#64
up_decoder1 = layers.Conv3D(2*k, (1,1,1))(decoder1)
up_decoder1 = PReLU()(up_decoder1)
up_decoder1 = layers.Add()([up_decoder1, up_decoder2])
up_decoder1 = layers.UpSampling3D(size=(2, 2, 1))(up_decoder1)

decoder0 = decoder_block(decoder1, encoder0, k)
#128
up_decoder0 = layers.Conv3D(2*k, (1,1,1))(decoder0)
up_decoder0 = PReLU()(up_decoder0)
up_decoder0 = layers.Add()([up_decoder0, up_decoder1])

outputs = layers.AveragePooling3D(pool_size=(128,128,8))(up_decoder0)
outputs = layers.Dense(5, activation='sigmoid', name='predictions')(outputs)
model_dc = models.Model(inputs=[inputs], outputs=[outputs])


model_dc.load_weights('Evaluation_3/Weights/model_dc3D_U.h5') 
