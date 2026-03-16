
import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.python.keras import backend as K
from glob import glob


img_shape = (128,128,6)
epochs = 150
inputs = layers.Input(shape=img_shape)

import tensorflow as tf
he = tf.keras.initializers.he_normal(seed=None)

def Residual_Block(inputs, k, ker):
    inputs = layers.BatchNormalization()(inputs)
    
    layer = layers.Conv2D(k[0], (1, 1), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(inputs)
    #layer = layers.BatchNormalization()(layer)
    layer = layers.Activation('relu')(layer)
    layer = layers.BatchNormalization()(layer)
    layer1 = layers.Conv2D(k[1], (ker[0], ker[1]), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(layer)
    #layer = layers.BatchNormalization()(layer)
    layer = layers.Activation('relu')(layer1)
    layer = layers.Conv2D(k[2], (1, 1), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(layer)
    layer = layers.Activation('relu')(layer)
    layer = layers.BatchNormalization()(layer)
    proj = layers.Conv2D(k[2], (1, 1), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(inputs)
    proj = layers.Activation('relu')(proj)
    layer = layers.Add()([layer, proj])
    #layer = layers.Activation('relu')(layer)
    return layer
  
def get_QC_resnet(n_classes=5, k=20, img_shape = (128,128,6), weights_path = 'Evaluation_3/Weights/model_dc_2DRes_One.h5'):  


    inputs = layers.Input(shape=img_shape)
#128x128x1
#init = layers.BatchNormalization()(inputs)
#init = layers.Conv3D(64, (7,7,2), padding='same', strides=(1,1,1))(init)
#init = layers.Activation('relu')(init)
    conv2_1 = Residual_Block(inputs, [k,k,4*k], [3,3,3])
    conv2_2 = Residual_Block(conv2_1, [k,k,4*k], [3,3,3])
    conv2_3 = Residual_Block(conv2_2, [k,k,4*k], [3,3,3])

    conv3_1 = layers.MaxPooling2D((2, 2))(conv2_3)
    conv3_1 = Residual_Block(conv3_1, [2*k,2*k,8*k], [3,3,3])
    conv3_2 = Residual_Block(conv3_1, [2*k,2*k,8*k], [3,3,3])
    conv3_3 = Residual_Block(conv3_2, [2*k,2*k,8*k], [3,3,3])
    conv3_4 = Residual_Block(conv3_3, [2*k,2*k,8*k], [3,3,3])

    conv4_1 = layers.MaxPooling2D((2, 2))(conv3_4)
    conv4_1 = Residual_Block(conv4_1, [4*k,4*k,16*k], [3,3,3])
    conv4_2 = Residual_Block(conv4_1, [4*k,4*k,16*k], [3,3,3])
    conv4_3 = Residual_Block(conv4_2, [4*k,4*k,16*k], [3,3,3])
    conv4_4 = Residual_Block(conv4_3, [4*k,4*k,16*k], [3,3,3])
    conv4_5 = Residual_Block(conv4_4, [4*k,4*k,16*k], [3,3,3])
    conv4_6 = Residual_Block(conv4_5, [4*k,4*k,16*k], [3,3,3])

    conv5_1 = layers.MaxPooling2D((2, 2))(conv4_6)
    conv5_1 = Residual_Block(conv5_1, [4*k,4*k,16*k], [3,3,3])
    conv5_2 = Residual_Block(conv5_1, [4*k,4*k,16*k], [3,3,3])
    conv5_3 = Residual_Block(conv5_2, [4*k,4*k,16*k], [3,3,3])

    pool = layers.GlobalAveragePooling2D()(conv5_3)
    outputs = layers.Dense(n_classes*2, activation='sigmoid', name='predictions')(pool)
    model_dc = models.Model(inputs=[inputs], outputs=[outputs])
#model_dc.load_weights('poids/model_dc_2DUnet_TEST.h5') 

    model_dc.load_weights(weights_path) 

    return model_dc
#model_dc = multi_gpu_model(model_dc, gpus=2)

