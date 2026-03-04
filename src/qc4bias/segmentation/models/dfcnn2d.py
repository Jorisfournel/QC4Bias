import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import models
from tensorflow.python.keras import backend as K



he = tf.keras.initializers.he_normal(seed=None)
def DB_layer(inputs, k, ker):
    layer = layers.BatchNormalization()(inputs)
    layer = layers.Activation('elu')(layer)
    layer = layers.Conv2D(k, (ker, ker), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(layer)
    layer = layers.Dropout(rate=0.2)(layer)
    return layer

def dense_block_3(inputs, k):
    dense1 = DB_layer(inputs, k, 3)
    dense1c = layers.Concatenate()([inputs, dense1])
    dense2 = DB_layer(dense1c, k, 3)
    dense2c = layers.Concatenate()([dense1c, dense2])
    dense3 = DB_layer(dense2c, k, 3)
    dense3c = layers.Concatenate()([dense1, dense2, dense3])
    return dense3c

def dense_block_2(inputs, k):
    dense1 = DB_layer(inputs, k, 3)
    dense1c = layers.Concatenate()([inputs, dense1])
    dense2 = DB_layer(dense1c, k, 3)
    dense2c = layers.Concatenate()([dense1, dense2])
    return dense2c

def dense_block_4(inputs, k):
    dense1 = DB_layer(inputs, k, 3)
    dense1c = layers.Concatenate()([inputs, dense1])
    dense2 = DB_layer(dense1c, k, 3)
    dense2c = layers.Concatenate()([dense1c, dense2])
    dense3 = DB_layer(dense2c, k, 3)
    dense3c = layers.Concatenate()([dense2c, dense3])
    dense4 = DB_layer(dense3c, k, 3)
    dense4c = layers.Concatenate()([dense1, dense2, dense3, dense4])
    return dense4c

def dense_block_5(inputs, k):
    dense1 = DB_layer(inputs, k, 3)
    dense1c = layers.Concatenate()([inputs, dense1])
    dense2 = DB_layer(dense1c, k, 3)
    dense2c = layers.Concatenate()([dense1c, dense2])
    dense3 = DB_layer(dense2c, k, 3)
    dense3c = layers.Concatenate()([dense2c, dense3])
    dense4 = DB_layer(dense3c, k, 3)
    dense4c = layers.Concatenate()([dense3c, dense4])
    dense5 = DB_layer(dense4c, k, 3)
    dense5c = layers.Concatenate()([dense1, dense2, dense3, dense4, dense5])
    return dense5c

def dense_block_6(inputs, k):
    dense1 = DB_layer(inputs, k, 3)
    dense1c = layers.Concatenate()([inputs, dense1])
    dense2 = DB_layer(dense1c, k, 3)
    dense2c = layers.Concatenate()([dense1c, dense2])
    dense3 = DB_layer(dense2c, k, 3)
    dense3c = layers.Concatenate()([dense2c, dense3])
    dense4 = DB_layer(dense3c, k, 3)
    dense4c = layers.Concatenate()([dense3c, dense4])
    dense5 = DB_layer(dense4c, k, 3)
    dense5c = layers.Concatenate()([dense4c, dense5])
    dense6 = DB_layer(dense5c, k, 3)
    dense6c = layers.Concatenate()([dense1, dense2, dense3, dense4, dense5, dense6])
    return dense6c

def TD(inputs, k):
    td = layers.BatchNormalization()(inputs)
    td = layers.Activation('elu')(td)
    td = layers.Conv2D(k, (1, 1), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(td)
    td = layers.Dropout(rate=0.2)(td)
    td = layers.MaxPooling2D((2, 2))(td)
    return td

def TU(inputs, k):
    tu = layers.Conv2DTranspose(k, (3, 3), strides=(2, 2), padding='same',
                               kernel_initializer=he, 
                          bias_initializer=he)(inputs)
    return tu

def proj(inputs, k):
    p = layers.BatchNormalization()(inputs)
    p = layers.Activation('elu')(p)
    p = layers.Conv2D(k, (1, 1), padding='same', kernel_initializer=he, 
                          bias_initializer=he)(p)
    return p






def get_seg_model(k=36, n_classes=5, img_shape= (128,128,3)):
    

    inputs = layers.Input(shape=img_shape)
    #128x128x1
    inc1 = DB_layer(inputs, k, 3)
    inc2 = DB_layer(inputs, k, 5)
    inc3 = DB_layer(inputs, k, 7)

    inc = layers.Concatenate()([inc1, inc2, inc3]) # 128x128xkx3

    DB1 = dense_block_2(inc, k)
    DB1 = layers.Concatenate()([inc, DB1])
    #128x128xkx5
    proj_DB1 = proj(DB1, 3*k) #128x128x36

    TD1 = TD(DB1, 5*k)
    #64x64x96
    DB2 = dense_block_3(TD1, k)
    DB2 = layers.Concatenate()([TD1, DB2]) #64x64x96
    proj_DB2 = proj(DB2, 4*k) #64x64x48

    TD2 = TD(DB2, 8*k)
    #32x32x96
    DB3 = dense_block_4(TD2, k)
    DB3 = layers.Concatenate()([TD2, DB3])#32x32x144

    proj_DB3 = proj(DB3, 4*k) # 32x32x60

    TD3 = TD(DB3, 12*k)
    #16x16x12k
    DB4 = dense_block_5(TD3, k)#16x16x5k
    DB4 = layers.Concatenate()([TD3, DB4])#16x16x17k

    proj_DB4 = proj(DB4, 6*k) # 16x16x6k

    TD4 = TD(DB4, 17*k)
    #8x8x17k
    BottleNeck = dense_block_6(TD4, k) # 8x8x6k
    proj_TD4 = proj(TD4, 6*k) #8x8x6k

    BottleNeck = layers.Add()([BottleNeck, proj_TD4])
    #8x8x6k

    TU1 = TU(BottleNeck, 6*k) #16x16x6k
    TU1 = layers.Add()([TU1, proj_DB4]) #16x16x6k
    proj_TU1 = proj(TU1, 5*k) #16x16x5k

    TU1_DB = dense_block_5(TU1, k) #16x16x5k
    TU1_DB = layers.Add()([proj_TU1, TU1_DB]) #16x16x5k

    TU2 = TU(TU1_DB, 4*k) #64x64x48
    TU2 = layers.Add()([TU2, proj_DB3]) #64x64x48
    proj_TU2 = proj(TU2, 3*k) #64x64x36

    TU2_DB = dense_block_3(TU2, k) #64x64x36
    TU2_DB = layers.Add()([proj_TU2, TU2_DB]) #64x64x36

    TU3 = TU(TU2_DB, 4*k) #128x128x36
    TU3 = layers.Add()([TU3, proj_DB2]) #128x128x36
    proj_TU3 = proj(TU3, 3*k) #128x128x24

    TU3_DB = dense_block_3(TU3, k) #128x128x24
    TU3_DB = layers.Add()([proj_TU3, TU3_DB]) #128x128x24

    TU4 = TU(TU3_DB, 3*k) #128x128x36
    TU4 = layers.Add()([TU4, proj_DB1]) #128x128x36
    proj_TU4 = proj(TU4, 2*k) #128x128x24

    TU4_DB = dense_block_2(TU4, k) #128x128x24
    TU4_DB = layers.Add()([proj_TU4, TU4_DB]) #128x128x24

    outputs = layers.Conv2D(n_classes, (1,1), activation='softmax', kernel_initializer=he, 
                          bias_initializer=he)(TU4_DB)
    model_On5 = models.Model(inputs=[inputs], outputs=[outputs])
    
    return model_On5


