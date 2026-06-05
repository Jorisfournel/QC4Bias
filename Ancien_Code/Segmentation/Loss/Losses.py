import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.keras import backend as K



# weight: weighted tensor(same shape with mask image)
def weighted_bce_loss(y_true, y_pred, weight):
    # avoiding overflow
    epsilon = 1e-7
    y_pred = K.clip(y_pred, epsilon, 1. - epsilon)
    logit_y_pred = K.log(y_pred)
    loss = y_true * logit_y_pred * weight #* weights
    # https://www.tensorflow.org/api_docs/python/tf/nn/weighted_cross_entropy_with_logits
    
    return - K.sum(loss) / K.sum(weight)

def weighted_dice_loss(y_true, y_pred, weights):
    #weights = np.array((0.20, 5, 10, 3, 10))
    #weights = np.array((weights))
    smooth = 1.
    m1, m2 = y_true, y_pred
    intersection = (m1 * m2)
    s1, s2, s3 = K.sum(intersection, axis=0), K.sum(m1, axis=0), K.sum(m2, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0),K.sum(s3, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0), K.sum(s3, axis=0)
    score = ((2. * s1 + smooth) / (s2 + s3 + smooth)) * weights
    loss = 1. - (K.sum(score) / np.sum(weights))
    
    return loss

def weighted_vol_loss(y_true, y_pred, weights):
    #weights = np.array((0.20, 5, 10, 3, 10))
    #weights = np.array((weights))
    smooth = 1.
    m1, m2 = y_true, y_pred
    intersection = (m1 * m2)
    s1, s2, s3 = K.sum(intersection, axis=0), K.sum(m1, axis=0), K.sum(m2, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0), K.sum(s3, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0), K.sum(s3, axis=0)
    score = ((2. * (s2 - s3) + smooth) / (s2 + s3 + smooth))# * weights
    score = ((score + 1) / 2) * weights
    loss = (K.sum(score) / np.sum(weights))
    return loss

def weighted_bce_dice_loss(y_true, y_pred):

    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    # if we want to get same size of output, kernel size must be odd number
    averaged_mask = K.pool2d(
            y_true, pool_size=(3, 3), strides=(1, 1), padding='same', pool_mode='avg')
    border = K.cast(K.greater(averaged_mask, 0.5), 'float32') * K.cast(K.less(averaged_mask, 0.93), 'float32')
    weight = tf.identity(y_true)
    weights = []
    weights_border = []
    for i in range(0, 5):
        
        if tf.shape(y_true)[0] == None:
            N=0
            N = tf.cast(N, tf.float32)
        else:
            N = tf.shape(y_true)[0] * tf.shape(y_true)[1] * tf.shape(y_true)[1]  # 128*128*batch_size
            N = tf.cast(N, tf.float32)
            
        c1 = K.sum(y_true[:,:,:,i])
        c1 = tf.cond(tf.math.is_inf(1/c1), lambda: 0., lambda: N/c1)
        b1 = K.sum(border[:,:,:,i])
        b1 = tf.cond(tf.math.is_inf(1/b1), lambda: 0., lambda: N/b1)
        weights.append((c1))
        weights_border.append((b1))
    
    #weights_border = [0 if el == np.inf else el for el in weights_border]
    weight = weight * weights
    border = border * weights_border

    weight += border 
    
    loss = weighted_bce_loss(y_true, y_pred, weight) + \
    weighted_dice_loss(y_true, y_pred, weights) #+ weighted_vol_loss(y_true, y_pred, weights)
    return loss
    
def dice_loss_metric(y_true, y_pred):
    
    weights = np.array((1, 1, 1, 1, 1))
    smooth = 1.
    m1, m2 = tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)
    intersection = (m1 * m2)
    
    s1, s2, s3 = K.sum(intersection, axis=0), K.sum(m1, axis=0), K.sum(m2, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0),K.sum(s3, axis=0)
    s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0), K.sum(s3, axis=0)
    score = (2. * s1 + smooth) / (s2 + s3 + smooth) * weights
    loss = 5. - K.sum(score)
    return loss
    
    
def dice_loss_individual(y_true, y_pred):
    
    weights = np.array((1, 1, 3, 1, 3))
    smooth = 1
    m1, m2 = tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)
    
    intersection = (m1 * m2)
    s1, s2, s3 = K.sum(intersection, axis=1), K.sum(m1, axis=1), K.sum(m2, axis=1)
    s1, s2, s3 = K.sum(s1, axis=1), K.sum(s2, axis=1),K.sum(s3, axis=1)
    #s1, s2, s3 = K.sum(s1, axis=0), K.sum(s2, axis=0), K.sum(s3, axis=0)
    score = (2. * s1 + smooth) / (s2 + s3 + smooth)
    #score = (1- score) * weights
    #loss = K.sum(score, axis=-1) / np.mean(weights)
    
    return score 
    
    