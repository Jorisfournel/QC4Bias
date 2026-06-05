import os 
import zipfile
import functools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.image as mpimg
from PIL import Image
from keras.utils import to_categorical
import pickle
import PIL
import random
import gc
import cv2
from medpy.metric.binary import hd, dc, ravd

import tensorflow as tf
from tensorflow.python.keras import layers
from tensorflow.python.keras import losses
from tensorflow.keras import models, optimizers
from tensorflow.python.keras import backend as K
from glob import glob

import SimpleITK as sitk
import scipy.ndimage as snd

os.environ["CUDA_VISIBLE_DEVICES"]="0" 

#Déplacer toutes les IRMs dans un seul dossier adapthist

PATH_TO_X = 'datas/templates_adapthist/'
PATH_TO_PTRAIN = 'datas/QC/'


df_tot = pd.read_csv('df_2D_ultbal_APHM.csv')
bad_tar = df_tot[df_tot['names'] == 'Tar_Jea'] 
bad_tar['MMDS'] = bad_tar['model_folder'].apply(lambda el: True if 'MM_QCDS' in el else False)
bad_tar = bad_tar[bad_tar['MMDS'] == True]

df_tot = df_tot.drop(bad_tar.index)
import random

# Séparation train/test par nom de patient 
names_unique = df_tot['names'].unique()
random.shuffle(names_unique)

names_unique_noACDC = [name for name in names_unique if 'patient' not in name]

names_test = names_unique_noACDC[:35]
names_train = [name for name in names_unique if name not in names_test]

df_train = df_tot[df_tot['names'].isin(names_train)]
df_test = df_tot[df_tot['names'].isin(names_test)]
df_train = df_train.reset_index()
df_test = df_test.reset_index()

df_3D_train = pd.read_csv('df_train_3DQC.csv')
df_3D_test = pd.read_csv('df_test_3DQC.csv')

img_shape = (128,128,4)
epochs = 160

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
    
k = 45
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

outputs_dsc = layers.AveragePooling2D(pool_size=(128,128))(up_decoder0)
outputs_dsc = layers.Dense(6, activation='sigmoid', name='predictions')(outputs_dsc)

outputs_seg = layers.Conv2D(3, (1,1), activation='softmax', name='segmentation')(decoder0)

model_dc = models.Model(inputs=[inputs], outputs=[outputs_dsc, outputs_seg])
#model_dc.load_weights('poids/model_dc_2DUnet_TEST.h5') 

#model_dc = multi_gpu_model(model_dc, gpus=2)

    
sgd1 = optimizers.Adam(lr=0.001, decay=1e-5)
model_dc.compile(optimizer=sgd1, loss={'predictions': losses.MSE, 'segmentation': losses.CategoricalCrossentropy()}, loss_weights={'predictions': 1.0, 'segmentation': 0.3}, metrics={'predictions': losses.MSE, 'segmentation': losses.CategoricalCrossentropy()})

from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug
import numpy as np
import imgaug as ia
import imgaug.augmenters as iaa

ia.seed(1)

seq = iaa.Sequential([
    iaa.Sometimes(0.5, iaa.Fliplr(1)),
    iaa.Sometimes(0.5,  iaa.Flipud(1)),
    iaa.Sometimes(0.3, iaa.Crop(percent=(0.1), sample_independently=False)),
    
   # iaa.Sometimes(0.1,iaa.ElasticTransformation(alpha=2, sigma=1)),
    # Small gaussian blur with random sigma between 0 and 0.5.
    # But we only blur about 50% of all images.
    
    
    # Strengthen or weaken the contrast in each image.
    #iaa.ContrastNormalization((0.75, 1.5)),
    # Add gaussian noise.
    # For 50% of all images, we sample the noise once per pixel.
    # For the other 50% of all images, we sample the noise per pixel AND
    # channel. This can change the color (not only brightness) of the
    # pixels.
    #iaa.Sometimes(0.2,iaa.AdditiveGaussianNoise(loc=0, scale=(0.0, 0.01), per_channel=0)),
    # Make some images brighter and some darker.
    # In 20% of all cases, we sample the multiplier once per channel,
    # which can end up changing the color of the images.
    #iaa.Multiply((0.8, 1.2), per_channel=0.2),
    # Apply affine transformations to each image.
    # Scale/zoom them, translate/move them, rotate them and shear them.
    iaa.Sometimes(0.5,iaa.Affine(
        scale={"x": (0.9, 1.1), "y": (0.9, 1.1)},
       # translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
        rotate=(-25, 25))
        #shear=(-3, 3))
                 )], random_order=True) # apply augmenters in random order
#images_aug = seq(images=images)


def one_hot(a, num_classes=3):
    return np.squeeze(np.eye(num_classes)[a.reshape(-1)])

def create_x(img, pred):
    x = np.zeros((128,128,4))
    x[:,:,0] = img / 65535
    x[:,:,1:] = pred
    return x


def batch_generator_dc(mris, preds, gts, values_all, batch_size=16):

    '''
    Return a random image from X, y
    '''
    
    while True:
        # choose batch_size random images / labels from the data
        
       
        idx = np.random.randint(0, len(mris), batch_size)
        im = [cv2.imread(mris[i],-1) for i in idx]
        gt = np.array([cv2.imread(gts[i],0) for i in idx])
        gt[gt > 2] = 2
        values = [values_all[i] for i in idx]
        #print([pred[i] for i in idx])
        
        pred = np.array([cv2.imread(preds[i],0) for i in idx])
        pred[pred > 2] = 2
        
        for i in range(len(pred)):
            
            if values[i][1] > 0.65 and values[i][2] > 0.65:
                
                segmap = SegmentationMapsOnImage(pred[i], shape=pred[i].shape)
                resized_image, label = seq(image=im[i], segmentation_maps=segmap)
                label = label.get_arr()
                pred[i] = label
                im[i] = resized_image
                
        r = random.randint(0,10)
        if r < 3:
          im = np.zeros((batch_size, 128,128))
          
        pred = [one_hot(p).reshape(128,128,3) for p in pred]
        im = [create_x(i,p) for (i,p) in zip(im, pred)]
        
        im = np.array(im)
        gt = [one_hot(p).reshape(128,128,3) for p in gt]
        seg_gt = np.array(gt)
        values = np.array(values)
        values = values.reshape(batch_size, 1, 1, 6)
        
        yield im, [values, seg_gt]

   
df = df_train.copy()

mris = PATH_TO_X + df['suffix']
preds = 'datas/' + df['model_folder'] + df['suffix']
gts = 'datas/QC_GT/' + df['suffix']

d0, d1, d2 = df['dc_class0'], df['dc_class1'], df['dc_class2']
m0, m1, m2 = df['vol_class0'], df['vol_class1'], df['vol_class2']

values = [(a,b,c,d,e,f) for (a,b,c,d,e,f) in zip(d0,d1,d2,m0,m1,m2)]
     
train_gen_dc = batch_generator_dc(mris, preds, gts, values, batch_size=24)


df = df_test.copy()

mris = PATH_TO_X + df['suffix']
preds = 'datas/' + df['model_folder'] + df['suffix']
gts = 'datas/QC_GT/' + df['suffix']

d0, d1, d2 = df['dc_class0'], df['dc_class1'], df['dc_class2']
m0, m1, m2 = df['vol_class0'], df['vol_class1'], df['vol_class2']

values = [(a,b,c,d,e,f) for (a,b,c,d,e,f) in zip(d0,d1,d2,m0,m1,m2)]

valid_gen_dc = batch_generator_dc(mris, preds, gts, values, batch_size=24)



save_model_path = 'poids/model_dc_2D_UO_ultbal_1Do.hdf5'
cp = tf.keras.callbacks.ModelCheckpoint(filepath=save_model_path, monitor='val_loss', save_best_only=True,
                                        verbose=1)
                                        
history_dc = model_dc.fit_generator( generator=train_gen_dc, epochs=epochs, 
                      steps_per_epoch=6000, 
                      validation_data=valid_gen_dc, 
                      validation_steps=len(df_test['suffix']) // 24,
                      callbacks=[cp])
                      
                      
#model_dc = model_dc.layers[-2]                     
model_dc.save_weights("poids/model_dc_2D_UO_ultbal_1Do.h5")
 

###TEST###
    
def batch_test_dc(x, y, batch_size=1):
    '''
    Return a random image from X, y
    '''
    

    mri = PATH_TO_X + x
    pred = os.path.join('datas', y , x)
    
    pred = cv2.imread(pred,0) 
    pred[pred > 2] = 2
    im = cv2.imread(mri,-1) 
    pred = one_hot(pred).reshape(128,128,3) 
    im = create_x(im,pred) 
    im = im.reshape(batch_size, 128, 128, 4)


    return im
    
names_3D = set(df_test['model_folder'] + df_test['names'])
df_test['pred'] = df_test['model_folder'] + df_test['suffix']
df_test['pred'] = df_test['pred'].apply(lambda el: '_'.join(el.split('_')[:-1]))

dices = {}
from time import time

df_preds_2D = pd.DataFrame(columns=['ID', 'dc_class0', 'dc_class1', 'dc_class2', 'vol_class0','vol_class1','vol_class2']) 

t0 = time()

for name in names_3D:

    XuY = 0
    X = 0
    Y = 0
    patient = df_test[df_test['pred'] == name]
    for n, img in enumerate(patient['suffix']):
       # if name in img:
            im = batch_test_dc(list(patient['suffix'])[n], list(patient['model_folder'])[n], batch_size=1)
            pred = model_dc.predict(im)
            pred_dc = pred[0][0][0][:3]
            pred_mvsf = pred[0][0][0][3:]
            df_preds_2D = df_preds_2D.append({'ID': name +'_'+ list(patient['suffix'])[n].split('_')[-1], 'dc_class0': pred_dc[0], 'dc_class1': pred_dc[1], 'dc_class2': pred_dc[2],
                           'vol_class0': pred_mvsf[0],'vol_class1': pred_mvsf[1],'vol_class2': pred_mvsf[2]}, ignore_index=True)
            #mvsf = (pred_mvsf * 2) - 0.5
            mvsf = ((pred_mvsf * 2) - 1)*2
            x = im[0][:,:,1:].sum(axis=1).sum(axis=0)
            y = x * ((2 - mvsf) / (2 + mvsf))
            X += x
            Y += y
            XuY += pred_dc * (x + y)
    dices[name] = XuY / (X + Y)

processing_time = time() - t0   

    
df_preds = pd.DataFrame(columns = ['back', 'myo', 'cav'],
                        data=[list(dice) for dice in dices.values()], 
                        index = [name for name in dices.keys()] )

df_preds = df_preds.sort_index()
df_preds = df_preds.dropna()

#df_preds.to_csv('predictions/df_preds_3D2D_UNet_One.csv')

df_label = df_3D_test
df_label['name'] = df_label['model_folder'] + df_label['names']
df_label.index = df_label['name']
df_label = df_label.drop(['name'], axis=1)
df_label = df_label.sort_index()

column_names = ['ID', 'dc0', 'dc1', 'dc2']
df_ae = pd.DataFrame(columns = column_names, dtype=object)


for name in df_label.index:
    if name in df_preds.index:
         df_ae.loc[name] = ['AE'] + list(np.abs(np.array(df_preds.loc[name]) - \
                                                np.array(df_label.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])))

df_label = df_test
df_label['name'] = df_label['model_folder'] + df_label['suffix']
df_label.index = df_label['name']
df_label = df_label.drop(['name'], axis=1)
df_label = df_label.sort_index()

column_names = ['ID', 'dc0', 'dc1', 'dc2']
df_ae_2D = pd.DataFrame(columns = column_names, dtype=object)

df_preds_2D.index = df_preds_2D.ID


for name in df_label.index:
    if name in df_preds_2D.index:
         df_ae_2D.loc[name] = ['AE'] + list(np.abs(np.array(df_preds_2D.loc[name][['dc_class0', 'dc_class1', 'dc_class2']]) - \
                                                np.array(df_label.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])))
                                                
df_ae_2D.to_csv('results/df_ae_2D_UO_ultbal_1Do.csv')

df_preds = pd.DataFrame(columns = ['back', 'myo', 'cav'],
                        data=[list(dice) for dice in dices.values()], 
                        index = [name for name in dices.keys()] )

df_preds = df_preds.sort_index()
df_preds = df_preds.dropna()

#df_preds.to_csv('predictions/df_preds_3D2D_UNet_One.csv')

df_label = df_3D_test
df_label['name'] = df_label['model_folder'] + df_label['names']
df_label.index = df_label['name']
df_label = df_label.drop(['name'], axis=1)
df_label = df_label.sort_index()



column_names = ['ID', 'dc0', 'dc1', 'dc2']
df_ae = pd.DataFrame(columns = column_names, dtype=object)


for name in df_label.index:
    if name in df_preds.index:
         df_ae.loc[name] = ['AE'] + list(np.abs(np.array(df_preds.loc[name]) - \
                                                np.array(df_label.loc[name][['dc_class0', 'dc_class1', 'dc_class2']])))
df_ae.to_csv('results/df_ae_3D2D_UO_ultbal_1Do.csv')




