from glob import glob
from natsort import natsorted
import pandas as pd
import os

import numpy as np
from tensorflow import keras
import tensorflow as tf
import cv2

from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug as ia
import imgaug.augmenters as iaa

from DSCreation.DSCreation.DSAnalysis import get_paths_from_dataset_DF
       

def get_train_test_generators(df_experiment, df_current_pseudo, bias_axis, group_train_DA, n_classes, batch_size, hp_max_ratio=False):

    df_experiment_DA = df_experiment[df_experiment['Usage'] == 'DA']
    
    x_all_train_filenames, x_ada_train_filenames, y_train_filenames = get_paths_from_dataset_DF(df_experiment_DA)
    
    if df_current_pseudo.empty:
        x_all_pseudo_filenames, x_ada_pseudo_filenames, y_pseudo_filenames = [], [], []
    else:
        x_all_pseudo_filenames, x_ada_pseudo_filenames, y_pseudo_filenames =  get_paths_from_dataset_DF(df_current_pseudo, True)

    n_total = len(x_all_train_filenames)    
    n_gt_human, n_gt_pseudo = n_total, len(x_all_pseudo_filenames)

    x_all_train_filenames, x_all_val_filenames = x_all_train_filenames[:int(0.80*n_total)], x_all_train_filenames[int(0.80*n_total):]
    y_train_filenames, y_val_filenames = y_train_filenames[:int(0.80*n_total)], y_train_filenames[int(0.80*n_total):]
    
    ratio_human_pseudo = len(x_all_pseudo_filenames) / len(x_all_train_filenames) 
    print("Ratio pseudo to human annotations is: ", ratio_human_pseudo)
    
    if hp_max_ratio != False:

        if ratio_human_pseudo > hp_max_ratio:
           coef = len(x_all_pseudo_filenames) / (len(x_all_train_filenames) * 0.25)
           integer = int(coef)
           residual = int((coef % 1) * n_total)

           if integer > 0:
               x_all_train_filenames = list(np.repeat(x_all_train_filenames, integer))
               y_train_filenames = list(np.repeat(y_train_filenames, integer))
               
           shuffle = np.random.choice(range(0, n_total), residual, replace=False)
           x_all_residual = [x_all_train_filenames[i] for i in shuffle]
           y_residual = [y_train_filenames[i] for i in shuffle]
           
           x_all_train_filenames += x_all_residual
           y_train_filenames += y_residual
           
           ratio_human_pseudo = len(x_all_pseudo_filenames) / len(x_all_train_filenames) + 1
           print("Ratio pseudo to human annotations is now: ", ratio_human_pseudo)

    if True:
    
        # 1. Séparer groupe de référence et autres groupes dans les pseudo-annotations
        
        # Pourquoi ? Pour sélectionner grâce au jeu de validation un réseau meilleur sur ces groupes. 
        
        x_all_pseudo_non_GA = [x for x in x_all_pseudo_filenames if group_train_DA != df_experiment[df_experiment['Patient_Name'] == x.split('/')[-3]]['Pathological_Group'].values[0]]
        x_all_pseudo_GA = [x for x in x_all_pseudo_filenames if group_train_DA == df_experiment[df_experiment['Patient_Name'] == x.split('/')[-3]]['Pathological_Group'].values[0]]
        y_pseudo_non_GA = [x for x in y_pseudo_filenames if group_train_DA != df_experiment[df_experiment['Patient_Name'] == x.split('/')[-3]]['Pathological_Group'].values[0]]
        y_pseudo_GA = [x for x in y_pseudo_filenames if group_train_DA == df_experiment[df_experiment['Patient_Name'] == x.split('/')[-3]]['Pathological_Group'].values[0]]
        
        # Shuffle to have more chances to include examples from different groups
        n_pseudo_non_GA = len(y_pseudo_non_GA)
        shuffle = np.random.choice(range(0, n_pseudo_non_GA), n_pseudo_non_GA, replace=False)
        x_all_pseudo_non_GA = [x_all_pseudo_non_GA[i] for i in shuffle]
        y_pseudo_non_GA = [y_pseudo_non_GA[i] for i in shuffle]
        
        # 2. Prendre 20% des non-GA et les mettre dans le jeu de validation.
        x_all_val_filenames += x_all_pseudo_non_GA[:int(0.2*n_pseudo_non_GA)]
        x_all_train_filenames += x_all_pseudo_non_GA[int(0.2*n_pseudo_non_GA):] + x_all_pseudo_GA
        
        y_val_filenames += y_pseudo_non_GA[:int(0.2*n_pseudo_non_GA)]
        y_train_filenames += y_pseudo_non_GA[int(0.2*n_pseudo_non_GA):] + y_pseudo_GA
        
        # Move equal number of GA out from val into train
        # Risk: x_val contains no GA in the end, but will happen when the number of non GA pseudo is very high (> 846)
        added_val = int(0.2*n_pseudo_non_GA)
        x_all_val_to_move, x_all_val_filenames = x_all_val_filenames[:added_val], x_all_val_filenames[added_val:]
        y_val_to_move, y_val_filenames = y_val_filenames[:added_val], y_val_filenames[added_val:]
        
        x_all_train_filenames += x_all_val_to_move
        y_train_filenames += y_val_to_move
        
        print("Added ", added_val, " non-GA to val set")
        
    n_total = len(x_all_train_filenames)    
    shuffle = np.random.choice(range(0, n_total), n_total, replace=False)
    x_all_train_filenames = [x_all_train_filenames[i] for i in shuffle]
    y_train_filenames = [y_train_filenames[i] for i in shuffle]
    
    params_train = {'dim': (128,128),
          'batch_size': batch_size,
          'n_classes': n_classes,
          'n_channels': 3,
          'shuffle': True,
          'val_scale_to_one' : 255}

    params_test = {'dim': (128,128),
          'batch_size': batch_size,
          'n_classes': n_classes,
          'n_channels': 3,
          'shuffle': False,
          'val_scale_to_one' : 255}

    training_generator = DataGenerator(x_all_train_filenames,y_train_filenames, **params_train)
    validation_generator = DataGenerator(x_all_val_filenames,y_val_filenames, **params_test)       
     
    #return x_all_train_filenames,y_train_filenames, x_all_test_filenames,y_test_filenames
    return training_generator, validation_generator, n_gt_human, n_gt_pseudo


ia.seed(1)

seq = iaa.Sequential([
    iaa.Sometimes(0.5, iaa.Fliplr(1)),
    iaa.Sometimes(0.5,  iaa.Flipud(1)),
    iaa.Sometimes(0.3, iaa.Crop(percent=(0.2), sample_independently=False)),
    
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
    iaa.Sometimes(0.3,iaa.Affine(
       #scale={"x": (0.9, 1.1), "y": (0.9, 1.1)},
        translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
        rotate=(-15, 15))
        #shear=(-3, 3))
                 )], random_order=True) # apply augmenters in random order
#images_aug = seq(images=images)



class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, img_path_list, labels_list, batch_size=32, dim=(128,128), n_channels=1,
                 n_classes=5, shuffle=True, val_scale_to_one=255):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.labels = labels_list
        self.img_path_list = img_path_list
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.val_scale_to_one = val_scale_to_one
        self.on_epoch_end()

    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.img_path_list)/ self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        # Generate indexes of the batch
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        # Find list of IDs
        list_IDs_img_path_temp = [self.img_path_list[k] for k in indexes]
        list_IDs_labels_temp = [self.labels[k] for k in indexes]

        # Generate data
        X, y = self.__data_generation(list_IDs_img_path_temp,list_IDs_labels_temp)

        return X, y

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.indexes = np.arange(len(self.img_path_list))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)

    def __data_generation(self, list_IDs_img_path_temp, list_IDs_labels_temp):
        'Generates data containing batch_size samples' # X : (n_samples, *dim, n_channels)
        # Initialization
        X = np.empty((self.batch_size, *self.dim, self.n_channels))
        y = np.empty((self.batch_size, *self.dim, self.n_classes))

        # Generate data
        for k in range(0,len(list_IDs_img_path_temp)):
            image=cv2.imread(list_IDs_img_path_temp[k])
            #resized_image = cv2.resize(image, (self.dim[0], self.dim[1])) 
            resized_image=image#resized_image.astype('float32')
            label=cv2.imread(list_IDs_labels_temp[k], 0)
            if self.n_classes == 3:
               label[label > 2] = 2
               
            resized_image =resized_image / self.val_scale_to_one
            
            if self.shuffle == True:
                segmap = SegmentationMapsOnImage(label, shape=label.shape)
                resized_image, label = seq(image=resized_image, segmentation_maps=segmap)
                label = label.get_arr()
                
            label = keras.utils.to_categorical(label, num_classes=self.n_classes)
            X[k,:,:,:] = resized_image
            y[k,:,:,:] = label

        return X, y#keras.utils.to_categorical(y, num_classes=self.n_classes)