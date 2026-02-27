from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug
import numpy as np
import imgaug as ia
import imgaug.augmenters as iaa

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


import numpy as np
from tensorflow import keras
import tensorflow as tf
import cv2
from tensorflow.python.keras import layers
from tensorflow.python.keras import models, optimizers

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
            
            resized_image =resized_image / self.val_scale_to_one
            
            if self.shuffle == True:
                segmap = SegmentationMapsOnImage(label, shape=label.shape)
                resized_image, label = seq(image=resized_image, segmentation_maps=segmap)
                label = label.get_arr()
                
            label = keras.utils.to_categorical(label, num_classes=self.n_classes)
            X[k,:,:,:] = resized_image
            y[k,:,:,:] = label

        return X, y#keras.utils.to_categorical(y, num_classes=self.n_classes)
        
        
from glob import glob
from natsort import natsorted
import pandas as pd
import os

def get_train_test_generators(root_df_final, batch_size, hp_max_ratio=False):

    x_all_train_filenames, x_ada_train_filenames, y_train_filenames = [], [], []
    x_all_pseudo_filenames, x_ada_pseudo_filenames, y_pseudo_filenames = [], [], []
    x_all_test_filenames, x_ada_test_filenames, y_test_filenames = [], [], []
    
    df = pd.DataFrame(columns=['Group', 'Kind_GT', 'N_imgs'])
    
    root_train_gt = os.path.join(root_df_final, 'Train/GT/')
    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    root_test = os.path.join(root_df_final, 'Test/')
    
    for root, kind_gt in [[root_train_gt, 'Human'], [root_train_nogt, 'Pseudo'],  [root_test, 'None']]:
        
        path_groups = natsorted(glob(root+'/*'))
        
        for path_group in path_groups:
            
            group = path_group.split('/')[-1]
            
            # If Pseudo and On5 empty, continue
            paths_seg = natsorted(glob(path_group+'/On5/*'))
            if len(paths_seg) == 0:
                continue
            
            endings_seg = [path.split('/')[-1] for path in paths_seg]
            paths_all = [path_group+'/templates_all/' + path for path in endings_seg]
            paths_adapt = [path_group+'/templates_adapthist/' + path for path in endings_seg]
            #paths_all, paths_adapt = natsorted(glob(path_group+'/templates_all/*')), natsorted(glob(path_group+'/templates_adapthist/*'))
            
            if kind_gt == 'Human':
                df = df.append({'Group': group, 'Kind_GT': kind_gt, 'N_imgs': len(paths_all)}, ignore_index=True)
                x_all_train_filenames += paths_all
                x_ada_train_filenames += paths_adapt
                y_train_filenames += paths_seg
            
            if kind_gt == 'Pseudo':
                df = df.append({'Group': group, 'Kind_GT': kind_gt, 'N_imgs': len(paths_all)}, ignore_index=True)
                x_all_pseudo_filenames += paths_all
                x_ada_pseudo_filenames += paths_adapt
                y_pseudo_filenames += paths_seg
                
            if kind_gt == 'None':
                x_all_test_filenames += paths_all
                x_ada_test_filenames += paths_adapt
                y_test_filenames += paths_seg
            
    params_train = {'dim': (128,128),
          'batch_size': batch_size,
          'n_classes': 5,
          'n_channels': 3,
          'shuffle': True,
          'val_scale_to_one' : 255}

    params_test = {'dim': (128,128),
          'batch_size': batch_size,
          'n_classes': 5,
          'n_channels': 3,
          'shuffle': False,
          'val_scale_to_one' : 255}
            
    n_total = len(x_all_train_filenames)    
    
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
           
           ratio_human_pseudo = len(x_all_pseudo_filenames) / len(x_all_train_filenames) 
           print("Ratio pseudo to human annotations is now: ", ratio_human_pseudo)
    else:
    
        # 1. Séparer healthy et non-healthy dans les pseudo-annotations
        
        # Pourquoi ? Pour prendre un réseau meilleur sur ces classes. 
        
        x_all_pseudo_non_healthy, x_all_pseudo_healthy = [x for x in x_all_pseudo_filenames if 'Healthy' not in x], [x for x in x_all_pseudo_filenames if 'Healthy' in x]
        y_pseudo_non_healthy, y_pseudo_healthy = [y for y in y_pseudo_filenames if 'Healthy' not in y], [y for y in y_pseudo_filenames if 'Healthy' in y]
        
        # Shuffle to have more chances to include examples from different groups
        n_pseudo_non_healthy = len(y_pseudo_non_healthy)
        shuffle = np.random.choice(range(0, n_pseudo_non_healthy), n_pseudo_non_healthy, replace=False)
        x_all_pseudo_non_healthy = [x_all_pseudo_non_healthy[i] for i in shuffle]
        y_pseudo_non_healthy = [y_pseudo_non_healthy[i] for i in shuffle]
        
        # 2. Prendre 20% des non-healthy et les mettre dans le jeu de validation.
        x_all_val_filenames += x_all_pseudo_non_healthy[:int(0.2*n_pseudo_non_healthy)]
        x_all_train_filenames += x_all_pseudo_non_healthy[int(0.2*n_pseudo_non_healthy):] + x_all_pseudo_healthy
        
        y_val_filenames += y_pseudo_non_healthy[:int(0.2*n_pseudo_non_healthy)]
        y_train_filenames += y_pseudo_non_healthy[int(0.2*n_pseudo_non_healthy):] + y_pseudo_healthy
        
        # Move equal number of healthy out from val into train
        # Risk: x_val contains no healthy in the end, but will happen when the number of non healthy pseudo is very high (> 846)
        added_val = int(0.2*n_pseudo_non_healthy)
        x_all_val_to_move, x_all_val_filenames = x_all_val_filenames[:added_val], x_all_val_filenames[added_val:]
        y_val_to_move, y_val_filenames = y_val_filenames[:added_val], y_val_filenames[added_val:]
        
        x_all_train_filenames += x_all_val_to_move
        y_train_filenames += y_val_to_move
        
        print("Added ", added_val, " non-healthy to val set")
        
    n_total = len(x_all_train_filenames)    
    shuffle = np.random.choice(range(0, n_total), n_total, replace=False)
    x_all_train_filenames = [x_all_train_filenames[i] for i in shuffle]
    y_train_filenames = [y_train_filenames[i] for i in shuffle]
    
    training_generator = DataGenerator(x_all_train_filenames,y_train_filenames, **params_train)
    validation_generator = DataGenerator(x_all_val_filenames,y_val_filenames, **params_train)
    testing_generator = DataGenerator(x_all_test_filenames,y_test_filenames, **params_test)        
     
    #return x_all_train_filenames,y_train_filenames, x_all_test_filenames,y_test_filenames
    return training_generator, validation_generator, testing_generator, df

def one_hot(a, num_classes=5):
    return np.squeeze(np.eye(num_classes)[a.reshape(-1)])

def combine_img_pred(img, pred, num_classes):
    x = np.zeros((128,128,num_classes + 1))
    x[:,:,0] = img / 65535
    x[:,:,1:] = pred
    return x

def create_x_qc(x, y, num_classes=5, batch_size=1):
    '''
    Return a random image from X, y
    '''
    pred = one_hot(y,num_classes).reshape(128,128, num_classes) 
    input_dc = combine_img_pred(x,pred, num_classes) 
    input_dc =input_dc.reshape(batch_size, 128, 128, num_classes +1)

    return input_dc
    
def combine_img_pred(img, pred, num_classes):
    x = np.zeros((128,128,num_classes+1))
    x[:,:,0] = img / 65535
    x[:,:,1:] = pred
    return x

def get_data_profile(root_df_final):

    x_all_train_filenames, x_ada_train_filenames, y_train_filenames = [], [], []
    x_all_pseudo_filenames, x_ada_pseudo_filenames, y_pseudo_filenames = [], [], []
    x_all_test_filenames, x_ada_test_filenames, y_test_filenames = [], [], []
    
    df = pd.DataFrame(columns=['Group', 'Kind_GT', 'N_imgs'])
    
    root_train_gt = os.path.join(root_df_final, 'Train/GT/')
    root_train_nogt = os.path.join(root_df_final, 'Train/No_GT/')
    root_test = os.path.join(root_df_final, 'Test/')
    
    for root, kind_gt in [[root_train_gt, 'Human'], [root_train_nogt, 'Pseudo'],  [root_test, 'Test']]:
        
        path_groups = natsorted(glob(root+'/*'))
        
        for path_group in path_groups:
            
            group = path_group.split('/')[-1]
            
            # If Pseudo and On5 empty, continue
            paths_seg = natsorted(glob(path_group+'/templates_all/*'))
            
            endings_seg = [path.split('/')[-1] for path in paths_seg]
            paths_all = [path_group+'/templates_all/' + path for path in endings_seg]
            paths_adapt = [path_group+'/templates_adapthist/' + path for path in endings_seg]
            #paths_all, paths_adapt = natsorted(glob(path_group+'/templates_all/*')), natsorted(glob(path_group+'/templates_adapthist/*'))
            
            if kind_gt == 'Human':
                df = df.append({'Group': group, 'Kind_GT': kind_gt, 'N_imgs': len(paths_all)}, ignore_index=True)
                x_all_train_filenames += paths_all
                x_ada_train_filenames += paths_adapt
                y_train_filenames += paths_seg
            
            if kind_gt == 'Pseudo':
                df = df.append({'Group': group, 'Kind_GT': kind_gt, 'N_imgs': len(paths_all)}, ignore_index=True)
                x_all_pseudo_filenames += paths_all
                x_ada_pseudo_filenames += paths_adapt
                y_pseudo_filenames += paths_seg
                
            if kind_gt == 'Test':
                df = df.append({'Group': group, 'Kind_GT': kind_gt, 'N_imgs': len(paths_all)}, ignore_index=True)
                x_all_test_filenames += paths_all
                x_ada_test_filenames += paths_adapt
                y_test_filenames += paths_seg
    return df
