import numpy as np
from tensorflow.python import keras
import tensorflow as tf
import cv2
from tensorflow.python.keras import layers
from tensorflow.python.keras import models, optimizers

from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import imgaug
import numpy as np
import imgaug as ia
import imgaug.augmenters as iaa

ia.seed(1)



seq = iaa.Sequential([
    iaa.Sometimes(0.5, iaa.Fliplr(1)),
    iaa.Sometimes(0.5,  iaa.Flipud(1)),
    iaa.Sometimes(0.3, iaa.Crop(percent=(0, 0.1), sample_independently=False)),
    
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
    iaa.Sometimes(0.2,iaa.Affine(
       #scale={"x": (0.9, 1.1), "y": (0.9, 1.1)},
        translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
        rotate=(-25, 25))
        #shear=(-3, 3))
                 )], random_order=True) # apply augmenters in random order
#images_aug = seq(images=images)


class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, img_path_list, labels_list, batch_size=32, dim=(32,32,32), n_channels=1,
                 n_classes=4, shuffle=True, val_scale_to_one=1.0):
        'Initialization'
        self.dim = (128,128)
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
        return int(np.floor(len(self.img_path_list) / self.batch_size))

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
        X_seg = np.zeros((self.batch_size, *self.dim, 3))
        X_qc = np.zeros((self.batch_size, *self.dim, 1))
        QC_loss = np.zeros((self.batch_size))
        y = np.zeros((self.batch_size, *self.dim, 5))
        

        # Generate data
        for k in range(0,len(list_IDs_img_path_temp)):
            
            example, path_seg = list_IDs_img_path_temp[k], list_IDs_labels_temp[k]
            
            im_seg, im_qc = cv2.imread(example[0])/255, cv2.imread(example[1], -1)/65535
            
            if type(path_seg) == str:
                seg = cv2.imread(path_seg,0)
                qc_loss = 0
            else:
                seg = np.zeros((128,128)).astype('uint8')
                qc_loss = 1
                
            im_qc = im_qc.reshape(128,128,1)
            resized_image = np.concatenate([im_seg, im_qc], axis=-1)
            
            if self.shuffle == True:
                segmap = SegmentationMapsOnImage(seg, shape=seg.shape)
                resized_image, label = seq(image=resized_image, segmentation_maps=segmap)
                label = label.get_arr()
            else:
                label = seg
            
            label = keras.utils.to_categorical(label, num_classes=5)
            X_seg[k,:,:,:] = resized_image[:,:,:3]
            X_qc[k,:,:,0] = resized_image[:,:,3]
            QC_loss[k] = qc_loss
            
            
            if not qc_loss:
                y[k,:,:,:] = label
                
        X = [QC_loss, X_seg, X_qc]
        
        return X, y#keras.utils.to_categorical(y, num_classes=self.n_classes)
        
