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


def resize_volume(a):
    
    b = np.transpose(a, (1,0,2,3))
    empty = np.zeros((128,8,128,6))
    for i in range(b.shape[0]):
        empty[i,:,:,:] = cv2.resize(b[i,:,:,:], (128, 8), interpolation = cv2.INTER_NEAREST) 
    empty = np.transpose(empty, (0,2,1,3))
    return empty

