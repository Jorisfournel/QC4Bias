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

import SimpleITK as sitk
import scipy.ndimage as snd


def one_hot(a, num_classes=5):
    return np.squeeze(np.eye(num_classes)[a.reshape(-1)])

def create_x(img, pred):
    x = np.zeros((128,128,6))
    x[:,:,0] = img / 65535
    x[:,:,1:] = pred
    return x



