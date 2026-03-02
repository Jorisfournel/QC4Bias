"""QC input preparation — pure numpy, no TF dependency."""

import numpy as np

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

