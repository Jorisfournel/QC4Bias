import numpy as np
import scipy.ndimage as snd

def getLargestConnectedComponent_2D(img):
    c,n = snd.label(img)
    sizes = snd.sum(img, c, range(n+1))
    mask_size = sizes < (max(sizes))
    remove_voxels = mask_size[c]
    c[remove_voxels] = 0
    c[np.where(c!=0)]=1
    img[np.where(c==0)] = 0
    return img
    