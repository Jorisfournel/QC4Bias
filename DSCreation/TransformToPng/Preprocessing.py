from scipy import ndimage
import numpy as np
from scipy.spatial.distance import euclidean, cdist
from skimage import exposure
import cv2

def pad_img_to_fit_bbox(img, x1, x2, y1, y2):
    """ Function to 0-pad img in order to fit a bounding box"""
    
    img = cv2.copyMakeBorder(img, int(- min(0, y1)), int(max(y2 - img.shape[0], 0)),
                            int(-min(0, x1)), int(max(x2 - img.shape[1], 0)),cv2.BORDER_REPLICATE)
    y2 += -min(0, y1)
    y1 += -min(0, y1)
    x2 += -min(0, x1)
    x1 += -min(0, x1)
    return img, x1, x2, y1, y2

def imcrop(img, bbox):
    """Function to crop a 2D image given a bounding box"""
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
        img, x1, x2, y1, y2 = pad_img_to_fit_bbox(img, x1, x2, y1, y2)
        
    return img[int(y1):int(y2), int(x1):int(x2)]

def closest_node(node, nodes):
    """Function to get the distances between the different points of a list"""
    return cdist([node], nodes)
                 
def get_mean_center(a):
    """Function to get the mean LV center given a list of centers"""
    dists = []
    for i in range(len(a)):
            dists.append(np.array(sorted(closest_node(a[i], a)[0])[:4]).mean())
    
            argmin = np.array(dists).argmin()
            close_points = np.argsort(closest_node(a[argmin], a)[0])[:4]
            mean_center = np.array(a[close_points]).mean(axis=0)
    return mean_center
    
def get_center(label):
    
    center = ndimage.measurements.center_of_mass(label)
    center = int(center[0]), int(center[1])
    
    return center

def vol_seg_to_crop(data, data1, PATH_TO_DATA):
    
    """Fonction that takes as inputs: the volume and associated segmentation mask
       
       Returns a list of the cropped images and masks
       """
       
    array_img = []
    array_centers = []
    array_ori = []
    array_paths = []
    
    for i, path in enumerate(paths):
    
         img = cv2.imread(path, -1)
         array_ori.append(img)
         #lab = data[path[len(PATH_TO_DATA):]][:,:,0]
                
         center = data[path[len(PATH_TO_DATA):]]#ndimage.measurements.center_of_mass(lab)
                
         array_centers.append(center)
         array_paths.append(path)
         
             
    array_centers = np.array(array_centers)
    mean_center = get_mean_center(array_centers)
    dists = []
    
    for n, center in enumerate(array_centers):
        
        dist = euclidean(center, mean_center)
        dists.append(dist)
        
    coef = 23           
    for n, dist in enumerate(dists):
        if dist > coef * np.mean(sorted(dists, reverse=False)[:4]):
              #if (n > 0) and (n < len(array_centers) - 1):
              #   array_centers[n] = array_centers[n-1]
              #else:
              array_centers[n] = mean_center
    rois = []
    for center, img, path in zip(array_centers, array_ori, array_paths):
        cX, cY = center[1], center[0]
        h = 128
        bbox = int(cX) - h/2,int(cY) - h/2,int(cX) + h/2,int(cY) + h/2
        roi = imcrop(img, bbox)
        rois.append(roi)
    return rois

def img_pre_proc2(imgs, UKBB=False):
    """ Preprocessing function for the doctor_fct2.
        Takes a list of imgs as input and returns two lists,
        one list where different image processings are 
        also applied and concatenated on the channel axis
        and one list where only adapthist equalization is used """
    
    

    imgs_redim = []
    imgs_preproc = []
    
    for img in imgs:
        
        img_nor = normalize_minmax(img) 
        img_ada = exposure.equalize_adapthist(img_nor) #* 65535
        img_his = exposure.equalize_hist(img_nor)# * 65535
          
        
        img_3ch = np.zeros((128,128,3)) 
        img_3ch[:, :, 0] = img_ada 
        img_3ch[:, :, 1] = img_his 
        img_3ch[:, :, 2] = img_nor #* 65535  
        img_3ch = img_3ch
        
        #if UKBB:

        #    img_ada = cv2.filter2D(src=img_ada, ddepth=-1, kernel=kernel)
        #    img_3ch = cv2.filter2D(src=img_3ch, ddepth=-1, kernel=kernel)

        imgs_redim.append((img_ada*65535).astype('uint16'))
        imgs_preproc.append((img_3ch*65535).astype('uint16'))

    return imgs_redim, imgs_preproc

def normalize_minmax(data):
    """
    Normalize contrast across volume
    """
    _min = np.float(np.min(data))
    _max = np.float(np.max(data))
    if (_max-_min)!=0:
        img = (data - _min) / (_max-_min)
    else:
        img = np.zeros_like(data)            
    return img

def CropPreprocess(vol,seg_vol, UKBB=False):

    n_imgs = vol.shape[-1]

    serie = []

        
    for k in range(n_imgs):
        
        img, mask = vol[:,:,k], seg_vol[:,:,k]
        
        if np.sum(mask) == 0:
            continue
            
        center = get_center(mask)
        serie.append([center, img, mask])
        
    array_centers = np.array([c[0] for c in serie])
    mean_center = get_mean_center(array_centers)
    
    rois_vol, rois_seg = [], []
        
    for center, img, seg in serie:
            
            cX, cY = center[1], center[0]
            h = 128
            bbox = int(cX) - h/2,int(cY) - h/2,int(cX) + h/2,int(cY) + h/2
            roi_vol, roi_seg = imcrop(img, bbox) , imcrop(seg, bbox)
            rois_vol.append(roi_vol)
            rois_seg.append(roi_seg)
            
    #rois_vol = (normalize_minmax(np.array(rois_vol)) * 65535).astype('uint16')
         
    rois_ada, rois_ch3 = img_pre_proc2(rois_vol, UKBB)

    return rois_ada, rois_ch3, rois_seg
    #return rois_vol, rois_vol, rois_seg


def OrderMaskValues(seg, ds='ACDC'):

    # We want 1 as LVM, 2 as LVC and no RV

    # M&M: RV = 3 LVM = 2 LVC = 1
    # ACDC: LVC = 3 LVM = 2 RV = 1
    # UKBB: LVC = 1 LVM = 2 RV = 3

    if ds == 'M&M':
        seg[seg == 3] = 0
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1
    
    if ds == 'ACDC':
        seg[seg == 1] = 0
        seg[seg == 2] = 1
        seg[seg == 3] = 2

    if 'UKBB' in ds:
        seg[seg == 3] = 0
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1

    if 'Emidec' in ds:
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1

    return seg
