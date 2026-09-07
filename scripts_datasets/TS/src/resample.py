import numpy as np
import cv2
import os
import SimpleITK as sitk


### 1. Compute on dimensions
### 2. Resizing functions
### 3. Normalization functions

### 4. Wrapped Resampling function

### Compute on dimensions


def get_best_dim(dimy):
    '''Gives the closest dimension to dimy that can be divided by 2 several times for encoder/decoder architecture.
    '''
    final = {}
    
    for n in [2,3,5,7,9,11,13]:
        p = n
        d1 = dimy - n
        d2 = dimy - n*n
        i = 1
        
        while d2 < d1 and d2 > 0:
            
            d1 = dimy - n*2**i
            i += 1
            d2 = dimy - n*2**i
            
        final[n] = [np.abs(d2), n*2**i]#dimy - n*2**(i-1)
    
    best_dim = min(final.values(), key=lambda x: x[0])[1]
    return best_dim

def bbox2_3D(img):

    """Compute the bounding box of a 3D binary image."""

    r = np.any(img, axis=(1, 2))
    c = np.any(img, axis=(0, 2))
    z = np.any(img, axis=(0, 1))

    rmin, rmax = np.where(r)[0][[0, -1]]
    cmin, cmax = np.where(c)[0][[0, -1]]
    zmin, zmax = np.where(z)[0][[0, -1]]

    return rmin, rmax, cmin, cmax, zmin, zmax

### Resizing

def resize_angio(vol, target_dim=256):
    """
    Resize a 3D volume to a target dimension using nearest neighbor interpolation.
    """

    dims1 = vol.shape
    reshape_step1 = np.zeros((dims1[0], target_dim, target_dim))
    
    for i in range(vol.shape[0]):
        reshape_step1[i,:,:] = cv2.resize(vol[i,:,:], (target_dim, target_dim), interpolation = cv2.INTER_NEAREST)
    
    return reshape_step1


def fill_fixed_matrix(data, new_dim, mask=False):
    """
    Place a resampled volume in a fixed-size matrix, centering it and filling the rest with zeros.
    """
    
    h_ref, w_ref = new_dim
    z, h, w = data.shape

    delta_h = h_ref - h # 352 - 242 = 110 : 55 + 55
    uneven_h = delta_h%2 # 0
    start_h = delta_h // 2 + uneven_h # 55
    end_h = h_ref - delta_h // 2 # 352 - 55 = 297

    delta_w = w_ref - w
    uneven_w = delta_w%2
    start_w = delta_w // 2 + uneven_w
    end_w = w_ref - delta_w // 2
    
    
    if not mask:
        canvas = np.zeros((z, h_ref, w_ref)).astype('uint16')
        canvas[:, start_h:end_h, start_w:end_w] = data
    else:
        canvas = np.zeros((z, h_ref, w_ref)).astype('uint8')
        canvas[:, start_h:end_h, start_w:end_w] = data
        
    return canvas


# ---------------------------------------------------------------------------
# 3. Intensity normalization (volume-level)
# ---------------------------------------------------------------------------

def _volume_norm_params(vol: np.ndarray) -> tuple[float, float]:
    """Return (vmin, vmax) from 1–99 percentile of the full 3-D volume after cropping to the bounding box of the region of interest (ROI)."""

    vol_roi = vol.copy()
    p = np.percentile(vol_roi, 60)
    vol_roi[vol_roi<(p+1)] = 0
    a,b,c,d,e,f = bbox2_3D(vol_roi)
    vol_roi = vol[a:b,c:d,e:f]
    vmin, vmax = np.percentile(vol.astype(np.float32), [1, 99])

    return float(vmin), float(vmax)


def _normalize(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Apply volume-level min/max normalization, return float32 in [0, 1]."""
    a = arr.astype(np.float32)
    span = vmax - vmin
    if span < 1e-6:
        return np.zeros_like(a)
    return np.clip((a - vmin) / span, 0.0, 1.0)


# 4. Ré-échantillonage: projeter vers espacement médian, ranger dans matrice de taille fixe 
def resample_TS_case(ROOT_TS, patient,ALL_ORGANS,new_spacing=(1.19, 1.19, 3.0), fixed_xydim = 444):
        
     # 1. Isoler foie
    nif_vol = sitk.ReadImage(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    #vol = sitk.GetArrayFromImage(nif_vol)   

    nif_seg = sitk.ReadImage(os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz'))
    #seg = sitk.GetArrayFromImage(nif_seg)   

    new_nif = []
    
    for n, nif in enumerate([nif_vol, nif_seg]):

        # 2. Ré-échantillonnement
        image = nif#[arg]
        resample = sitk.ResampleImageFilter()
        if n == 0:
            resample.SetInterpolator(sitk.sitkLinear) 
        else:
            resample.SetInterpolator(sitk.sitkNearestNeighbor) 
            
        resample.SetOutputDirection(image.GetDirection())
        resample.SetOutputOrigin(image.GetOrigin())
        
        resample.SetOutputSpacing(new_spacing)
    
        orig_size = np.array(image.GetSize(), dtype=int)
        orig_spacing = image.GetSpacing()
        new_size = orig_size*(orig_spacing/np.asarray(new_spacing))
        new_size = np.ceil(new_size).astype(int) #  Image dimensions are in integers
        new_size = [int(s) for s in new_size]
        resample.SetSize(new_size)
    
        newimage = resample.Execute(image)
        
        if n== 0:
            resamp_vol = sitk.GetArrayFromImage(newimage)
        else: 
            resamp_seg = sitk.GetArrayFromImage(newimage)
        
        
    liver_val = ALL_ORGANS.index('liver') + 1
    
    seg_liver = resamp_seg.copy()
    seg_liver[seg_liver != liver_val] = 0

    a,b,c,d,e,f = bbox2_3D(seg_liver)

    seg = resamp_seg[a:b,:,:]
    vol = resamp_vol[a:b,:,:]

    zdim,xdim,ydim = seg.shape
    print(seg.shape)
    
    #seg_fixe, vol_fixe = np.zeros((zdim, fixed_xydim, fixed_xydim)),np.zeros((zdim, fixed_xydim, fixed_xydim))
    
    if xdim <= fixed_xydim and ydim <= fixed_xydim:

        seg_fixe = fill_fixed_matrix(seg, (fixed_xydim, fixed_xydim), True)
        vol_fixe = fill_fixed_matrix(vol, (fixed_xydim, fixed_xydim))
        #seg_fixe[:,:xdim,:ydim] = seg
        #vol_fixe[:,:xdim,:ydim] = vol

    else:
        
        vol_fixe = resize_angio(vol, target_dim=fixed_xydim)
        seg_fixe = resize_angio(seg, target_dim=fixed_xydim)

    vmin, vmax = _volume_norm_params(vol_fixe)
    vol_fixe = _normalize(vol_fixe, vmin, vmax)

    return vol_fixe,seg_fixe
    
