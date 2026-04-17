"""
Preprocessing utilities for dataset creation.

Provides:
  - Bounding box crop around mask centre of mass (cardiac default)
  - Bounding box crop around non-zero mask region (generic, e.g. BraTS)
  - Whole-slice resize (simplest approach)
  - Intensity preprocessing (adapt-hist, histogram eq, 3-channel)
  - Config-driven label remapping (replaces hardcoded OrderMaskValues)
"""

from scipy import ndimage
import numpy as np
from scipy.spatial.distance import euclidean, cdist
from skimage import exposure
import cv2


# -- Low-level crop utilities --------------------------------------------

def pad_img_to_fit_bbox(img, x1, x2, y1, y2):
    """Zero-pad img to fit a bounding box."""
    img = cv2.copyMakeBorder(
        img,
        int(-min(0, y1)), int(max(y2 - img.shape[0], 0)),
        int(-min(0, x1)), int(max(x2 - img.shape[1], 0)),
        cv2.BORDER_REPLICATE,
    )
    y2 += -min(0, y1)
    y1 += -min(0, y1)
    x2 += -min(0, x1)
    x1 += -min(0, x1)
    return img, x1, x2, y1, y2


def imcrop(img, bbox):
    """Crop a 2D image given a bounding box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
        img, x1, x2, y1, y2 = pad_img_to_fit_bbox(img, x1, x2, y1, y2)
    return img[int(y1):int(y2), int(x1):int(x2)]


def closest_node(node, nodes):
    """Get distances between a point and a list of points."""
    return cdist([node], nodes)


def get_mean_center(a):
    """Get the robust mean center from a list of centres."""
    dists = []
    for i in range(len(a)):
        dists.append(np.array(sorted(closest_node(a[i], a)[0])[:4]).mean())

    argmin = np.array(dists).argmin()
    close_points = np.argsort(closest_node(a[argmin], a)[0])[:4]
    mean_center = np.array(a[close_points]).mean(axis=0)
    return mean_center


def get_center(label):
    """Get centre of mass of a binary/label mask."""
    center = ndimage.measurements.center_of_mass(label)
    return int(center[0]), int(center[1])


# -- Crop strategies -----------------------------------------------------

def crop_mask_center(img, mask, img_size=128):
    """
    Crop a square patch centred on the mask centre of mass.
    Default strategy for cardiac MRI (heart-centred crops).
    """
    center = get_center(mask)
    cX, cY = center[1], center[0]
    h = img_size
    bbox = int(cX) - h//2, int(cY) - h//2, int(cX) + h//2, int(cY) + h//2
    return imcrop(img, bbox), imcrop(mask, bbox)


def crop_bbox(img, mask, img_size=128, margin=16):
    """
    Crop a square patch around the bounding box of non-zero mask values,
    with a margin, then resize to img_size x img_size.
    Suitable for brain tumor segmentation (BraTS) and other tasks.
    """
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        # No foreground: return resized original
        img_r = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        mask_r = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        return img_r, mask_r

    y0, y1 = ys.min() - margin, ys.max() + margin
    x0, x1 = xs.min() - margin, xs.max() + margin

    # Make square
    dy, dx = y1 - y0, x1 - x0
    side = max(dy, dx)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, y1 = cy - side // 2, cy + side // 2
    x0, x1 = cx - side // 2, cx + side // 2

    bbox = (x0, y0, x1, y1)
    img_crop = imcrop(img, bbox)
    mask_crop = imcrop(mask, bbox)

    img_r = cv2.resize(img_crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask_crop, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    return img_r, mask_r


def crop_whole_slice(img, mask, img_size=128):
    """
    Resize the entire slice to img_size x img_size.
    Simplest approach; no spatial cropping.
    """
    img_r = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    return img_r, mask_r


def crop_slice(img, mask, strategy='mask_center', img_size=128, margin=16):
    """
    Dispatch to the appropriate crop strategy.

    Parameters
    ----------
    strategy : str
        'mask_center', 'bbox', or 'whole_slice'.
    """
    if strategy == 'mask_center':
        return crop_mask_center(img, mask, img_size)
    elif strategy == 'bbox':
        return crop_bbox(img, mask, img_size, margin)
    elif strategy == 'whole_slice':
        return crop_whole_slice(img, mask, img_size)
    else:
        raise ValueError(f"Unknown crop strategy: {strategy}")


# -- Volume-level preprocessing (cardiac legacy) -------------------------

def CropPreprocess(vol, seg_vol, img_size=128):
    """
    Crop all slices of a volume around the mask centre of mass,
    then apply intensity preprocessing.

    Returns (rois_ada, rois_3ch, rois_seg).
    """
    n_imgs = vol.shape[-1]
    serie = []

    for k in range(n_imgs):
        img, mask = vol[:, :, k], seg_vol[:, :, k]
        if np.sum(mask) == 0:
            continue
        center = get_center(mask)
        serie.append([center, img, mask])

    array_centers = np.array([c[0] for c in serie])
    mean_center = get_mean_center(array_centers)

    rois_vol, rois_seg = [], []
    for center, img, seg in serie:
        cX, cY = center[1], center[0]
        h = img_size
        bbox = int(cX) - h//2, int(cY) - h//2, int(cX) + h//2, int(cY) + h//2
        rois_vol.append(imcrop(img, bbox))
        rois_seg.append(imcrop(seg, bbox))

    rois_ada, rois_ch3 = img_pre_proc2(rois_vol, img_size=img_size)
    return rois_ada, rois_ch3, rois_seg


# -- Intensity preprocessing --------------------------------------------

def normalize_minmax(data):
    """Normalize contrast to [0, 1]."""
    _min = float(np.min(data))
    _max = float(np.max(data))
    if (_max - _min) != 0:
        return (data - _min) / (_max - _min)
    return np.zeros_like(data)


def img_pre_proc2(imgs, img_size=128):
    """
    Preprocessing: creates two versions of each image.
      - adapt-hist equalized (16-bit, single channel)
      - 3-channel (adapt-hist, histogram-eq, min-max normalised)
    """
    imgs_redim = []
    imgs_preproc = []

    for img in imgs:
        img_nor = normalize_minmax(img)
        img_ada = exposure.equalize_adapthist(img_nor)
        img_his = exposure.equalize_hist(img_nor)

        img_3ch = np.zeros((img_size, img_size, 3))
        img_3ch[:, :, 0] = img_ada
        img_3ch[:, :, 1] = img_his
        img_3ch[:, :, 2] = img_nor

        imgs_redim.append((img_ada * 65535).astype('uint16'))
        imgs_preproc.append((img_3ch * 65535).astype('uint16'))

    return imgs_redim, imgs_preproc


# -- Label remapping -----------------------------------------------------

def remap_mask(seg, remap_dict):
    """
    Config-driven class remapping.

    Parameters
    ----------
    seg : np.ndarray
        Segmentation mask.
    remap_dict : dict[int, int]
        {old_label: new_label} applied in descending key order
        to avoid overwrite conflicts.

    Returns
    -------
    np.ndarray — remapped mask (copy).
    """
    if not remap_dict:
        return seg
    out = seg.copy()
    for old, new in sorted(remap_dict.items(), key=lambda kv: -kv[0]):
        out[seg == old] = new
    return out


def OrderMaskValues(seg, ds='ACDC'):
    """
    Legacy cardiac label remapping.

    Maps dataset-specific labels to a common scheme:
      class 0 = BG, class 1 = LVM (myocardium), class 2 = LVC (cavity).

    Kept for backward compatibility.  Prefer remap_mask() + TaskConfig
    for new code.
    """
    # Dataset-specific remapping tables
    _REMAP = {
        'M&M':   {3: 0, 2: 3, 1: 2, 3: 1},  # note: sequential application
        'ACDC':  {1: 0, 2: 1, 3: 2},
        'UKBB':  {3: 0, 2: 3, 1: 2, 3: 1},
        'Emidec': {2: 3, 1: 2, 3: 1},
    }

    # Use the original sequential logic for exact backward compatibility
    if ds == 'M&M':
        seg[seg == 3] = 0
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1

    elif ds == 'ACDC':
        seg[seg == 1] = 0
        seg[seg == 2] = 1
        seg[seg == 3] = 2

    elif 'UKBB' in ds:
        seg[seg == 3] = 0
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1

    elif 'Emidec' in ds:
        seg[seg == 2] = 3
        seg[seg == 1] = 2
        seg[seg == 3] = 1

    return seg
