import numpy as np

ALL_ORGANS = [
    'adrenal_gland_left',
    'adrenal_gland_right',
    'aorta',
    'autochthon_left',
    'autochthon_right',
    'brain',
    'clavicula_left',
    'clavicula_right',
    'colon',
    'duodenum',
    'esophagus',
    'femur_left',
    'femur_right',
    'gallbladder',
    'gluteus_maximus_left',
    'gluteus_maximus_right',
    'gluteus_medius_left',
    'gluteus_medius_right',
    'gluteus_minimus_left',
    'gluteus_minimus_right',
    'heart',
    'hip_left',
    'hip_right',
    'humerus_left',
    'humerus_right',
    'iliac_artery_left',
    'iliac_artery_right',
    'iliac_vena_left',
    'iliac_vena_right',
    'iliopsoas_left',
    'iliopsoas_right',
    'inferior_vena_cava',
    'intervertebral_discs',
    'kidney_left',
    'kidney_right',
    'liver',
    'lung_left',
    'lung_right',
    'pancreas',
    'portal_vein_and_splenic_vein',
    'prostate',
    'sacrum',
    'scapula_left',
    'scapula_right',
    'small_bowel',
    'spinal_cord',
    'spleen',
    'stomach',
    'urinary_bladder',
    'vertebrae',
]

DEFAULT_ORGANS    = ALL_ORGANS        # use all organs by default
DEFAULT_DEPTH_Z   = 32               # fixed number of slices per 3D NIfTI volume
DEFAULT_NIFTI_SIZE = 256             # in-plane resolution for NIfTI (finer than PNG)

# ---------------------------------------------------------------------------
# Intensity normalization (volume-level)
# ---------------------------------------------------------------------------

def _volume_norm_params(vol: np.ndarray) -> tuple[float, float]:
    """Return (vmin, vmax) from 1–99 percentile of the full 3-D volume."""

    vol_roi = vol_fixe.copy()
    vol_roi[vol_roi<100] = 0
    a,b,c,d,e,f = bbox2_3D(vol_roi)
    vol_roi = vol_roi[a:b,c:d,e:f]
    vmin, vmax = np.percentile(vol.astype(np.float32), [1, 99])


    return float(vmin), float(vmax)


def _normalize(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Apply volume-level min/max normalization, return float32 in [0, 1]."""
    a = arr.astype(np.float32)
    span = vmax - vmin
    if span < 1e-6:
        return np.zeros_like(a)
    return np.clip((a - vmin) / span, 0.0, 1.0)
