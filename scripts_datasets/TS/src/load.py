import os
import numpy as np
import pandas as pd
import nibabel as nib

# ---------------------------------------------------------------------------
# Mask combination
# ---------------------------------------------------------------------------

def combine_organ_masks(
    seg_dir: str,
    organs: list[str],
    reference_shape: tuple | None = None,
) -> np.ndarray:
    """
    Combine individual binary organ masks into one multi-class volume.
    Returns (H, W, D) uint8, values in [0, n_organs].
    Later organs overwrite earlier ones where they overlap.
    """
    combined = None
    for class_idx, organ in enumerate(organs, start=1):
        mask_path = os.path.join(seg_dir, f'{organ}.nii.gz')
        if not os.path.exists(mask_path):
            continue
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        if combined is None:
            combined = np.zeros(mask.shape, dtype=np.uint8)
            affine = nib.load(mask_path).affine
        combined[mask > 0] = class_idx

    if combined is None:
        shape = reference_shape if reference_shape is not None else (1, 1, 1)
        return np.zeros(shape, dtype=np.uint8)

    return combined, affine


def save_nifti(volume, affine, path_save):

    img = nib.Nifti1Image(volume, affine)

    #path_save = folder_save + folder + name + suffix + '.nii.gz'
    img.header.get_xyzt_units()
    img.to_filename(path_save)

def save_nifti_v2(volume, spacing = (1, 1, 1), path_save=None):

    # Cette version transpose et renverse les axes pour correspondre à l'orientation attendue
    
    # Attention: la version actuelle de SmartAorte n'utilise pas cette fonction mais la version v1 ci-dessous.
    # Adapter le code si besoin.

    volume = np.transpose(volume, (2, 1, 0))
    volume = volume[::-1, ::-1, :]

    affine = np.eye(4)
    affine[0, 0] = spacing[0]
    affine[1, 1] = spacing[1]
    affine[2, 2] = spacing[2]

    img = nib.Nifti1Image(volume, affine)
    #path_save = folder_save + folder + name + suffix + '.nii.gz'
    img.header.get_xyzt_units()
    img.to_filename(path_save)