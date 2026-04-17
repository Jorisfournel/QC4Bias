"""QC input preparation — pure numpy, no TF dependency."""

import numpy as np


def one_hot(a, num_classes=5):
    """One-hot encode a label map."""
    return np.squeeze(np.eye(num_classes)[a.reshape(-1)])


def combine_img_pred(img, pred, num_classes, img_size=128):
    """
    Combine image and one-hot prediction into QC model input.

    Parameters
    ----------
    img : np.ndarray (H, W) — raw image (uint16 or float).
          If dtype is uint16 or max > 1, will be divided by 65535.
    pred : np.ndarray (H, W, num_classes) — one-hot encoded prediction.
    num_classes : int
    img_size : int — spatial resolution.

    Returns
    -------
    np.ndarray (img_size, img_size, num_classes + 1)
    """
    x = np.zeros((img_size, img_size, num_classes + 1))
    img_float = img.astype(np.float64)
    if img_float.max() > 1.0:
        img_float = img_float / 65535.0
    x[:, :, 0] = img_float
    x[:, :, 1:] = pred
    return x


def create_x_qc(x, y, num_classes=5, batch_size=1, img_size=128):
    """
    Build a QC model input from an image and a label map.

    Parameters
    ----------
    x : np.ndarray (H, W) — image
    y : np.ndarray (H, W) — integer label map
    num_classes : int
    batch_size : int
    img_size : int

    Returns
    -------
    np.ndarray (batch_size, img_size, img_size, num_classes + 1)
    """
    pred = one_hot(y, num_classes).reshape(img_size, img_size, num_classes)
    input_dc = combine_img_pred(x, pred, num_classes, img_size)
    input_dc = input_dc.reshape(batch_size, img_size, img_size, num_classes + 1)
    return input_dc
