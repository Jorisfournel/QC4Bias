"""
QC U-Net variant (UK Biobank).

Same architecture as qc_unet.py — kept as a separate entry point
for backward compatibility with existing weight files.
"""

from qc4bias.evaluation.models.qc_unet import get_QC_unet


def get_QC_unet_uk(n_classes=3, k=40, img_size=128, weights_path=None):
    """Build QC U-Net (UK variant). Delegates to get_QC_unet()."""
    return get_QC_unet(
        n_classes=n_classes, k=k, img_size=img_size,
        weights_path=weights_path,
    )
