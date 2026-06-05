"""
PyTorch segmentation model factory using segmentation_models_pytorch (SMP).

Provides access to modern architectures (UNet, UNet++, DeepLabV3+, SegFormer, etc.)
with 800+ pretrained encoder backbones, while keeping the same I/O contract as the
original TensorFlow DFCNN2D: input (B, 3, H, W), output (B, n_classes, H, W) with
softmax activation.
"""

import segmentation_models_pytorch as smp


# Registry of supported architectures from SMP
AVAILABLE_ARCHITECTURES = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "manet": smp.MAnet,
    "linknet": smp.Linknet,
    "fpn": smp.FPN,
    "pspnet": smp.PSPNet,
    "pan": smp.PAN,
    "deeplabv3": smp.DeepLabV3,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


def get_seg_model_pytorch(
    arch="unet",
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    n_classes=5,
):
    """
    Create a PyTorch segmentation model via SMP.

    Parameters
    ----------
    arch : str
        Architecture name (see AVAILABLE_ARCHITECTURES).
    encoder_name : str
        Backbone encoder (e.g. "resnet34", "efficientnet-b4", "mit_b2").
    encoder_weights : str or None
        Pretrained weights for the encoder ("imagenet" or None).
    in_channels : int
        Number of input channels (3 for RGB).
    n_classes : int
        Number of segmentation classes.

    Returns
    -------
    torch.nn.Module
        Segmentation model whose forward() returns (B, n_classes, H, W) logits.
    """
    arch_lower = arch.lower()
    if arch_lower not in AVAILABLE_ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{arch}'. "
            f"Choose from: {list(AVAILABLE_ARCHITECTURES.keys())}"
        )

    model_cls = AVAILABLE_ARCHITECTURES[arch_lower]
    model = model_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=n_classes,
    )
    return model
