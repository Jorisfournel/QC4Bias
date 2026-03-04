"""
PyTorch segmentation model factory.

Supports three backends:
  1. segmentation_models_pytorch (SMP) — UNet, UNet++, DeepLabV3+, FPN,
     Segformer, DPT, UPerNet, etc.  (SMP >= 0.5)
  2. MedSAM — Medical Segment Anything Model with multi-class head.
  3. DINOv2 — Meta's self-supervised ViT-B/14 with lightweight conv decoder.
     Note: DINOv2 uses patch_size=14 (stride=14, not a power of 2), which is
     incompatible with SMP's DPT/UPerNet decoders. Use arch="dinov2" for a
     self-contained timm-based wrapper.

All models share the same I/O contract:
  input  (B, 3, H, W)  float [0, 1]
  output (B, n_classes, H, W)  logits (before softmax)

Speed guide (128×128 inputs, batch 8, RTX 3500):
  Fastest  : segformer (mit_b0), unet (mobilenet_v2), fpn (resnet18)
  Balanced : deeplabv3plus (resnet34/efficientnet-b2)
  Slowest  : medsam (1024×1024 internal, sequential decoder)

DINOv2 note: target_size must be a multiple of 14 (e.g. 196).
  Pass target_size=196 in pytorch_parameters; it is picked up automatically.
"""

import segmentation_models_pytorch as smp


# ── SMP architecture registry (SMP 0.5) ──────────────────────────────────────
# CNN-based
AVAILABLE_ARCHITECTURES = {
    "unet":          smp.Unet,
    "unetplusplus":  smp.UnetPlusPlus,
    "manet":         smp.MAnet,
    "linknet":       smp.Linknet,
    "fpn":           smp.FPN,
    "pspnet":        smp.PSPNet,
    "pan":           smp.PAN,
    "deeplabv3":     smp.DeepLabV3,
    "deeplabv3plus": smp.DeepLabV3Plus,
    # Transformer-based (SMP 0.5+)
    "segformer":     smp.Segformer,   # MiT-B0..B5 encoders — fast & accurate
    "dpt":           smp.DPT,         # Dense Prediction Transformer
    "upernet":       smp.UPerNet,     # Unified Perceptual Parsing
}


def get_seg_model_pytorch(
    arch="unet",
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    n_classes=5,
    **kwargs,
):
    """
    Create a PyTorch segmentation model.

    Parameters
    ----------
    arch : str
        Architecture key from AVAILABLE_ARCHITECTURES, or "medsam".
        Transformer architectures (segformer, dpt, upernet) use
        ``encoder_name`` such as "mit_b0".."mit_b5".
    encoder_name : str
        SMP backbone encoder. Examples:
          CNN  : "resnet34", "efficientnet-b4", "mobilenet_v2"
          ViT  : "mit_b0", "mit_b2" (for segformer/dpt/upernet)
    encoder_weights : str or None
        Pretrained weights ("imagenet") or None.
    in_channels : int
        Number of input channels (3 for RGB).
    n_classes : int
        Number of segmentation classes.
    **kwargs
        Forwarded to the model constructor.
        MedSAM-specific: ``checkpoint_path``, ``freeze_encoder``,
        ``freeze_decoder``.

    Returns
    -------
    torch.nn.Module
        Model whose forward() returns (B, n_classes, H, W) logits.
    """
    arch_lower = arch.lower()

    # ── DINOv2 backend ──
    # DINOv2 patch_size=14 → stride=14 (not a power of 2): incompatible with
    # SMP DPT/UPerNet decoders. Uses a dedicated timm-based wrapper instead.
    if arch_lower == "dinov2":
        from qc4bias.segmentation.models.dinov2_model import get_seg_model_dinov2

        return get_seg_model_dinov2(
            model_name=encoder_name,
            n_classes=n_classes,
            target_size=kwargs.get("target_size", 196),
            pretrained=encoder_weights is not None,
            freeze_backbone=kwargs.get("freeze_backbone", False),
        )

    # ── MedSAM backend ──
    if arch_lower == "medsam":
        from qc4bias.segmentation.models.medsam_model import get_seg_model_medsam

        return get_seg_model_medsam(
            checkpoint_path=kwargs.get("checkpoint_path", "medsam_vit_b.pth"),
            n_classes=n_classes,
            target_size=128,
            freeze_encoder=kwargs.get("freeze_encoder", False),
            freeze_decoder=kwargs.get("freeze_decoder", False),
        )

    # ── SMP backend ──
    if arch_lower not in AVAILABLE_ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{arch}'. "
            f"Choose from: {sorted(AVAILABLE_ARCHITECTURES) + ['dinov2', 'medsam']}"
        )

    model_cls = AVAILABLE_ARCHITECTURES[arch_lower]
    return model_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=n_classes,
    )
