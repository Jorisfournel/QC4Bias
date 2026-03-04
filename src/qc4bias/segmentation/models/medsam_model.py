"""
MedSAM segmentation backend for cardiac MRI.

Wraps Meta's Segment Anything Model (SAM) fine-tuned on medical images
(MedSAM) for multi-class segmentation. A lightweight convolutional head
is added on top of the frozen/fine-tunable SAM decoder to produce
multi-class output.

Requirements:
    pip install segment-anything
    Download MedSAM weights from:
    https://drive.google.com/drive/folders/1ETWmi4AiniJeWOt6HAsYgTjYv_fkgzoN

Input:  (B, 3, 128, 128) RGB float tensor [0, 1]
Output: (B, n_classes, 128, 128) logits (before softmax)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from segment_anything import sam_model_registry
except ImportError:
    sam_model_registry = None


class MedSAMMultiClass(nn.Module):
    """
    MedSAM adapted for multi-class 2D segmentation.

    Architecture:
        - SAM ViT-B image encoder (1024x1024 input)
        - SAM prompt encoder (full-image bounding box, frozen)
        - SAM mask decoder → (B, 1, 256, 256) binary logits
        - Custom multi-class head → (B, n_classes, 256, 256) → resized to target

    Parameters
    ----------
    checkpoint_path : str
        Path to medsam_vit_b.pth weights.
    n_classes : int
        Number of segmentation classes (default 5).
    target_size : int
        Spatial output size (default 128, matching your pipeline).
    freeze_encoder : bool
        If True, freeze image encoder for faster/cheaper fine-tuning.
    freeze_decoder : bool
        If True, freeze SAM mask decoder too (only train the head).
    """

    SAM_SIZE = 1024
    DECODER_SIZE = 256

    def __init__(
        self,
        checkpoint_path,
        n_classes=5,
        target_size=128,
        freeze_encoder=False,
        freeze_decoder=False,
    ):
        super().__init__()

        if sam_model_registry is None:
            raise ImportError(
                "segment-anything is required for MedSAM. "
                "Install with: pip install segment-anything"
            )

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint MedSAM introuvable : {checkpoint_path}\n"
                "Téléchargez-le avec :\n"
                "  wget -O Weights/medsam_vit_b.pth "
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            )
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.n_classes = n_classes
        self.target_size = target_size

        # Prompt encoder is always frozen (by design in MedSAM)
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.image_encoder.parameters():
                p.requires_grad = False

        if freeze_decoder:
            for p in self.mask_decoder.parameters():
                p.requires_grad = False

        # Multi-class head on top of SAM's single-channel decoder output
        self.multiclass_head = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, n_classes, kernel_size=1),
        )

    def forward(self, images):
        """
        Parameters
        ----------
        images : torch.Tensor
            (B, 3, 128, 128) float tensor normalized to [0, 1].

        Returns
        -------
        logits : torch.Tensor
            (B, n_classes, 128, 128) raw logits.
        """
        B = images.shape[0]
        device = images.device

        # Upscale to SAM's expected 1024x1024
        images_1024 = F.interpolate(
            images, size=(self.SAM_SIZE, self.SAM_SIZE),
            mode="bilinear", align_corners=False,
        )

        # Image encoding — run under no_grad when encoder is frozen to avoid
        # storing activation tensors needed for backward (saves ~3-4 GB VRAM)
        if self.freeze_encoder:
            with torch.no_grad():
                image_embedding = self.image_encoder(images_1024)
        else:
            image_embedding = self.image_encoder(images_1024)

        # SAM's prompt_encoder and mask_decoder do not support true batching —
        # process each sample individually and concatenate.
        box_single = torch.tensor(
            [[[0, 0, self.SAM_SIZE, self.SAM_SIZE]]],
            dtype=torch.float, device=device,
        )  # (1, 1, 4)

        low_res_list = []
        for i in range(B):
            sparse_emb, dense_emb = self.prompt_encoder(
                points=None, boxes=box_single, masks=None,
            )
            lr, _ = self.mask_decoder(
                image_embeddings=image_embedding[i : i + 1],
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
            low_res_list.append(lr)

        low_res_logits = torch.cat(low_res_list, dim=0)  # (B, 1, 256, 256)

        # Multi-class projection → (B, n_classes, 256, 256)
        mc_logits = self.multiclass_head(low_res_logits)

        # Resize to target → (B, n_classes, 128, 128)
        mc_logits = F.interpolate(
            mc_logits, size=(self.target_size, self.target_size),
            mode="bilinear", align_corners=False,
        )

        return mc_logits


def get_seg_model_medsam(
    checkpoint_path,
    n_classes=5,
    target_size=128,
    freeze_encoder=False,
    freeze_decoder=False,
):
    """
    Factory function matching the SMP model factory interface.

    Parameters
    ----------
    checkpoint_path : str
        Path to medsam_vit_b.pth.
    n_classes : int
        Number of segmentation classes.
    target_size : int
        Output spatial resolution.
    freeze_encoder : bool
        Freeze ViT encoder weights.
    freeze_decoder : bool
        Freeze SAM decoder weights.

    Returns
    -------
    MedSAMMultiClass
        Model ready for training or inference.
    """
    return MedSAMMultiClass(
        checkpoint_path=checkpoint_path,
        n_classes=n_classes,
        target_size=target_size,
        freeze_encoder=freeze_encoder,
        freeze_decoder=freeze_decoder,
    )
