"""
U-Net Model for FMB Parcel Boundary Segmentation
Uses segmentation_models_pytorch with ResNet34 encoder and ImageNet pre-trained weights
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class FMBParcelSegmentationModel(nn.Module):
    """
    U-Net model for semantic segmentation of parcel boundaries.

    Architecture:
    - Encoder: ResNet34 (pre-trained on ImageNet)
    - Decoder: U-Net style decoder with spatial-channel attention (scSE)
    - Output: Single channel logits for binary boundary segmentation

    Designed specifically for thin boundary segmentation where positive
    pixels (boundaries) are a tiny fraction of total pixels.
    """

    def __init__(
        self,
        num_classes: int = 1,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3
    ):
        """
        Args:
            num_classes: Number of output classes (1 for binary boundary segmentation)
            encoder_name: Encoder backbone (default: resnet34)
            encoder_weights: Pre-trained weights (default: imagenet)
            in_channels: Input image channels (3 for RGB)
        """
        super().__init__()

        logger.info(
            f"Initializing U-Net with {encoder_name} encoder "
            f"({encoder_weights} weights)"
        )

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,  # Raw logits for loss computation
            decoder_use_batchnorm=True,
            decoder_attention_type='scse'  # Helps preserve thin boundaries
        )

        self.num_classes = num_classes
        self.encoder_name = encoder_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input batch, shape (B, 3, 512, 512)

        Returns:
            Output logits, shape (B, 1, 512, 512)
        """
        return self.model(x)

    def get_model_info(self) -> Dict:
        """Return model information including parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return {
            'architecture': 'U-Net',
            'encoder': self.encoder_name,
            'classes': self.num_classes,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss for boundary segmentation.

    BCE (Binary Cross-Entropy): Strong pixel-wise classification signal
    Dice Loss: Handles extreme class imbalance (few boundary pixels vs many background)

    The combination ensures the model learns both pixel-level accuracy
    and region-level overlap quality, critical for thin boundary preservation.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1e-6
    ):
        """
        Args:
            bce_weight: Weight for BCE loss component
            dice_weight: Weight for Dice loss component
            smooth: Smoothing factor for Dice (avoids division by zero)
        """
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce_loss = nn.BCELoss()

        logger.info(f"Initialized CombinedLoss: BCE({bce_weight}) + Dice({dice_weight})")

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            predictions: Model logits, shape (B, 1, H, W)
            targets: Ground truth masks, shape (B, 1, H, W), values {0, 1}

        Returns:
            Scalar loss value
        """
        pred_probs = torch.sigmoid(predictions)

        # BCE Loss (pixel-wise classification)
        bce = self.bce_loss(pred_probs, targets)

        # Dice Loss (region-level overlap)
        intersection = (pred_probs * targets).sum()
        union = pred_probs.sum() + targets.sum()
        dice = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)

        return self.bce_weight * bce + self.dice_weight * dice


def create_model(
    device: torch.device,
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    num_classes: int = 1
) -> FMBParcelSegmentationModel:
    """
    Create and return a U-Net model on the specified device.

    Args:
        device: Device to place the model on
        encoder_name: Encoder backbone name
        encoder_weights: Pre-trained weights source
        num_classes: Number of output classes

    Returns:
        Initialized FMBParcelSegmentationModel
    """
    model = FMBParcelSegmentationModel(
        num_classes=num_classes,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights
    )
    model = model.to(device)

    info = model.get_model_info()
    logger.info(
        f"Model created: {info['total_parameters']:,} total params, "
        f"{info['trainable_parameters']:,} trainable"
    )
    return model
