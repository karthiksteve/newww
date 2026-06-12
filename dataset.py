"""
FMB Parcel Boundary Segmentation Dataset
Handles image-mask verification, loading, and preprocessing for semantic segmentation
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import logging
import albumentations as A

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FMBParcelDataset(Dataset):
    """
    PyTorch Dataset for FMB Parcel Boundary Segmentation

    Expected directory structure:
    - data/images/: Original FMB images (any standard format: jpg, png, tiff)
    - data/masks/: Binary masks where white (255) = boundary, black (0) = background

    Features:
    - Verifies every image has a corresponding mask
    - Handles corrupt/missing data gracefully with error handling
    - Resizes to 512x512 preserving thin boundaries via INTER_NEAREST for masks
    - Normalizes images to [0,1]
    - Converts masks to binary tensors {0, 1}
    - Supports train/val split
    """

    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}
    TARGET_SIZE = 512

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        verify_data: bool = True,
        augment: bool = False
    ):
        """
        Args:
            images_dir: Path to directory containing original FMB images
            masks_dir: Path to directory containing binary boundary masks
            verify_data: Whether to verify image-mask correspondence at init
            augment: Apply data augmentation (rotation, flip, brightness/contrast)
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.augment = augment

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")

        self.image_files = self._get_valid_image_files()
        logger.info(f"Found {len(self.image_files)} valid images")

        if len(self.image_files) == 0:
            raise ValueError(f"No valid images found in {self.images_dir}")

        if verify_data:
            self._verify_image_mask_pairs()

        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1, contrast_limit=0.1, p=0.5
                ),
            ])
            logger.info("Data augmentation enabled")

    def _get_valid_image_files(self) -> List[Path]:
        """Get sorted list of valid image files, excluding hidden/unsupported files."""
        valid_files = []
        for img_path in self.images_dir.iterdir():
            if img_path.is_file() and not img_path.name.startswith('.'):
                if img_path.suffix.lower() in self.SUPPORTED_FORMATS:
                    valid_files.append(img_path)
        return sorted(valid_files)

    def _verify_image_mask_pairs(self) -> None:
        """
        Verify every image has a corresponding readable mask.
        Removes unpaired images and warns about missing or corrupt files.
        """
        valid_pairs = []
        missing_masks = []

        for img_path in self.image_files:
            mask_path = self.masks_dir / img_path.name

            if mask_path.exists():
                try:
                    img = cv2.imread(str(img_path))
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

                    if img is None:
                        logger.warning(f"Cannot read image (corrupt?): {img_path.name}")
                        continue
                    if mask is None:
                        logger.warning(f"Cannot read mask (corrupt?): {mask_path.name}")
                        continue

                    valid_pairs.append(img_path)
                except Exception as e:
                    logger.warning(f"Error reading {img_path.name}: {e}")
                    continue
            else:
                missing_masks.append(img_path.name)

        if missing_masks:
            logger.warning(f"Missing masks for {len(missing_masks)} images:")
            for name in missing_masks[:5]:
                logger.warning(f"  - {name}")
            if len(missing_masks) > 5:
                logger.warning(f"  ... and {len(missing_masks) - 5} more")

        self.image_files = valid_pairs
        logger.info(f"Verified {len(self.image_files)} valid image-mask pairs")

        if len(self.image_files) == 0:
            raise ValueError("No valid image-mask pairs found after verification!")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and preprocess one image-mask pair.

        Returns:
            image: (3, 512, 512) tensor normalized to [0, 1]
            mask: (1, 512, 512) binary tensor with values {0, 1}
        """
        img_path = self.image_files[idx]
        mask_path = self.masks_dir / img_path.name

        try:
            image = cv2.imread(str(img_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                raise IOError(f"Cannot read file: {img_path.name}")

            # Convert BGR (OpenCV default) to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Resize to 512x512
            image = cv2.resize(
                image, (self.TARGET_SIZE, self.TARGET_SIZE),
                interpolation=cv2.INTER_LINEAR
            )
            # Use INTER_NEAREST for masks to preserve thin boundary pixels
            mask = cv2.resize(
                mask, (self.TARGET_SIZE, self.TARGET_SIZE),
                interpolation=cv2.INTER_NEAREST
            )

            # Apply data augmentation (same transform to image and mask)
            if self.augment:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']

            # Normalize image to [0, 1]
            image = image.astype(np.float32) / 255.0

            # Convert mask to binary: threshold at 127 to handle anti-aliasing
            mask = (mask > 127).astype(np.float32)

            # Convert to tensors
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()
            mask = torch.from_numpy(mask[np.newaxis, :, :]).float()

            return image, mask

        except Exception as e:
            logger.error(f"Error loading sample {idx} ({img_path.name}): {e}")
            raise


def create_data_loaders(
    images_dir: str,
    masks_dir: str,
    train_split: float = 0.8,
    batch_size: int = 4,
    num_workers: int = 0,
    seed: int = 42,
    device: Optional[torch.device] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation DataLoaders with an 80/20 split.

    Args:
        images_dir: Path to images directory
        masks_dir: Path to masks directory
        train_split: Fraction of data for training (default: 0.8)
        batch_size: Batch size for dataloaders
        num_workers: Number of data loading workers
        seed: Random seed for reproducible split

    Returns:
        Tuple of (train_loader, val_loader)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    full_dataset = FMBParcelDataset(images_dir, masks_dir, verify_data=True)

    total_size = len(full_dataset)
    train_size = int(total_size * train_split)
    val_size = total_size - train_size

    logger.info(f"Dataset split: {train_size} train, {val_size} validation ({train_split*100:.0f}/{100-train_split*100:.0f})")

    train_indices, val_indices = random_split(
        range(total_size),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    train_dataset = FMBParcelDataset(images_dir, masks_dir, verify_data=False, augment=True)
    val_dataset = FMBParcelDataset(images_dir, masks_dir, verify_data=False, augment=False)

    train_dataset.image_files = [full_dataset.image_files[i] for i in train_indices]
    val_dataset.image_files = [full_dataset.image_files[i] for i in val_indices]

    if device is None:
        from utils import get_device
        device = get_device()

    use_pin = device.type in ('cuda', 'xpu')

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin
    )

    logger.info(f"Created dataloaders with batch size: {batch_size}")
    return train_loader, val_loader
