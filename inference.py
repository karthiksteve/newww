"""
Inference script for FMB Parcel Boundary Segmentation
Loads trained model and predicts boundary masks on new FMB images
"""

import torch
import cv2
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import Tuple, Optional
import json

from model import FMBParcelSegmentationModel
from utils import get_device, load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def remove_small_objects(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Remove connected components smaller than min_area (noise removal)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    return mask


def morphological_cleanup(mask: np.ndarray) -> np.ndarray:
    """Close small gaps in boundaries, then thin to 1px where possible."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    try:
        mask = cv2.ximgproc.thinning(mask, cv2.ximgproc.THINNING_ZHANGSUEN)
    except AttributeError:
        pass
    return mask


def postprocess_mask(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Full post-processing pipeline: noise removal → morphological cleanup."""
    mask = remove_small_objects(mask, min_area)
    mask = morphological_cleanup(mask)
    return mask


class FMBParcelInference:
    """
    Inference engine for FMB parcel boundary segmentation.

    Usage:
    1. Load trained model from checkpoint
    2. Preprocess input FMB image
    3. Run inference to get probability map
    4. Apply threshold to get binary boundary mask
    5. Save predicted mask
    """

    TARGET_SIZE = 512

    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        threshold: float = 0.5,
        postprocess: bool = True
    ):
        """
        Args:
            model_path: Path to trained model checkpoint (.pth)
            device: Device to run inference on (auto-detected if None)
            threshold: Threshold for binary prediction (default: 0.5)
            postprocess: Apply cleanup (remove noise, close gaps, skeletonize)
        """
        self.device = device or get_device()
        self.threshold = threshold
        self.postprocess = postprocess

        self.model = FMBParcelSegmentationModel(num_classes=1)
        self.model = self.model.to(self.device)
        load_checkpoint(model_path, self.model, device=self.device)
        self.model.eval()
        logger.info(f"Loaded model from: {model_path}")

    def preprocess_image(
        self, image_path: str
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Load and preprocess an FMB image for inference.

        Args:
            image_path: Path to FMB image

        Returns:
            image_tensor: (1, 3, 512, 512) normalized to [0, 1]
            original_shape: (height, width) of original image
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        original_shape = image.shape[:2]

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image, (self.TARGET_SIZE, self.TARGET_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        image = image.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dim

        return image_tensor, original_shape

    @torch.no_grad()
    def predict(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on an FMB image.

        Args:
            image_path: Path to FMB image

        Returns:
            predicted_mask: Binary mask (0/255) at original image size
            probability_map: Confidence map [0, 1] at original image size
        """
        image_tensor, original_shape = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)

        logger.info(f"Running inference on: {Path(image_path).name}")
        logits = self.model(image_tensor)

        probabilities = torch.sigmoid(logits)
        prob_map = probabilities.squeeze().cpu().numpy()

        binary_mask = (prob_map > self.threshold).astype(np.uint8) * 255

        if self.postprocess:
            binary_mask = postprocess_mask(binary_mask)

        H, W = original_shape
        binary_mask = cv2.resize(
            binary_mask, (W, H), interpolation=cv2.INTER_NEAREST
        )
        prob_map = cv2.resize(
            prob_map, (W, H), interpolation=cv2.INTER_LINEAR
        )

        boundary_pixels = int((binary_mask > 0).sum())
        total_pixels = binary_mask.size
        logger.info(
            f"Prediction complete — {boundary_pixels} boundary pixels "
            f"({boundary_pixels / total_pixels * 100:.2f}%)"
        )

        return binary_mask, prob_map

    def save_prediction(
        self,
        predicted_mask: np.ndarray,
        probability_map: np.ndarray,
        output_dir: str,
        image_name: str
    ) -> dict:
        """
        Save predicted boundary mask and probability map.

        Args:
            predicted_mask: Binary mask (0/255)
            probability_map: Confidence map [0, 1]
            output_dir: Output directory
            image_name: Input image filename

        Returns:
            Dict of saved file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        base_name = Path(image_name).stem

        mask_file = output_path / f"{base_name}_predicted_mask.png"
        cv2.imwrite(str(mask_file), predicted_mask)

        prob_file = output_path / f"{base_name}_probability_map.png"
        cv2.imwrite(str(prob_file), (probability_map * 255).astype(np.uint8))

        logger.info(f"Predicted mask saved: {mask_file}")
        logger.info(f"Probability map saved: {prob_file}")

        return {
            'mask': str(mask_file),
            'probability': str(prob_file)
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run inference on FMB images using trained segmentation model"
    )
    parser.add_argument(
        '--model', type=str, default='./outputs/best_model.pth',
        help='Path to trained model checkpoint (default: ./outputs/best_model.pth)'
    )
    parser.add_argument(
        '--image', type=str, default=None,
        help='Path to single FMB image'
    )
    parser.add_argument(
        '--image-dir', type=str, default=None,
        help='Path to directory of FMB images for batch processing'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./outputs',
        help='Directory to save predicted masks'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.5,
        help='Threshold for binary prediction (default: 0.5)'
    )
    parser.add_argument(
        '--no-postprocess', action='store_true',
        help='Disable post-processing (noise removal, closing, skeletonize)'
    )

    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Either --image or --image-dir must be provided")

    engine = FMBParcelInference(
        model_path=args.model,
        threshold=args.threshold,
        postprocess=not args.no_postprocess
    )

    if args.image:
        logger.info(f"Processing single image: {args.image}")
        mask, prob = engine.predict(args.image)
        paths = engine.save_prediction(
            mask, prob, args.output_dir, Path(args.image).name
        )
        logger.info(f"Inference complete. Mask: {paths['mask']}")

    elif args.image_dir:
        image_dir = Path(args.image_dir)
        extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp']
        results = {}

        for ext in extensions:
            for img_file in image_dir.glob(f"*{ext}"):
                try:
                    logger.info(f"Processing: {img_file.name}")
                    mask, prob = engine.predict(str(img_file))
                    paths = engine.save_prediction(
                        mask, prob, args.output_dir, img_file.name
                    )
                    results[img_file.name] = {'status': 'success'}
                except Exception as e:
                    logger.error(f"Error processing {img_file.name}: {e}")
                    results[img_file.name] = {'status': 'error', 'error': str(e)}

        success = sum(1 for r in results.values() if r['status'] == 'success')
        failed = sum(1 for r in results.values() if r['status'] == 'error')
        logger.info(f"Batch complete: {success} succeeded, {failed} failed")


if __name__ == "__main__":
    main()
