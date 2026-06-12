"""
Visualization and Metrics Evaluation Script
Shows original image, ground truth mask, predicted mask side-by-side
Computes IoU, Dice, Precision, Recall across the dataset
"""

import torch
import cv2
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import List, Dict
import json

from dataset import FMBParcelDataset
from model import FMBParcelSegmentationModel
from utils import (
    SegmentationMetrics,
    get_device,
    load_checkpoint,
    visualize_segmentation
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluate trained model on validation data.
    Generates side-by-side visualizations and comprehensive metrics report.
    """

    def __init__(
        self,
        model_path: str,
        images_dir: str,
        masks_dir: str,
        output_dir: str = "./evaluation",
        threshold: float = 0.65
    ):
        self.device = get_device()
        self.threshold = threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading model...")
        self.model = FMBParcelSegmentationModel(num_classes=1)
        self.model = self.model.to(self.device)
        load_checkpoint(model_path, self.model, device=self.device)
        self.model.eval()

        logger.info("Loading dataset...")
        self.dataset = FMBParcelDataset(images_dir, masks_dir, verify_data=True)

    @torch.no_grad()
    def evaluate(self) -> Dict:
        """Run evaluation on entire dataset and return aggregated metrics."""
        logger.info(f"Evaluating on {len(self.dataset)} samples...")

        all_metrics = {'iou': [], 'dice': [], 'precision': [], 'recall': []}

        for idx in range(len(self.dataset)):
            image, mask = self.dataset[idx]
            image_batch = image.unsqueeze(0).to(self.device)

            prediction = self.model(image_batch)

            metrics = SegmentationMetrics.compute_metrics(
                prediction, mask.unsqueeze(0).to(self.device), self.threshold
            )
            for key in all_metrics:
                all_metrics[key].append(metrics[key])

            if (idx + 1) % max(1, len(self.dataset) // 10) == 0:
                logger.info(f"  Processed {idx + 1}/{len(self.dataset)}")

        stats = {}
        for key, values in all_metrics.items():
            stats[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }

        stats['num_samples'] = len(self.dataset)
        stats['threshold'] = self.threshold
        return stats

    @torch.no_grad()
    def create_visualizations(self, num_samples: int = 10) -> None:
        """
        Create side-by-side visualizations of predictions.

        Each visualization shows:
        - Left: Original FMB image
        - Center: Ground truth boundary mask
        - Right: Predicted boundary mask

        Args:
            num_samples: Number of samples to visualize
        """
        num_samples = min(num_samples, len(self.dataset))

        indices = np.random.choice(
            len(self.dataset), num_samples, replace=False
        )

        logger.info(f"Creating {num_samples} visualizations...")

        for i, idx in enumerate(indices):
            image, mask = self.dataset[idx]
            image_batch = image.unsqueeze(0).to(self.device)
            prediction = self.model(image_batch)

            out_path = self.output_dir / f"sample_{i:02d}.png"
            visualize_segmentation(
                image,
                mask,
                prediction.squeeze(0),
                output_path=str(out_path),
                title=f"FMB Sample {idx}",
                threshold=self.threshold
            )

    def print_report(self, stats: Dict) -> None:
        """Print formatted evaluation report."""
        print("\n" + "=" * 60)
        print("FMB PARCEL BOUNDARY SEGMENTATION - EVALUATION REPORT")
        print("=" * 60)
        print(f"Samples evaluated: {stats['num_samples']}")
        print(f"Threshold: {stats['threshold']}")
        print("-" * 60)
        print(f"{'Metric':<12} {'Mean':<8} {'Std':<8} {'Min':<8} {'Max':<8}")
        print("-" * 60)
        for metric in ['iou', 'dice', 'precision', 'recall']:
            s = stats[metric]
            print(
                f"{metric.upper():<12} {s['mean']:<8.4f} {s['std']:<8.4f} "
                f"{s['min']:<8.4f} {s['max']:<8.4f}"
            )
        print("-" * 60)

        miou = stats['iou']['mean']
        if miou > 0.7:
            print("VERDICT: Excellent boundary segmentation")
        elif miou > 0.6:
            print("VERDICT: Good - may benefit from fine-tuning")
        elif miou > 0.5:
            print("VERDICT: Fair - needs improvement")
        else:
            print("VERDICT: Poor - model needs significant improvement")
        print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained model with visualizations and metrics"
    )
    parser.add_argument(
        '--model', type=str, required=True,
        help='Path to trained model checkpoint'
    )
    parser.add_argument(
        '--images-dir', type=str, required=True,
        help='Path to images directory'
    )
    parser.add_argument(
        '--masks-dir', type=str, required=True,
        help='Path to masks directory'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./evaluation',
        help='Directory to save visualizations'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.65,
        help='Prediction threshold'
    )
    parser.add_argument(
        '--num-samples', type=int, default=10,
        help='Number of samples to visualize'
    )

    args = parser.parse_args()

    evaluator = Evaluator(
        model_path=args.model,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        output_dir=args.output_dir,
        threshold=args.threshold
    )

    stats = evaluator.evaluate()
    evaluator.print_report(stats)
    evaluator.create_visualizations(args.num_samples)

    with open(Path(args.output_dir) / "evaluation_metrics.json", 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Evaluation complete. Results in: {args.output_dir}")


if __name__ == "__main__":
    main()
