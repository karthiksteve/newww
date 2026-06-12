"""
Training script for FMB Parcel Boundary Segmentation
Complete training pipeline with 50 epochs, validation, and checkpoint saving
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Dict, Optional

from dataset import create_data_loaders
from model import FMBParcelSegmentationModel, CombinedLoss
from utils import (
    SegmentationMetrics,
    plot_training_curves,
    get_device,
    save_checkpoint,
    load_checkpoint
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for FMB parcel boundary segmentation model.

    Handles:
    - Training and validation loops
    - Model checkpointing (best model saved as best_model.pth)
    - Learning rate scheduling via ReduceLROnPlateau
    - Metrics tracking (IoU, Dice, Precision, Recall)
    - Loss curve plotting
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        output_dir: Path,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 10
    ):
        self.model = model
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=patience,
            min_lr=1e-6
        )

        self.loss_fn = CombinedLoss(bce_weight=1.0, dice_weight=1.0)
        self.metrics_calculator = SegmentationMetrics()

        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.train_metrics_history = []
        self.val_metrics_history = []

    def train_epoch(
        self, train_loader, epoch: int
    ) -> Tuple[float, Dict]:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        all_predictions = []
        all_targets = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} [TRAIN]", leave=False)

        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(images)
            loss = self.loss_fn(predictions, masks)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            all_predictions.append(predictions.detach())
            all_targets.append(masks.detach())

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        metrics = SegmentationMetrics.compute_batch_metrics(all_predictions, all_targets)
        avg_loss = total_loss / max(num_batches, 1)

        logger.info(
            f"Epoch {epoch:03d} [TRAIN] - Loss: {avg_loss:.4f} | "
            f"IoU: {metrics['iou']:.4f} | Dice: {metrics['dice']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f}"
        )
        return avg_loss, metrics

    def validate(
        self, val_loader, epoch: int
    ) -> Tuple[float, Dict]:
        """Run one validation epoch."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch:03d} [VAL]", leave=False)

            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)

                predictions = self.model(images)
                loss = self.loss_fn(predictions, masks)

                total_loss += loss.item()
                num_batches += 1

                all_predictions.append(predictions.detach())
                all_targets.append(masks.detach())

                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        metrics = SegmentationMetrics.compute_batch_metrics(all_predictions, all_targets)
        avg_loss = total_loss / max(num_batches, 1)

        logger.info(
            f"Epoch {epoch:03d} [VAL] - Loss: {avg_loss:.4f} | "
            f"IoU: {metrics['iou']:.4f} | Dice: {metrics['dice']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f}"
        )
        return avg_loss, metrics

    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = 50,
        resume_from: Optional[str] = None
    ) -> Dict:
        """
        Full training loop.

        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            num_epochs: Number of epochs to train (default: 50)
            resume_from: Path to checkpoint to resume from (optional)

        Returns:
            Dict with training history
        """
        start_epoch = 1

        if resume_from:
            checkpoint = load_checkpoint(
                resume_from, self.model, self.optimizer, self.device
            )
            start_epoch = checkpoint['epoch'] + 1
            self.best_val_loss = checkpoint.get('loss', float('inf'))

        logger.info(
            f"Training for {num_epochs} epochs "
            f"(starting from epoch {start_epoch})"
        )

        for epoch in range(start_epoch, start_epoch + num_epochs):
            train_loss, train_metrics = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            self.train_metrics_history.append(train_metrics)

            val_loss, val_metrics = self.validate(val_loader, epoch)
            self.val_losses.append(val_loss)
            self.val_metrics_history.append(val_metrics)

            self.scheduler.step(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = self.output_dir / "best_model.pth"
                save_checkpoint(
                    epoch, self.model, self.optimizer, val_loss, best_path,
                    is_best=True
                )

            if epoch % 10 == 0:
                ckpt_path = self.output_dir / f"checkpoint_epoch_{epoch:03d}.pth"
                save_checkpoint(
                    epoch, self.model, self.optimizer, val_loss, ckpt_path
                )

        logger.info("Training complete!")
        return self.get_training_history()

    def get_training_history(self) -> Dict:
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics_history,
            'val_metrics': self.val_metrics_history,
            'best_val_loss': self.best_val_loss
        }

    def save_training_artifacts(self):
        """Save loss curves and training history plot."""
        loss_path = self.output_dir / "training_curves.png"
        plot_training_curves(
            self.train_losses,
            self.val_losses,
            self.train_metrics_history,
            self.val_metrics_history,
            output_path=str(loss_path)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train U-Net for FMB parcel boundary segmentation"
    )
    parser.add_argument(
        '--images-dir', type=str, required=True,
        help='Path to directory containing FMB images'
    )
    parser.add_argument(
        '--masks-dir', type=str, required=True,
        help='Path to directory containing boundary masks'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./outputs',
        help='Directory to save models and outputs'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Number of training epochs (default: 50)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=4,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning-rate', type=float, default=1e-3,
        help='Initial learning rate'
    )
    parser.add_argument(
        '--weight-decay', type=float, default=1e-4,
        help='L2 regularization weight'
    )
    parser.add_argument(
        '--resume-from', type=str, default=None,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--num-workers', type=int, default=0,
        help='Number of data loading workers'
    )

    args = parser.parse_args()

    device = get_device()

    logger.info("Loading dataset and creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        train_split=0.8,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device
    )

    logger.info("Creating U-Net model...")
    model = FMBParcelSegmentationModel(
        num_classes=1,
        encoder_name="resnet34",
        encoder_weights="imagenet"
    )
    model = model.to(device)

    trainer = Trainer(
        model=model,
        device=device,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=10
    )

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        resume_from=args.resume_from
    )

    trainer.save_training_artifacts()

    logger.info(f"Best model saved to: {Path(args.output_dir) / 'best_model.pth'}")
    logger.info(f"Training curves saved to: {Path(args.output_dir) / 'training_curves.png'}")


if __name__ == "__main__":
    main()
