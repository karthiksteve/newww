"""
Utility functions for FMB Parcel Segmentation
Metrics computation, visualization, checkpoint management, and device helpers
"""

import torch
import numpy as np
from typing import Tuple, Dict, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import logging

logger = logging.getLogger(__name__)


class SegmentationMetrics:
    """
    Segmentation metrics for boundary detection.

    Computes:
    - IoU (Intersection over Union / Jaccard Index)
    - Dice Score (F1 Score)
    - Precision (TP / (TP + FP))
    - Recall (TP / (TP + FN))
    """

    @staticmethod
    def compute_metrics(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        threshold: float = 0.5,
        smooth: float = 1e-6
    ) -> Dict[str, float]:
        """
        Compute segmentation metrics for a batch.

        Args:
            predictions: Shape (B, 1, H, W) — logits or probabilities
            targets: Shape (B, 1, H, W) — binary {0, 1}
            threshold: Threshold for binary conversion
            smooth: Smoothing to prevent division by zero

        Returns:
            Dict with iou, dice, precision, recall
        """
        # Handle raw logits (negative values present)
        if predictions.min() < 0:
            pred_binary = (torch.sigmoid(predictions) > threshold).float()
        else:
            pred_binary = (predictions > threshold).float()

        targets_binary = targets.float()

        pred_flat = pred_binary.view(-1)
        target_flat = targets_binary.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection

        # IoU (Jaccard Index)
        iou = intersection / (union + smooth)

        # Dice Score (F1)
        dice = (2.0 * intersection) / (pred_flat.sum() + target_flat.sum() + smooth)

        # Precision
        true_positives = intersection
        false_positives = pred_flat.sum() - intersection
        precision = true_positives / (true_positives + false_positives + smooth)

        # Recall
        false_negatives = target_flat.sum() - intersection
        recall = true_positives / (true_positives + false_negatives + smooth)

        return {
            'iou': iou.item(),
            'dice': dice.item(),
            'precision': precision.item(),
            'recall': recall.item()
        }

    @staticmethod
    def compute_batch_metrics(
        predictions_list: list,
        targets_list: list,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute average metrics across a list of prediction/target batches.

        Args:
            predictions_list: List of prediction tensors
            targets_list: List of target tensors
            threshold: Classification threshold

        Returns:
            Dict with averaged metrics
        """
        all_metrics = {'iou': [], 'dice': [], 'precision': [], 'recall': []}

        for pred, target in zip(predictions_list, targets_list):
            metrics = SegmentationMetrics.compute_metrics(pred, target, threshold)
            for key in all_metrics:
                all_metrics[key].append(metrics[key])

        return {key: np.mean(values) for key, values in all_metrics.items()}


def visualize_segmentation(
    image: torch.Tensor,
    ground_truth_mask: torch.Tensor,
    predicted_mask: torch.Tensor,
    output_path: Optional[str] = None,
    title: str = "FMB Parcel Boundary Segmentation",
    threshold: float = 0.5
):
    """
    Side-by-side visualization: original image, ground truth mask, predicted mask.

    Args:
        image: (3, H, W) tensor, values in [0, 1]
        ground_truth_mask: (1, H, W) binary tensor
        predicted_mask: (1, H, W) logits or probabilities
        output_path: Save path (optional)
        title: Figure title
        threshold: Threshold for binary prediction
    """
    img_np = image.cpu().numpy().transpose(1, 2, 0)
    gt_np = ground_truth_mask.cpu().numpy().squeeze()

    if predicted_mask.min() < 0:
        pred_np = (torch.sigmoid(predicted_mask) > threshold).cpu().numpy().squeeze()
    else:
        pred_np = (predicted_mask > threshold).cpu().numpy().squeeze()

    img_np = np.clip(img_np, 0.0, 1.0)

    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 3, figure=fig, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_np)
    ax1.set_title("Original FMB Image")
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(gt_np, cmap='gray')
    ax2.set_title("Ground Truth Mask")
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(pred_np, cmap='gray')
    ax3.set_title("Predicted Mask")
    ax3.axis('off')

    fig.suptitle(title, fontsize=14, fontweight='bold')

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Visualization saved to {output_path}")
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    train_losses: list,
    val_losses: list,
    train_metrics: Optional[list] = None,
    val_metrics: Optional[list] = None,
    output_path: Optional[str] = None
):
    """
    Plot training and validation loss curves, and optionally metrics.

    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        train_metrics: Optional list of training metric dicts per epoch
        val_metrics: Optional list of validation metric dicts per epoch
        output_path: Path to save the plot
    """
    epochs = range(1, len(train_losses) + 1)

    if train_metrics and val_metrics:
        fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(10, 5))
        axes = [axes]

    # Loss subplot
    if isinstance(axes, list):
        ax = axes[0]
    else:
        ax = axes[0, 0]

    ax.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=4)
    ax.plot(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Metrics subplots
    if train_metrics and val_metrics:
        metric_names = ['iou', 'dice', 'precision', 'recall']
        colors1 = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        colors2 = ['#1B5E7B', '#7A2B52', '#C16F00', '#971E0D']

        for idx, metric_name in enumerate(metric_names):
            row = (idx + 1) // 2
            col = (idx + 1) % 2
            ax_metric = axes[row, col]

            train_vals = [m[metric_name] for m in train_metrics]
            val_vals = [m[metric_name] for m in val_metrics]

            ax_metric.plot(
                epochs, train_vals, '-o',
                color=colors1[idx], label=f'Train {metric_name}',
                linewidth=2, markersize=4
            )
            ax_metric.plot(
                epochs, val_vals, '-s',
                color=colors2[idx], label=f'Val {metric_name}',
                linewidth=2, markersize=4
            )
            ax_metric.set_xlabel('Epoch', fontsize=12)
            ax_metric.set_ylabel(metric_name.upper(), fontsize=12)
            ax_metric.set_title(f'{metric_name.upper()} over Epochs')
            ax_metric.legend(fontsize=10)
            ax_metric.grid(True, alpha=0.3)

        # Remove the unused subplot in the 3x2 grid
        fig.delaxes(axes[2, 1])

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training curves saved to {output_path}")

    plt.close()


def _check_dml() -> bool:
    """Check if torch-directml is available (AMD/NVIDIA/Intel via DirectML)."""
    try:
        import torch_directml
        return True
    except ImportError:
        return False


def _is_cuda_rocm() -> bool:
    """Check for CUDA-capable GPU (NVIDIA) or AMD ROCm GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        name = props.name.lower()
        # Both NVIDIA (CUDA) and AMD (ROCm) report via torch.cuda
        if 'nvidia' in name:
            logger.info(
                f"NVIDIA CUDA GPU detected: {props.name} "
                f"({props.total_memory / 1e9:.1f} GB)"
            )
        else:
            logger.info(
                f"AMD ROCm GPU detected: {props.name} "
                f"({props.total_memory / 1e9:.1f} GB)"
            )
        return True
    except RuntimeError:
        return False


def _is_xpu() -> bool:
    """Check for Intel Arc / XPU (oneAPI backend, PyTorch 2.5+)."""
    if not hasattr(torch, 'xpu'):
        return False
    try:
        if torch.xpu.is_available():
            name = torch.xpu.get_device_name(0)
            logger.info(f"Intel XPU GPU detected: {name}")
            return True
    except (RuntimeError, AttributeError):
        pass
    return False


def get_device() -> torch.device:
    """
    Auto-detect the best available compute device.

    Detection order:
      1. NVIDIA CUDA GPU  (torch.cuda)
      2. AMD ROCm GPU     (torch.cuda, ROCm builds)
      3. Intel Arc GPU    (torch.xpu, oneAPI builds)
      4. Any DirectML GPU (torch-directml, Windows)
      5. CPU              (fallback)

    Returns:
        torch.device instance
    """
    # Priority 1 & 2: CUDA (NVIDIA) / ROCm (AMD)
    if _is_cuda_rocm():
        return torch.device('cuda')

    # Priority 3: Intel XPU (Arc GPUs via oneAPI)
    if _is_xpu():
        return torch.device('xpu')

    # Priority 4: DirectML (any DirectX 12 GPU — AMD, Intel, NVIDIA on Windows)
    if _check_dml():
        import torch_directml
        dml_device = torch_directml.device()
        logger.info(f"Using DirectML device: {dml_device}")
        return dml_device

    # Priority 5: CPU fallback
    logger.info("No GPU detected — falling back to CPU")
    return torch.device('cpu')


def save_checkpoint(
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: float,
    checkpoint_path: str,
    is_best: bool = False
) -> None:
    """
    Save model checkpoint.

    Args:
        epoch: Current epoch number
        model: Model to save
        optimizer: Optimizer state
        loss: Validation loss
        checkpoint_path: Path to save checkpoint
        is_best: Whether this is the best model so far
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved: {checkpoint_path}")
    if is_best:
        logger.info(f"New best model! (Loss: {loss:.4f})")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None
) -> Dict:
    """
    Load model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to restore state
        device: Device to map checkpoint to

    Returns:
        Dict with checkpoint info (epoch, loss)
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    logger.info(
        f"Checkpoint loaded: {checkpoint_path} "
        f"(epoch {checkpoint['epoch']}, loss {checkpoint['loss']:.4f})"
    )
    return checkpoint
