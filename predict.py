"""
Simple prediction module for FMB parcel boundary segmentation.
Takes any FMB image → runs best model → outputs boundary mask.

Multi-scale inference: runs at 0.75×, 1.0×, 1.25× and averages probabilities
for more robust boundary detection.

Usage (CLI):
    python predict.py path/to/fmb.png
    python predict.py path/to/fmb.png --threshold 0.4 --output results

Usage (Python):
    from predict import predict_mask
    mask, prob = predict_mask("path/to/fmb.png")
    cv2.imwrite("output.png", mask)
"""

import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, List, Optional
from inference import FMBParcelInference, postprocess_mask
from utils import get_device


_MODEL: Optional[FMBParcelInference] = None
TARGET_SIZE = 512
SCALES = [0.75, 1.0, 1.25]


def _get_engine(model_path: str = "./outputs/best_model.pth",
                threshold: float = 0.5):
    global _MODEL
    if _MODEL is None:
        _MODEL = FMBParcelInference(model_path, get_device(), threshold,
                                    postprocess=False)
    return _MODEL


@torch.no_grad()
def predict_mask_multiscale(
    image_path: str,
    model_path: str = "./outputs/best_model.pth",
    threshold: float = 0.5,
    postprocess: bool = True,
    scales: Optional[List[float]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict boundary mask with multi-scale inference.

    Each scale: resize → run model → accumulate probability.
    Averaged prob map is thresholded and post-processed.

    Args:
        image_path: Path to input FMB image
        model_path: Path to model checkpoint
        threshold: Confidence threshold
        postprocess: Apply cleanup (noise removal, skeletonize)
        scales: Scale factors (default: [0.75, 1.0, 1.25])

    Returns:
        binary_mask: (H, W) uint8 mask, 0=background, 255=boundary
        probability_map: (H, W) float32 confidence map [0, 1]
    """
    engine = _get_engine(model_path, threshold)
    if scales is None:
        scales = SCALES

    raw = cv2.imread(str(image_path))
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    original_shape = raw.shape[:2]
    raw_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    accumulated_prob = None

    for scale in scales:
        size = int(TARGET_SIZE * scale)
        size = max(64, size - (size % 32))

        img = cv2.resize(raw_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()
        img_tensor = img_tensor.unsqueeze(0).to(engine.device)

        logits = engine.model(img_tensor)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        prob = cv2.resize(prob, (TARGET_SIZE, TARGET_SIZE),
                          interpolation=cv2.INTER_LINEAR)

        if accumulated_prob is None:
            accumulated_prob = prob
        else:
            accumulated_prob += prob

    prob_map = accumulated_prob / len(scales)

    binary_mask = (prob_map > threshold).astype(np.uint8) * 255

    if postprocess:
        binary_mask = postprocess_mask(binary_mask)

    binary_mask = cv2.resize(binary_mask, (original_shape[1], original_shape[0]),
                             interpolation=cv2.INTER_NEAREST)
    prob_map = cv2.resize(prob_map, (original_shape[1], original_shape[0]),
                          interpolation=cv2.INTER_LINEAR)

    return binary_mask, prob_map


def predict_mask(image_path: str,
                 model_path: str = "./outputs/best_model.pth",
                 threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper — calls multi-scale predict."""
    return predict_mask_multiscale(image_path, model_path, threshold)


def main():
    parser = argparse.ArgumentParser(
        description="Predict parcel boundaries on an FMB image"
    )
    parser.add_argument("image", help="Path to input FMB image")
    parser.add_argument("--model", default="./outputs/best_model.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Confidence threshold")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (saves mask + prob map)")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="Disable post-processing")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: image not found: {img_path}")
        return

    mask, prob = predict_mask_multiscale(
        str(img_path), args.model, args.threshold,
        postprocess=not args.no_postprocess
    )

    boundary_pct = (mask > 0).sum() / mask.size * 100
    print(f"Boundary pixels: {boundary_pct:.2f}%")

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{img_path.stem}_mask.png"), mask)
        cv2.imwrite(str(out_dir / f"{img_path.stem}_prob.png"),
                    (prob * 255).astype(np.uint8))
        print(f"Saved: {out_dir / f'{img_path.stem}_mask.png'}")
    else:
        cv2.imshow("Predicted Boundary Mask", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
