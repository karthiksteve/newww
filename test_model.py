"""Quick model accuracy test on sample images"""
import cv2
import torch
import numpy as np
from pathlib import Path
from inference import FMBParcelInference
from dataset import FMBParcelDataset
from utils import SegmentationMetrics

BASE = Path(__file__).parent

engine = FMBParcelInference(str(BASE / 'outputs' / 'best_model.pth'))
dataset = FMBParcelDataset(
    str(BASE / 'data' / 'images'),
    str(BASE / 'data' / 'masks')
)

ious, dices = [], []
sample_every = max(1, len(dataset) // 30)

for i in range(0, len(dataset), sample_every):
    img_tensor, gt_tensor = dataset[i]
    fname = dataset.image_files[i]

    mask_np, prob_np = engine.predict(str(fname))

    gt_np = (gt_tensor.squeeze().numpy() * 255).astype(np.uint8)

    mask_resized = cv2.resize(mask_np, (512, 512), interpolation=cv2.INTER_NEAREST)
    gt_resized = cv2.resize(gt_np, (512, 512), interpolation=cv2.INTER_NEAREST)

    mask_t = torch.from_numpy((mask_resized > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    gt_t = torch.from_numpy((gt_resized > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0)

    metrics = SegmentationMetrics.compute_metrics(mask_t, gt_t)
    ious.append(metrics['iou'])
    dices.append(metrics['dice'])
    print(f'{fname.stem}: IoU={metrics["iou"]:.4f}, Dice={metrics["dice"]:.4f}')

avg_iou = sum(ious) / len(ious)
avg_dice = sum(dices) / len(dices)
print(f'---')
print(f'Avg IoU: {avg_iou:.4f}, Avg Dice: {avg_dice:.4f}')
