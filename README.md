# FMB Parcel Boundary Segmentation

U-Net-based semantic segmentation pipeline for extracting parcel boundaries from FMB (Field Measurement Book) cadastral maps, with automatic parcel area analysis.

Given a scanned FMB map, the pipeline predicts boundary lines, segments individual parcels via flood-fill, and computes pixel-based area statistics — all with zero manual intervention.

---

## Pipeline Overview

```
FMB Image
    │
    ▼
┌──────────────────────────────────────────┐
│  1. PREDICT BOUNDARIES                   │
│     U-Net (ResNet34 + scSE)              │
│     Multi-scale inference (0.75×/1×/1.25×)│
│     Post-processing (denoise → close →   │
│       skeletonize)                       │
│     Output: binary mask + probability map│
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  2. ANALYZE PARCELS                      │
│     Threshold → invert → dilate/close    │
│     Flood-fill from corners (mark outside)│
│     Connected components → label parcels │
│     Compute pixel areas → stats          │
│                                          │
│     Outputs:                             │
│     ├─ parcels_colored.png (color-coded) │
│     ├─ parcels_overlay.png (overlaid)    │
│     ├─ parcel_report.csv                 │
│     ├─ summary.json                      │
│     └─ summary.png (pie + bar chart)     │
└──────────────────────────────────────────┘
```

---

## Project Layout

```
├── data/
│   ├── images/          ← 504 FMB source images (sc_001.png – sc_504.png)
│   └── masks/           ← 504 binary boundary masks (same filename convention)
│
├── outputs/
│   └── best_model.pth   ← Pre-trained U-Net checkpoint (epoch 13)
│
├── models/              ← Training checkpoints directory (auto-created)
├── parcel_analysis/     ← Outputs from analyze_parcels.py (auto-created)
│
├── dataset.py           → Image/mask loader, 512×512 resize, albumentations augmentation
├── model.py             → U-Net architecture (smp.Unet) + CombinedLoss (BCE + Dice)
├── train.py             → CLI training pipeline with checkpointing & LR scheduling
├── inference.py         → Inference engine: load model → predict → post-process → save
├── predict.py           → Multi-scale prediction wrapper (0.75×/1.0×/1.25× averaging)
├── analyze_parcels.py   → Parcel segmentation via flood-fill + area computation
├── utils.py             → Device auto-detection, metrics (IoU/Dice/Precision/Recall),
│                          checkpoint save/load, loss curve plotting
├── visualize.py         → Full evaluation: side-by-side viz + metrics report
├── test_model.py        → Quick accuracy diagnostic (IoU/Dice on ~30 samples)
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Predict boundaries on an FMB image

**Single image:**
```bash
python inference.py --image data/images/sc_001.png --output-dir ./results
```

**Multi-scale (more robust):**
```bash
python predict.py data/images/sc_001.png --threshold 0.5 --output ./results
```

**Batch process all images:**
```bash
python inference.py --image-dir data/images --output-dir ./results
```

### 3. Analyze parcels from a prediction

**From binary mask:**
```bash
python analyze_parcels.py data/images/sc_001.png \
    --mask results/sc_001_predicted_mask.png
```

**From probability map (recommended for model predictions):**
```bash
python analyze_parcels.py data/images/sc_001.png \
    --prob-map results/sc_001_probability_map.png
```

**From ground-truth mask:**
```bash
python analyze_parcels.py data/images/sc_001.png \
    --mask data/masks/sc_001.png --seg-threshold 0.5
```

**Batch mode:**
```bash
python analyze_parcels.py data/images/ \
    --mask-dir ./results/ --output ./parcel_analysis
```

### 4. Train from scratch

```bash
python train.py \
    --images-dir data/images \
    --masks-dir data/masks \
    --output-dir ./outputs \
    --epochs 50 \
    --batch-size 4
```

Resume from a checkpoint:
```bash
python train.py \
    --images-dir data/images \
    --masks-dir data/masks \
    --resume-from ./outputs/checkpoint_epoch_010.pth \
    --epochs 40
```

### 5. Evaluate model accuracy

```bash
# Quick diagnostic (IoU/Dice on ~30 samples):
python test_model.py

# Full evaluation with side-by-side visualizations:
python visualize.py \
    --model outputs/best_model.pth \
    --images-dir data/images \
    --masks-dir data/masks \
    --output-dir ./evaluation
```

---

## GPU Support

The pipeline auto-detects the best available device — **no manual flags needed**.

| Priority | GPU Type | Detection | Install |
|----------|----------|-----------|---------|
| 1 | **NVIDIA CUDA** | `torch.cuda.is_available()` | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118` |
| 2 | **AMD ROCm** | `torch.cuda.is_available()` (ROCm builds) | ROCm-flavored PyTorch from pytorch.org |
| 3 | **Intel Arc (XPU)** | `torch.xpu.is_available()` (PyTorch 2.5+ / oneAPI) | PyTorch with Intel oneAPI backend |
| 4 | **Any GPU (DirectML)** | `torch_directml.device()` | `pip install torch-directml` |
| 5 | **CPU** (fallback) | Always available | Ships with `torch` |

DataLoader `pin_memory` is automatically enabled for CUDA/XPU and disabled for DirectML/CPU.

---

## Model Architecture

- **Encoder:** ResNet34 pre-trained on ImageNet
- **Decoder:** U-Net with spatial-channel attention (scSE) for thin boundary preservation
- **Output:** Single-channel logits → sigmoid → binary boundary map
- **Loss:** `BCE(weight=1.0) + Dice(weight=1.0)` — handles extreme class imbalance (boundary pixels are ~1–8% of total)
- **Input:** RGB 512×512 normalized to [0, 1]
- **Parameters:** ~24.4M total

---

## Post-Processing Pipeline

After model prediction, the binary mask undergoes:

1. **Remove small objects** — connected components < 50 px are noise
2. **Morphological close** — 3×3 ellipse kernel, 1 iteration to bridge minor gaps
3. **Skeletonize** — thin boundaries to ~1 px (OpenCV Zhang-Suen thinning, if available)

Multi-scale inference runs the model at 0.75×, 1.0×, and 1.25× of target size (512), then averages the resulting probability maps for more robust boundary detection.

---

## Parcel Segmentation Algorithm

1. Threshold boundary map at `seg_threshold` (default: 0.15 for probability maps, 0.5 for binary masks)
2. Invert: boundaries = 0, background = 255
3. Aggressive dilation (3×3 ellipse, 4 iterations) + morphological close (7×7 ellipse, 3 iterations) to fuse broken segments
4. Flood-fill from all 4 image corners to label the "outside" region
5. Remaining white regions = parcel interiors
6. Erode back toward original shape (3×3, 3 iterations)
7. Connected components → assign unique parcel IDs
8. Filter by minimum area (default: 100 px)

Low thresholds produce thicker boundaries that close gaps better — tune `--seg-threshold` per use case:

```
0.50 → clean binary masks (ground truth)
0.15 → probability maps with faint predictions (model output)
0.05 → very broken predictions, maximum closure
```

---

## Output Files (`analyze_parcels.py`)

| File | Description |
|------|-------------|
| `*_parcels_colored.png` | Each parcel in a distinct random color, boundaries in dark gray |
| `*_parcels_overlay.png` | Original image with parcel boundaries (red), IDs (yellow), and area % (cyan) overlaid |
| `*_parcel_report.csv` | Per-parcel: ID, pixel area, % of total |
| `*_summary.json` | Aggregate statistics (count, min/max/mean/median area, std dev) |
| `*_summary.png` | Pie chart (top 10 parcels) + bar chart (top 20 by area %) |

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
segmentation-models-pytorch>=0.3.3
opencv-python>=4.6.0
numpy>=1.21.0
matplotlib>=3.5.0
tqdm>=4.62.0
albumentations>=1.3.0
```

---

## Dataset Notes

- 504 image-mask pairs (sc_001.png – sc_504.png)
- Original resolution: 1254 × 827 px
- Masks are binary: white (255) = boundary, black (0) = background
- Boundary pixels: ~1–8% of total image area (extreme class imbalance)
- FMB images are schematic cadastral maps (government logo, beige fill, black boundary lines, magenta parcel number annotations)
- **No scale bars or real-world measurements** — all area results are pixel-based percentages only

---

## Current Model Status

| Metric | Value |
|--------|-------|
| Training epochs | 13 / 50 |
| Avg IoU | ~0.48 |
| Avg Dice | ~0.65 |
| Best val loss | 0.1403 |

Predictions may have broken/fragmented boundary lines. For parcel analysis, use probability maps (`--prob-map`) with a low segmentation threshold (`--seg-threshold 0.15`). Full 50-epoch training with augmentation should significantly improve boundary continuity.

---

## License

This project is developed for research and educational purposes.
