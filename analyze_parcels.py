"""
Parcel area analysis for FMB boundary segmentation.
Segments boundary masks into individual parcels and computes pixel-based areas.

For best results with model predictions, provide the probability map via --prob-map.
The segmentation uses a lower internal threshold (0.15) for better boundary closure.

Usage:
    python analyze_parcels.py image.png --mask mask.png
    python analyze_parcels.py image.png --prob-map prob.png
    python analyze_parcels.py image.png --prob-map prob.png --mask mask.png --output results

Output:
    - parcels_colored.png      Each parcel in a distinct color
    - parcels_overlay.png      Original image with parcel IDs overlaid
    - parcel_report.csv        Per-parcel area data
    - summary.json             Aggregate statistics
    - summary.png              Pie + bar chart
"""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np


def segment_parcels(boundary_map: np.ndarray, min_area: int = 100,
                    seg_threshold: float = 0.5) -> Tuple[np.ndarray, int]:
    """
    Segment a boundary probability/confidence map into individual parcels.

    Algorithm:
    1. Threshold boundary map at seg_threshold to get binary boundaries
    2. Invert: boundaries=0, background=255
    3. Aggressively dilate to fuse nearby boundary segments
    4. Morphological close to fill remaining gaps
    5. Flood-fill from corners to label 'outside' area
    6. Connected components on remaining white regions = parcels
    7. Erode parcels back toward their original shape

    Args:
        boundary_map: (H, W) uint8, higher = more likely boundary
                      Typically 0-255 probability or binary mask
        min_area: Minimum pixel area to count as a parcel (noise filter)
        seg_threshold: Threshold for binarization during segmentation
                        Higher = thinner boundaries, more gaps
                        Lower = thicker boundaries, better closure

    Returns:
        parcel_map: (H, W) int32, 0=outside/boundary, 1..N=parcel IDs
        num_parcels: Number of parcels found
    """
    H, W = boundary_map.shape[:2]

    # Normalize to [0, 1] if needed
    if boundary_map.max() > 1:
        boundary_norm = boundary_map.astype(np.float32) / 255.0
    else:
        boundary_norm = boundary_map.astype(np.float32)

    # Threshold at segmentation threshold
    binary = (boundary_norm > seg_threshold).astype(np.uint8) * 255

    # Invert: boundaries=0, everything else=255
    inverted = cv2.bitwise_not(binary)

    # Aggressive dilation + closing to connect broken boundary segments
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(inverted, dk, iterations=4)

    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, ck, iterations=3)

    # Flood-fill from all 4 corners to mark 'outside' as 128
    labels = closed.copy()
    cv2.floodFill(labels, None, (0, 0), 128)
    cv2.floodFill(labels, None, (W - 1, 0), 128)
    cv2.floodFill(labels, None, (0, H - 1), 128)
    cv2.floodFill(labels, None, (W - 1, H - 1), 128)

    # Remaining white regions = parcel interiors
    parcel_interior = (labels == 255).astype(np.uint8) * 255

    # Shrink interiors back (compensate for the aggressive dilation)
    parcel_shrunk = cv2.erode(parcel_interior, dk, iterations=3)

    # Connected components
    num_labels, label_map = cv2.connectedComponents(parcel_shrunk)

    # Build final parcel map: 0=outside/boundary, 1..N=parcels
    parcel_map = np.zeros((H, W), dtype=np.int32)
    parcel_id = 1
    for i in range(1, num_labels):
        area = (label_map == i).sum()
        if area >= min_area:
            parcel_map[label_map == i] = parcel_id
            parcel_id += 1

    return parcel_map, parcel_id - 1


def compute_parcel_areas(parcel_map: np.ndarray,
                         num_parcels: int) -> List[dict]:
    total_pixels = (parcel_map > 0).sum()
    areas = []
    for pid in range(1, num_parcels + 1):
        px_area = int((parcel_map == pid).sum())
        pct = (px_area / total_pixels * 100) if total_pixels > 0 else 0
        areas.append({
            'parcel_id': pid,
            'pixel_area': px_area,
            'percent_of_total': round(pct, 4)
        })
    areas.sort(key=lambda x: x['pixel_area'], reverse=True)
    return areas


def get_summary(areas: List[dict]) -> dict:
    if not areas:
        return {}
    px_areas = [a['pixel_area'] for a in areas]
    return {
        'num_parcels': len(areas),
        'total_pixel_area': sum(px_areas),
        'min_area_px': min(px_areas),
        'max_area_px': max(px_areas),
        'mean_area_px': round(np.mean(px_areas), 2),
        'std_area_px': round(np.std(px_areas), 2),
        'median_area_px': int(np.median(px_areas)),
        'largest_parcel_id': areas[0]['parcel_id'],
        'largest_parcel_pct': areas[0]['percent_of_total'],
        'smallest_parcel_id': areas[-1]['parcel_id'],
        'smallest_parcel_pct': areas[-1]['percent_of_total'],
    }


def generate_colors(num_colors: int) -> List[Tuple[int, int, int]]:
    random.seed(42)
    colors = []
    for _ in range(num_colors):
        colors.append((
            random.randint(50, 255),
            random.randint(50, 255),
            random.randint(50, 255)
        ))
    return colors


def create_colored_parcel_map(parcel_map: np.ndarray,
                               num_parcels: int) -> np.ndarray:
    H, W = parcel_map.shape[:2]
    colors = generate_colors(max(num_parcels, 1))
    colored = np.zeros((H, W, 3), dtype=np.uint8)
    colored[parcel_map == 0] = (30, 30, 30)
    for pid in range(1, num_parcels + 1):
        colored[parcel_map == pid] = colors[(pid - 1) % len(colors)]
    return colored


def create_overlay(original: np.ndarray, parcel_map: np.ndarray,
                   num_parcels: int, areas: List[dict]) -> np.ndarray:
    overlay = original.copy()
    H, W = original.shape[:2]
    area_lookup = {a['parcel_id']: a for a in areas}

    # Boundaries in red
    for pid in range(1, num_parcels + 1):
        mask = (parcel_map == pid).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)

    # Parcel ID + area labels
    for pid in range(1, num_parcels + 1):
        mask = (parcel_map == pid).astype(np.uint8)
        m = cv2.moments(mask)
        if m['m00'] > 0:
            cx = int(m['m10'] / m['m00'])
            cy = int(m['m01'] / m['m00'])
            info = area_lookup.get(pid, {})
            pct = info.get('percent_of_total', 0)
            (tw, th), _ = cv2.getTextSize(f"#{pid}", cv2.FONT_HERSHEY_SIMPLEX,
                                          0.4, 1)
            cv2.rectangle(overlay, (cx - 2, cy - th - 2),
                          (cx + tw + 2, cy + 4), (0, 0, 0), -1)
            cv2.putText(overlay, f"#{pid}", (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(overlay, f"{pct:.1f}%", (cx, cy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    return overlay


def create_summary_figure(areas: List[dict], summary: dict,
                          output_path: Optional[str] = None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={
        'width_ratios': [1, 1.5]
    })

    if areas:
        labels = [f"#{a['parcel_id']} ({a['percent_of_total']:.1f}%)"
                  for a in areas[:10]]
        sizes = [a['pixel_area'] for a in areas[:10]]
        if len(areas) > 10:
            other_px = sum(a['pixel_area'] for a in areas[10:])
            labels.append(f"Others ({len(areas) - 10})")
            sizes.append(other_px)
        colors_pie = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        axes[0].pie(sizes, labels=labels, colors=colors_pie,
                    autopct='', startangle=90)
        axes[0].set_title(f"Parcel Area Distribution\n"
                          f"({len(areas)} parcels, "
                          f"{summary['total_pixel_area']:,} px total)")

    if areas:
        parcel_ids = [a['parcel_id'] for a in areas[:20]]
        pcts = [a['percent_of_total'] for a in areas[:20]]
        bars = axes[1].bar(range(len(parcel_ids)), pcts, color='steelblue')
        axes[1].set_xticks(range(len(parcel_ids)))
        axes[1].set_xticklabels([f"#{p}" for p in parcel_ids],
                                rotation=45, fontsize=8)
        axes[1].set_ylabel('% of Total Area')
        axes[1].set_title('Top 20 Parcels by Area')
        for bar, pct in zip(bars, pcts):
            axes[1].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3, f'{pct:.1f}%',
                        ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def process_single(image_path: str, boundary_map: np.ndarray,
                   output_dir: Path, base_name: str,
                   seg_threshold: float = 0.5,
                   min_area: int = 100):
    print(f"\n--- {base_name} ---")

    parcel_map, num_parcels = segment_parcels(
        boundary_map, min_area=min_area, seg_threshold=seg_threshold
    )
    print(f"  Parcels found: {num_parcels}")

    if num_parcels == 0:
        print("  WARNING: No parcels detected. Try a lower --seg-threshold.")
        return

    areas = compute_parcel_areas(parcel_map, num_parcels)
    summary = get_summary(areas)

    print(f"  Total area: {summary['total_pixel_area']:,} px")
    print(f"  Largest: #{summary['largest_parcel_id']} "
          f"({summary['largest_parcel_pct']:.2f}%)")
    print(f"  Smallest: #{summary['smallest_parcel_id']} "
          f"({summary['smallest_parcel_pct']:.2f}%)")
    print(f"  Mean: {summary['mean_area_px']:.0f} px, "
          f"Std: {summary['std_area_px']:.0f} px")

    colored = create_colored_parcel_map(parcel_map, num_parcels)
    cv2.imwrite(str(output_dir / f"{base_name}_parcels_colored.png"), colored)

    original = cv2.imread(image_path)
    if original is not None:
        overlay = create_overlay(original, parcel_map, num_parcels, areas)
        cv2.imwrite(str(output_dir / f"{base_name}_parcels_overlay.png"),
                    overlay)

    csv_path = output_dir / f"{base_name}_parcel_report.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'parcel_id', 'pixel_area', 'percent_of_total'
        ])
        writer.writeheader()
        writer.writerows(areas)
    print(f"  CSV: {csv_path}")

    summary_path = output_dir / f"{base_name}_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary: {summary_path}")

    try:
        chart_path = output_dir / f"{base_name}_summary.png"
        create_summary_figure(areas, summary, str(chart_path))
        print(f"  Summary chart: {chart_path}")
    except Exception as e:
        print(f"  Skipping summary chart: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze parcel areas from boundary masks"
    )
    parser.add_argument("image", help="Path to original FMB image")
    parser.add_argument("--mask", default=None,
                        help="Path to binary boundary mask (0/255)")
    parser.add_argument("--prob-map", default=None,
                        help="Path to probability map (0-255). "
                             "Better for model predictions — uses lower "
                             "internal threshold for segmentation.")
    parser.add_argument("--mask-dir", default=None,
                        help="Directory of predicted masks (batch mode)")
    parser.add_argument("--output", "-o", default="./parcel_analysis",
                        help="Output directory")
    parser.add_argument("--min-area", type=int, default=100,
                        help="Minimum pixel area for a parcel (noise filter)")
    parser.add_argument("--seg-threshold", type=float, default=0.15,
                        help="Internal threshold for boundary segmentation "
                             "(default: 0.15). Lower = thicker boundaries = "
                             "better closure for broken lines.")
    args = parser.parse_args()

    if not args.mask and not args.prob_map and not args.mask_dir:
        parser.error("One of --mask, --prob-map, or --mask-dir is required")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mask_dir:
        mask_dir = Path(args.mask_dir)
        extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
        for ext in extensions:
            for mask_file in sorted(mask_dir.glob(f"*{ext}")):
                base = mask_file.stem
                img_to_use = args.image
                if Path(args.image).is_dir():
                    for img_ext in extensions:
                        candidate = Path(args.image) / f"{base}{img_ext}"
                        if candidate.exists():
                            img_to_use = str(candidate)
                            break
                    else:
                        continue
                boundary = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if boundary is None:
                    print(f"  Skipping {mask_file.name} (cannot read)")
                    continue
                process_single(img_to_use, boundary, output_dir, base,
                               seg_threshold=args.seg_threshold,
                               min_area=args.min_area)
        return

    base = Path(args.image).stem

    # Prefer prob-map for segmentation, fall back to mask
    if args.prob_map:
        boundary = cv2.imread(args.prob_map, cv2.IMREAD_GRAYSCALE)
        if boundary is None:
            print(f"Error: cannot read prob map: {args.prob_map}")
            return
        print(f"Using probability map (threshold={args.seg_threshold})")
    else:
        boundary = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if boundary is None:
            print(f"Error: cannot read mask: {args.mask}")
            return
        print(f"Using binary mask (threshold={args.seg_threshold})")

    process_single(args.image, boundary, output_dir, base,
                   seg_threshold=args.seg_threshold,
                   min_area=args.min_area)

    print(f"\nDone. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
