"""
Optimization of Micro-Object Identification Based on a Pyramidal Model with Image Segmentation
Implementation of: Jumanov & Safarov, SmartIndustryCon 2025

This module implements:
  1. RGB → BHS color-space conversion (Eq. 1)
  2. Pyramidal recursive segmentation (Sections II-A, II-B)
  3. Cluster-graph merging with texture+color distance (Eq. 2, Section II-C)
  4. Noise-resistant tracking with Gaussian-blur analysis (Eq. 3-5, Section II-D)
  5. Performance metrics (P1-P4, Table I)
  6. Full demo pipeline with synthetic micro-object images
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import warnings

from utils import rgb_to_bhs, compute_gain_coefficient, create_figure, COLORS, gaussian_blur_study
# from .cluster import Cluster
from cluster_manager import ClusterMerger
from pyramidal_segmenter import PyramidalSegmenter
from fragment_state import FragmentState
from noise_resistant_tracker import NoiseResistantTracker
warnings.filterwarnings("ignore")

def generate_pollen_image(size: int = 256, n_grains: int = 8,
                          seed: int = 0) -> np.ndarray:
    """Synthetic pollen-grain image."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 240, dtype=np.uint8)
    for _ in range(n_grains):
        cx, cy = rng.integers(30, size - 30, 2)
        rx, ry = rng.integers(10, 25, 2)
        color = rng.integers(80, 200, 3).tolist()
        cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)),
                    int(rng.integers(0, 180)), 0, 360, color, -1)
        cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)),
                    int(rng.integers(0, 180)), 0, 360, [c // 2 for c in color], 2)
        # Texture dots
        for _ in range(6):
            dx, dy = rng.integers(-rx // 2, rx // 2 + 1, 2)
            cv2.circle(img, (int(cx + dx), int(cy + dy)), 2, [c // 3 for c in color], -1)
    noise = rng.integers(0, 15, img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate_tracking_sequence(n_frames: int = 10, size: int = 128,
                                add_blur: bool = False,
                                position_noise: float = 0.0) -> Tuple[List, List]:
    """Synthetic video of a moving ellipsoidal micro-object."""
    rng = np.random.default_rng(99)
    frames, refs = [], []
    for i in range(n_frames):
        img = np.full((size, size, 3), 200, dtype=np.uint8)
        cx = 30 + i * 6
        cy = 64 + int(10 * np.sin(i * 0.5))
        # Add position jitter for unstable tracking
        jx = int(rng.normal(0, position_noise))
        jy = int(rng.normal(0, position_noise))
        draw_cx = np.clip(cx + jx, 20, size - 20)
        draw_cy = np.clip(cy + jy, 15, size - 15)
        cv2.ellipse(img, (draw_cx, draw_cy), (18, 12), 0, 0, 360, (60, 90, 140), -1)
        if add_blur:
            sigma = float(rng.uniform(1.5, 4.0))
            img = cv2.GaussianBlur(img, (9, 9), sigma)
        # Add salt noise for unstable
        if position_noise > 0:
            noise = rng.integers(0, 60, img.shape, dtype=np.uint8)
            img = np.clip(img.astype(np.int16) + noise - 30, 0, 255).astype(np.uint8)
        frames.append(img)
        refs.append(FragmentState(x=cx, y=cy, w=36, h=24, frame=i))
    return frames, refs


def run_pipeline(output_path: str = './outputs/micro_object_identification.png'):
    print("═" * 60)
    print("  Micro-Object Identification · Pyramidal Segmentation")
    print("  Jumanov & Safarov, SmartIndustryCon 2025")
    print("═" * 60)

    # 1. Generate synthetic pollen image
    print("\n[1/6] Generating synthetic pollen image …")
    image = generate_pollen_image(size=256, n_grains=10, seed=7)

    # 2. BHS conversion
    print("[2/6] Converting RGB → BHS (Eq. 1) …")
    bhs = rgb_to_bhs(image)
    print(f"      BHS shape: {bhs.shape}  range B:[{bhs[...,0].min():.2f},{bhs[...,0].max():.2f}]")

    # 3. Pyramidal segmentation
    print("[3/6] Pyramidal recursive segmentation (Section II-B) …")
    segmenter = PyramidalSegmenter(contour_threshold=0.07)
    label_map, clusters = segmenter.segment(image)
    print(f"      Primary clusters: {len(clusters)}")

    # 4. Cluster merging
    print("[4/6] Cluster merging with texture+color distance (Eq. 2) …")
    merger = ClusterMerger(wc=0.5, wt=0.5, P0=15, S0=0.1, threshold=0.30)
    label_map_merged, merged_clusters = merger.merge(clusters, label_map.copy())
    print(f"      Merged clusters:  {len(merged_clusters)}")

    # 5. Gain coefficient (Fig 1)
    print("[5/6] Computing gain coefficient curves (Figure 1) …")
    sigma_vals = np.linspace(15e-3, 75e-3, 100)
    gain_data = compute_gain_coefficient(sigma_vals)

    # 6. Blur study + tracking metrics (Fig 2 + Table I)
    print("[6/6] Gaussian blur study & tracking metrics (Section II-D) …")
    sigma_range = np.linspace(0.1, 20, 30)
    ref_frag = FragmentState(x=64, y=64, w=36, h=24)
    blur_img = generate_pollen_image(256, 5, seed=3)
    P2_vals, P3_vals = gaussian_blur_study(blur_img, sigma_range, ref_frag)

    # Tracking sequences
    frames_s, refs_s = generate_tracking_sequence(15, add_blur=False, position_noise=0.0)
    frames_u, refs_u = generate_tracking_sequence(15, add_blur=True,  position_noise=6.0)
    tracker = NoiseResistantTracker()
    metrics_stable   = tracker.track_sequence(frames_s, refs_s)
    tracker2 = NoiseResistantTracker()
    metrics_unstable = tracker2.track_sequence(frames_u, refs_u)

    print(f"\n  Stable tracking   → P1={metrics_stable['P1']:.2f}  "
          f"P2={metrics_stable['P2']:.2f}  "
          f"P4={metrics_stable['P4']:.1f}%")
    print(f"  Unstable tracking → P1={metrics_unstable['P1']:.2f}  "
          f"P2={metrics_unstable['P2']:.2f}  "
          f"P4={metrics_unstable['P4']:.1f}%")

    # Visualise
    print("\nRendering figure …")
    fig = create_figure(
        image, label_map, label_map_merged, bhs,
        gain_data, sigma_range, P2_vals, P3_vals,
        metrics_stable, metrics_unstable
    )

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=400, bbox_inches='tight',
                facecolor=COLORS['bg'])
    plt.close(fig)
    print(f"\n✓ Figure saved → {output_path}")
    print("═" * 60)


if __name__ == '__main__':
    run_pipeline()
