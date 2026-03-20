# Micro-Object Identification via Pyramidal Segmentation

A Python implementation of the image segmentation and micro-object identification methodology from:
The Authors of this repository hold no rights to this work, this is merely an implementation of the cited work.

> Jumanov, I. I. & Safarov, R. A. — *"Optimization of Micro-Object Identification Based on a Pyramidal Model with Image Segmentation"*, SmartIndustryCon 2025, IEEE.

The pipeline identifies, segments, and tracks microscopic objects (pollen grains, unicellular organisms, minerals, lung-disease cells) in noisy, blurred images.

---

## Project Structure

```
.
├── main.py                        # Entry point — calls run_pipeline()
├── utils.py                       # Standalone functions
│   ├── rgb_to_bhs()               # RGB → BHS colour-space conversion (Eq. 1)
│   ├── generate_pollen_image()    # Synthetic pollen-grain image generator
│   ├── generate_tracking_sequence() # Synthetic micro-object video generator
│   ├── gaussian_blur_study()      # Blur degradation experiment (Fig. 2)
│   ├── compute_gain_coefficient() # K = σ_Π/σ curves (Fig. 1)
│   └── create_figure()            # Full results visualisation
├── pyramidal_segmenter.py         # PyramidalSegmenter class
├── cluster_merger.py              # ClusterMerger class
├── cluster.py                     # Cluster dataclass
├── fragment_state.py              # FragmentState dataclass
└── noise_resistant_tracker.py     # NoiseResistantTracker class
```

---

## Installation

```bash
pip install numpy opencv-python scipy scikit-learn matplotlib
```

Python 3.9+ is recommended.

---

## Quick Start

```python
from utils import generate_pollen_image, rgb_to_bhs
from pyramidal_segmenter import PyramidalSegmenter
from cluster_merger import ClusterMerger

image = generate_pollen_image(size=256, n_grains=10)

bhs = rgb_to_bhs(image)

segmenter = PyramidalSegmenter(contour_threshold=0.07)
label_map, clusters = segmenter.segment(image)

merger = ClusterMerger(wc=0.5, wt=0.5, P0=15, S0=0.1)
label_map, clusters = merger.merge(clusters, label_map)
```

Or run the full demo pipeline:

```bash
python main.py
```

This generates `micro_object_identification.png` containing all figures and metrics from the paper.

---

## Module Reference

### `utils.py`

#### `rgb_to_bhs(image)`
Converts an RGB image to BHS (Brightness, Hue, Saturation) space using the piecewise-linear formula from Equation 1 of the paper. Returns an array of shape `(H, W, 3)`.

#### `generate_pollen_image(size, n_grains, seed)`
Creates a synthetic microscope image with elliptical pollen grains, texture dots, and Gaussian noise. Useful for testing the pipeline without real microscope data.

#### `generate_tracking_sequence(n_frames, size, add_blur, position_noise)`
Generates a list of frames and ground-truth `FragmentState` references showing a moving ellipsoidal micro-object. Set `add_blur=True` and increase `position_noise` to simulate unstable tracking conditions.

#### `gaussian_blur_study(image, sigma_range, ref)`
Runs the blur degradation experiment from Section II-D. Varies Gaussian filter standard deviation from 0.1 to 20, and returns P2 and P3 metric lists for plotting against Figure 2 of the paper.

#### `compute_gain_coefficient(sigma_vals)`
Simulates the four algorithm variants from Figure 1 and returns the gain coefficient `K = σ_Π / σ` for each, plotted against noise level σ.

#### `create_figure(...)`
Assembles the full results figure: BHS channel views, raw and merged segmentation maps, Figure 1 gain curves, Figure 2 blur plots, Table I metrics, contour overlay, and a P1–P4 bar chart.

---

### `pyramidal_segmenter.py` — `PyramidalSegmenter`

Implements the pyramidal recursive segmentation from Section II-B.

```python
segmenter = PyramidalSegmenter(contour_threshold=0.07, max_clusters=50)
label_map, clusters = segmenter.segment(image)
```

The algorithm scans the image in 2×2 pixel quartets. Adjacent pixels with a brightness difference below `contour_threshold` are merged into the same cluster during a forward pass. A reverse pass then assigns final cluster IDs and builds the cluster-neighbourhood graph.

**Parameters**

| Parameter | Default | Description |
|---|---|---|
| `contour_threshold` | `0.08` | Brightness difference above which a contour is detected between two pixels |
| `max_clusters` | `50` | Soft target for the number of output segments |

**Returns** `(label_map, clusters)` where `label_map` is an `(H, W)` integer array and `clusters` is a list of `Cluster` objects.

---

### `cluster_merger.py` — `ClusterMerger`

Implements the iterative cluster-merging algorithm from Section II-C using the combined texture+colour distance from Equation 2.

```python
merger = ClusterMerger(wc=0.5, wt=0.5, P0=15, S0=0.1, threshold=0.18)
label_map, clusters = merger.merge(clusters, label_map)
```

Weights adapt automatically: colour weight increases for small clusters; texture weight increases when saturation is low or texture level is high. The dynamic threshold `Θ = α(1/(P + P₀) + β)` grows as clusters shrink, preventing over-merging of fine detail.

**Parameters**

| Parameter | Default | Description |
|---|---|---|
| `wc` | `0.5` | Base colour weight |
| `wt` | `0.5` | Base texture weight |
| `P0` | `20.0` | Cluster size considered "small" (pixels) |
| `S0` | `0.1` | Colour saturation threshold |
| `T_max` | `1.0` | Normalising constant for texture level |
| `threshold` | `0.15` | Fixed distance threshold (used when `use_dynamic_threshold=False`) |

---

### `cluster.py` — `Cluster`

Dataclass holding the state of a single image segment.

| Field | Type | Description |
|---|---|---|
| `cluster_id` | `int` | Unique identifier |
| `pixel_indices` | `List[Tuple[int,int]]` | All `(row, col)` pixel coordinates in the cluster |
| `mean_color` | `np.ndarray` | Mean BHS value across all pixels |
| `mean_texture` | `float` | Brightness standard deviation (texture proxy) |
| `size` | `int` | Number of pixels |
| `border_length` | `int` | Count of boundary pixel edges |
| `neighbors` | `Dict[int, int]` | `{neighbour_id: shared_border_length}` |

Call `cluster.update_stats(bhs_image)` after modifying `pixel_indices` to recompute derived fields.

---

### `fragment_state.py` — `FragmentState`

Dataclass representing the bounding rectangle of a detected micro-object at one frame.

| Field | Description |
|---|---|
| `x`, `y` | Centre coordinates |
| `w`, `h` | Width and height of the bounding rectangle (`a_E`, `b_E` in the paper) |
| `frame` | Frame index |

`fragment.dmax()` returns the threshold value from Equation 3: `√(w² + h²)`.

---

### `noise_resistant_tracker.py` — `NoiseResistantTracker`

Implements the noise-resistant tracking (NRT) algorithm from Section II-D and computes the P1–P4 accuracy metrics from Table I.

```python
tracker = NoiseResistantTracker()
metrics = tracker.track_sequence(frames, references)
# metrics = {'P1': ..., 'P2': ..., 'P3': ..., 'P4': ..., 'losses': ..., 'total': ...}
```

A fragment is detected in each frame via Otsu thresholding and contour analysis. If the distance between the detected centre and the reference exceeds `dmax` (Eq. 3), the frame is counted as a loss.

**Metrics**

| Metric | Formula | Description |
|---|---|---|
| P1 | mean of `eᵢ` | Average centre deviation from reference |
| P2 | std of `eᵢ` | Mean-square deviation (MSD) of centre error |
| P3 | `σ / d_max × 100` | Error as a percentage of object size |
| P4 | `(1 − L/N) × 100` | Tracking efficiency; 100% = no losses |

---

## Key Equations

**Eq. 1 — BHS conversion**
```
B = (r + g + b) / 3
S = 1 − u / B        where u = min(r, g, b)
H = piecewise linear based on which channel equals u
```

**Eq. 2 — Cluster distance**
```
D(u,v) = wc · Dc(u,v) + wt · Dt(u,v)
```
with adaptive weights `wc`, `wt` depending on cluster size P and saturation S.

**Eq. 3 — Tracking threshold**
```
d_max(n) = √( a_E(n)² + b_E(n)² )
```

**Eq. 4 — Centre error**
```
e_c(n) = √( e_x(n)² + e_y(n)² )
```

**Eq. 5 — Capped error**
```
e_c(n) = min( e'_centre(n), d_max(n) )
```

---

## Results

Running `main.py` produces a figure with six panels:

- BHS channel decomposition (B, H, S)
- Raw pyramidal segmentation map and post-merge map
- Figure 1 reproduction: gain coefficient K for all four algorithm variants
- Figure 2 reproduction: P2 and P3 degradation as Gaussian blur increases
- Table I reproduction: P1–P4 metrics for stable, unstable, and non-tracking groups
- Contour overlay and metric bar chart

---

## Citation

```bibtex
@inproceedings{jumanov2025microobject,
  title     = {Optimization of Micro-Object Identification Based on a Pyramidal Model with Image Segmentation},
  author    = {Jumanov, Isroil I. and Safarov, Rustam A.},
  booktitle = {2025 International Russian Smart Industry Conference (SmartIndustryCon)},
  year      = {2025},
  doi       = {10.1109/SMARTINDUSTRYCON65166.2025.10986135}
}
```
