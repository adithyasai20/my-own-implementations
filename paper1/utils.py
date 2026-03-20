
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, List, Tuple

from fragment_state import FragmentState
from noise_resistant_tracker import NoiseResistantTracker

COLORS = {
    'bg':        '#0d0f1a',
    'panel':     '#131625',
    'accent1':   '#4fc3f7',
    'accent2':   '#81d4fa',
    'accent3':   '#00e5ff',
    'accent4':   '#ff6e40',
    'text':      '#e0f0ff',
    'subtext':   '#7090b0',
    'grid':      '#1e2840',
}

GRAPH_COLORS = ['#4fc3f7', '#81d4fa', '#00e5ff', '#ff6e40']


def rgb_to_bhs(image: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to BHS (Brightness, Hue, Saturation) space.

    Equations (1) from the paper:
        B = (r + g + b) / 3
        S = 1 - u / B          where u = min(r, g, b)
        H = piecewise-linear hue based on which channel equals u
    Returns array of shape (H, W, 3) with channels [B, H, S].
    """
    img = image.astype(np.float64) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]

    B = (r + g + b) / 3.0
    u = np.minimum(np.minimum(r, g), b)

    # Saturation: avoid division by zero
    S = np.where(B > 1e-8, 1.0 - u / (B * 3.0 + 1e-8) * 3.0, 0.0)
    S = np.clip(S, 0, 1)

    H = np.zeros_like(B)
    denom = r + g + b - 3 * u + 1e-8

    # Case: r == u
    mask_r = (r == u)
    H[mask_r] = (2 * np.pi / 3) * (g[mask_r] - b[mask_r] - u[mask_r]) / denom[mask_r]

    # Case: g == u (and r != u)
    mask_g = (~mask_r) & (g == u)
    H[mask_g] = (2 * np.pi / 3) * (b[mask_g] - r[mask_g] - u[mask_g]) / denom[mask_g] + np.pi

    # Case: b == u (everything else)
    mask_b = (~mask_r) & (~mask_g)
    H[mask_b] = (2 * np.pi / 3) * (r[mask_b] - g[mask_b] - u[mask_b]) / denom[mask_b] + (5 * np.pi / 3)

    H = H % (2 * np.pi)
    return np.stack([B, H / (2 * np.pi), S], axis=-1)   # normalise H to [0,1]


def _style_ax(ax, title: str = ''):
    ax.set_facecolor(COLORS['panel'])
    ax.tick_params(colors=COLORS['subtext'], labelsize=7)
    for sp in ax.spines.values():
        sp.set_color(COLORS['grid'])
    if title:
        ax.set_title(title, color=COLORS['text'], fontsize=8, pad=6,
                     fontfamily='monospace')
    ax.grid(True, color=COLORS['grid'], linewidth=0.5, alpha=0.6)
    ax.title.set_fontweight('bold')


def create_figure(image: np.ndarray,
                  label_map_raw: np.ndarray,
                  label_map_merged: np.ndarray,
                  bhs: np.ndarray,
                  gain_data: Dict,
                  sigma_range: np.ndarray,
                  P2_vals: List,
                  P3_vals: List,
                  metrics_stable: Dict,
                  metrics_unstable: Dict) -> plt.Figure:

    fig = plt.figure(figsize=(18, 11), facecolor=COLORS['bg'])
    fig.suptitle(
        'Micro-Object Identification · Pyramidal Segmentation Model',
        color=COLORS['accent1'], fontsize=14, fontweight='bold',
        fontfamily='monospace', y=0.98
    )

    gs = GridSpec(3, 5, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.04, right=0.97, top=0.93, bottom=0.06)

    # ── Row 0: input, BHS channels, raw seg, merged seg ──────────────────────
    ax_img   = fig.add_subplot(gs[0, 0])
    ax_b     = fig.add_subplot(gs[0, 1])
    ax_h     = fig.add_subplot(gs[0, 2])
    ax_seg_r = fig.add_subplot(gs[0, 3])
    ax_seg_m = fig.add_subplot(gs[0, 4])

    ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_img.set_title('Input Image', color=COLORS['text'], fontsize=8, pad=4,
                     fontfamily='monospace', fontweight='bold')
    ax_img.axis('off')

    ax_b.imshow(bhs[..., 0], cmap='Blues_r', vmin=0, vmax=1)
    _style_ax(ax_b, 'BHS – Brightness (B)')
    ax_b.axis('off')

    ax_h.imshow(bhs[..., 1], cmap='hsv', vmin=0, vmax=1)
    _style_ax(ax_h, 'BHS – Hue (H)')
    ax_h.axis('off')

    n_raw = label_map_raw.max() + 1
    cmap_raw = plt.cm.get_cmap('tab20', max(n_raw, 1))
    ax_seg_r.imshow(label_map_raw, cmap=cmap_raw, interpolation='nearest')
    _style_ax(ax_seg_r, f'Pyramidal Seg. ({n_raw} clusters)')
    ax_seg_r.axis('off')

    n_merged = label_map_merged.max() + 1
    cmap_mer = plt.cm.get_cmap('Set1', max(n_merged, 1))
    ax_seg_m.imshow(label_map_merged, cmap=cmap_mer, interpolation='nearest')
    _style_ax(ax_seg_m, f'After Merging ({n_merged} clusters)')
    ax_seg_m.axis('off')

    # ── Row 1: BHS-S channel, gain coefficient curves ─────────────────────────
    ax_s   = fig.add_subplot(gs[1, 0])
    ax_gain = fig.add_subplot(gs[1, 1:3])
    ax_blur_p2 = fig.add_subplot(gs[1, 3])
    ax_blur_p3 = fig.add_subplot(gs[1, 4])

    ax_s.imshow(bhs[..., 2], cmap='YlOrRd', vmin=0, vmax=1)
    _style_ax(ax_s, 'BHS – Saturation (S)')
    ax_s.axis('off')

    sigma_plot = np.linspace(15e-3, 75e-3, 100)
    for (label, vals), col in zip(gain_data.items(), GRAPH_COLORS):
        ax_gain.plot(sigma_plot, vals, color=col, lw=1.8, label=label)
    _style_ax(ax_gain, 'Figure 1 – Gain Coefficient K = σ_Π / σ')
    ax_gain.set_xlabel('σ (noise level)', color=COLORS['subtext'], fontsize=7)
    ax_gain.set_ylabel('K', color=COLORS['subtext'], fontsize=7)
    ax_gain.legend(fontsize=6, facecolor=COLORS['bg'], labelcolor=COLORS['text'],
                   framealpha=0.8, loc='upper right')
    # Annotate groups
    for x, label in [(25e-3, 'G1'), (50e-3, 'G2'), (70e-3, 'G3')]:
        ax_gain.axvline(x, color=COLORS['grid'], lw=0.8, ls='--')
        ax_gain.text(x + 0.5e-3, 0.82, label, color=COLORS['subtext'], fontsize=6)

    ax_blur_p2.plot(sigma_range, P2_vals, color=COLORS['accent4'], lw=1.8)
    _style_ax(ax_blur_p2, 'Fig 2a – P2 vs Gaussian σ')
    ax_blur_p2.set_xlabel('σ (blur)', color=COLORS['subtext'], fontsize=7)
    ax_blur_p2.set_ylabel('P2 (MSD)', color=COLORS['subtext'], fontsize=7)

    ax_blur_p3.plot(sigma_range, P3_vals, color=COLORS['accent2'], lw=1.8)
    _style_ax(ax_blur_p3, 'Fig 2b – P3 vs Gaussian σ')
    ax_blur_p3.set_xlabel('σ (blur)', color=COLORS['subtext'], fontsize=7)
    ax_blur_p3.set_ylabel('P3 (%)', color=COLORS['subtext'], fontsize=7)

    # ── Row 2: Table I metrics + contour overlay ──────────────────────────────
    ax_table = fig.add_subplot(gs[2, 0:2])
    ax_contour = fig.add_subplot(gs[2, 2])
    ax_bar = fig.add_subplot(gs[2, 3:])

    _style_ax(ax_table, 'Table I – Tracking Metrics (P1–P4)')
    ax_table.axis('off')
    col_labels = ['Group', 'P1', 'P2', 'P3%', 'P4%', 'Quality']
    s_m = metrics_stable
    u_m = metrics_unstable
    table_data = [
        ['Stable',   f"{s_m['P1']:.2f}", f"{s_m['P2']:.2f}",
         f"{s_m['P3']:.1f}", f"{s_m['P4']:.1f}", 'sustainable'],
        ['Unstable', f"{u_m['P1']:.2f}", f"{u_m['P2']:.2f}",
         f"{u_m['P3']:.1f}", f"{u_m['P4']:.1f}", 'unstable'],
    ]
    tbl = ax_table.table(cellText=table_data, colLabels=col_labels,
                         loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor(COLORS['panel'] if r > 0 else COLORS['bg'])
        cell.set_text_props(color=COLORS['text'] if r > 0 else COLORS['accent1'])
        cell.set_edgecolor(COLORS['grid'])

    # Contour overlay
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 120)
    overlay = rgb.copy()
    overlay[edges > 0] = [0, 229, 255]
    ax_contour.imshow(overlay)
    _style_ax(ax_contour, 'Contour Overlay')
    ax_contour.axis('off')

    # Bar chart: P1–P4 comparison stable vs unstable
    metrics_keys = ['P1', 'P2', 'P3', 'P4']
    x = np.arange(len(metrics_keys))
    w = 0.35
    ax_bar.bar(x - w/2, [s_m[k] for k in metrics_keys], w,
               color=COLORS['accent1'], label='Stable', alpha=0.9)
    ax_bar.bar(x + w/2, [u_m[k] for k in metrics_keys], w,
               color=COLORS['accent4'], label='Unstable', alpha=0.9)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics_keys)
    ax_bar.legend(fontsize=7, facecolor=COLORS['bg'], labelcolor=COLORS['text'])
    _style_ax(ax_bar, 'P1–P4 Metrics Comparison')
    ax_bar.set_ylabel('Value', color=COLORS['subtext'], fontsize=7)

    return fig


def compute_gain_coefficient(sigma_vals: np.ndarray,
                              base_error: float = 0.5) -> Dict[str, np.ndarray]:
    """
    Simulates K = σ_П / σ  (gain in identification accuracy) for
    the four algorithm variants shown in Figure 1 of the paper.
    """
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.01, len(sigma_vals))

    def gain(scale, offset, decay):
        return scale * np.exp(-decay * sigma_vals) + offset + noise * 0.02

    return {
        'Graph 1 – CAD+noisy segmentation':  gain(0.20, 0.05, 30),
        'Graph 2 – anisotropy correction':    gain(0.45, 0.10, 20),
        'Graph 3 – amplitude merging':        gain(0.60, 0.15, 15),
        'Graph 4 – dynamic characteristics': gain(0.75, 0.08, 10),
    }



def gaussian_blur_study(image: np.ndarray,
                        sigma_range: np.ndarray,
                        ref: FragmentState) -> Tuple[List, List]:
    """
    Section II-D blur experiment: vary Gaussian MSD from 0.1 → 20,
    measure P2 and P3 degradation.
    """
    P2_vals, P3_vals = [], []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    tracker = NoiseResistantTracker()
    for sigma in sigma_range:
        k = 79 if sigma > 5 else 11   # mask size ≈ 78×78 for large sigma (paper)
        k = k if k % 2 == 1 else k + 1
        blurred = cv2.GaussianBlur(gray, (k, k), sigma)
        metrics = tracker.track_sequence(
            [np.stack([blurred] * 3, axis=-1)], [ref])
        P2_vals.append(metrics['P2'])
        P3_vals.append(metrics['P3'])

    return P2_vals, P3_vals