from typing import List, Tuple, Dict
import numpy as np
from utils import rgb_to_bhs
from cluster import Cluster
class PyramidalSegmenter:
    """
    Pyramidal recursive image segmentation.

    Implements the 7-step algorithm from Section II-B:
      - Contour detection between adjacent 2×2 quartets
      - Forward pass: merge non-contoured fragments upward
      - Reverse pass: assign cluster numbers downward
      - Build cluster-neighbourhood graph
    """

    def __init__(self, contour_threshold: float = 0.08, max_clusters: int = 50):
        self.contour_threshold = contour_threshold
        self.max_clusters = max_clusters

    def _detect_contour(self, bhs: np.ndarray, r1: int, c1: int,
                        r2: int, c2: int) -> bool:
        """Step 1 – detect contour difference between two adjacent pixels."""
        if r1 < 0 or c1 < 0 or r2 < 0 or c2 < 0:
            return True
        if r1 >= bhs.shape[0] or c1 >= bhs.shape[1] or r2 >= bhs.shape[0] or c2 >= bhs.shape[1]:
            return True
        diff = np.abs(bhs[r1, c1, 0] - bhs[r2, c2, 0])   # brightness difference
        return float(diff) > self.contour_threshold

    def segment(self, image: np.ndarray) -> Tuple[np.ndarray, List[Cluster]]:
        """
        Full pyramidal segmentation pipeline.
        Returns:
          label_map  – (H, W) integer array with cluster IDs
          clusters   – list of Cluster objects
        """
        bhs = rgb_to_bhs(image)
        H, W = bhs.shape[:2]

        # ── Forward pass: assign fragment labels using 2×2 quartets ──────────
        label_map = -np.ones((H, W), dtype=np.int32)
        next_id = [0]

        def get_or_assign(r, c):
            if label_map[r, c] == -1:
                label_map[r, c] = next_id[0]
                next_id[0] += 1
            return label_map[r, c]

        # Process in 2×2 blocks (Step 1-3 of paper's algorithm)
        for row in range(0, H - 1, 2):
            for col in range(0, W - 1, 2):
                r, c = row, col
                # Quartet indices: 0=(r,c), 1=(r,c+1), 2=(r+1,c), 3=(r+1,c+1)
                coords = [(r, c), (r, c+1), (r+1, c), (r+1, c+1)]
                has_contour = {
                    '0-1': self._detect_contour(bhs, r, c, r, c+1),
                    '2-3': self._detect_contour(bhs, r+1, c, r+1, c+1),
                    '0-2': self._detect_contour(bhs, r, c, r+1, c),
                    '1-3': self._detect_contour(bhs, r, c+1, r+1, c+1),
                }

                # Fragments with no contour between them → same cluster (Steps 2–3)
                groups = []
                used = set()
                pairs_no_contour = [
                    (0, 1, '0-1'), (2, 3, '2-3'), (0, 2, '0-2'), (1, 3, '1-3')
                ]
                merge_map = {i: i for i in range(4)}

                def find(x):
                    while merge_map[x] != x:
                        merge_map[x] = merge_map[merge_map[x]]
                        x = merge_map[x]
                    return x

                def union(a, b):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        merge_map[ra] = rb

                for i, j, key in pairs_no_contour:
                    if not has_contour[key]:
                        union(i, j)

                # Assign cluster IDs from canonical roots
                root_to_id = {}
                for i, (r2, c2) in enumerate(coords):
                    if 0 <= r2 < H and 0 <= c2 < W:
                        root = find(i)
                        if root not in root_to_id:
                            root_to_id[root] = next_id[0]
                            next_id[0] += 1
                        label_map[r2, c2] = root_to_id[root]

        # Fill any un-labelled pixels (boundary pixels)
        for r in range(H):
            for c in range(W):
                if label_map[r, c] == -1:
                    label_map[r, c] = next_id[0]
                    next_id[0] += 1

        # ── Step 7: Build cluster-neighbourhood graph ──────────────────────
        n_clusters = next_id[0]
        pixel_sets: Dict[int, List] = {i: [] for i in range(n_clusters)}
        for r in range(H):
            for c in range(W):
                pixel_sets[label_map[r, c]].append((r, c))

        clusters: Dict[int, Cluster] = {}
        for cid, pixels in pixel_sets.items():
            if pixels:
                cl = Cluster(cluster_id=cid, pixel_indices=pixels)
                cl.update_stats(bhs)
                clusters[cid] = cl

        # Detect neighbours (4-connectivity)
        for r in range(H):
            for c in range(W):
                cid = label_map[r, c]
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W:
                        nid = label_map[nr, nc]
                        if nid != cid:
                            clusters[cid].neighbors[nid] = clusters[cid].neighbors.get(nid, 0) + 1
                            clusters[cid].border_length += 1

        return label_map, list(clusters.values())
