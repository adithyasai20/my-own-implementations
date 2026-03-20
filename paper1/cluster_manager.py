from typing import List, Tuple
import numpy as np
from cluster import Cluster
class ClusterMerger:
    """
    Implements the iterative cluster-merging algorithm from Section II-C.

    Distance metric (Eq. 2):
        D(u,v) = wc * Dc(u,v) + wt * Dt(u,v)
    with adaptive weights based on cluster size (P) and color saturation (S).
    """

    def __init__(self, wc: float = 0.5, wt: float = 0.5,
                 P0: float = 20.0, S0: float = 0.1, T_max: float = 1.0,
                 threshold: float = 0.15):
        self.wc = wc
        self.wt = wt
        self.P0 = P0
        self.S0 = S0
        self.T_max = T_max
        self.threshold = threshold

    def _p_func(self, u: Cluster, v: Cluster) -> float:
        """p(u,v) – cluster size weight factor."""
        min_size = min(u.size, v.size)
        return max(0.0, min(min_size / self.P0, 1.0))

    def _t_func(self, u: Cluster, v: Cluster) -> float:
        """t(u,v) – texture level."""
        return min((u.mean_texture + v.mean_texture) / (2 * self.T_max + 1e-8), 1.0)

    def _s_func(self, u: Cluster, v: Cluster) -> float:
        """s(u,v) – color saturation factor."""
        max_sat = max(u.mean_color[2], v.mean_color[2])   # BHS channel 2 = S
        return 0.5 + 0.5 * max(0.0, min(max_sat / (self.S0 + 1e-8), 1.0))

    def _adaptive_weights(self, u: Cluster, v: Cluster) -> Tuple[float, float]:
        """Adaptive wc, wt (Section II-C logic)."""
        wc, wt = self.wc, self.wt
        p = self._p_func(u, v)
        s = self._s_func(u, v)
        t = self._t_func(u, v)
        if u.size < self.P0 or v.size < self.P0:
            wc = min(wc * 1.5, 1.0)
            wt = 1 - wc
        if s < self.S0 or t > 0.5:
            wt = min(wt * 1.5, 1.0)
            wc = 1 - wt
        total = wc + wt + 1e-8
        return wc / total, wt / total

    def distance(self, u: Cluster, v: Cluster) -> float:
        """Equation 2 distance between clusters u and v."""
        wc, wt = self._adaptive_weights(u, v)
        Dc = np.linalg.norm(u.mean_color - v.mean_color)
        Dt = abs(u.mean_texture - v.mean_texture)
        return wc * Dc + wt * Dt

    def _dynamic_threshold(self, smaller_size: float, alpha: float = 0.1, beta: float = 0.05) -> float:
        """Step 6: Θ = α * (1/(P + P0) + β)."""
        return alpha * (1.0 / (smaller_size + self.P0) + beta)

    def merge(self, clusters: List[Cluster], label_map: np.ndarray,
              use_dynamic_threshold: bool = True) -> Tuple[np.ndarray, List[Cluster]]:
        """
        Iterative cluster merging (Steps 1–7 of Section II-C algorithm).
        Returns updated label_map and merged clusters.
        """
        cl_dict = {c.cluster_id: c for c in clusters}

        changed = True
        iterations = 0
        while changed and iterations < 20:
            changed = False
            ids = sorted(cl_dict.keys(), key=lambda x: -cl_dict[x].size)
            for uid in ids:
                if uid not in cl_dict:
                    continue
                u = cl_dict[uid]
                best_nid, best_dist = None, float('inf')
                for nid in list(u.neighbors.keys()):
                    if nid not in cl_dict:
                        continue
                    v = cl_dict[nid]
                    d = self.distance(u, v)
                    theta = self._dynamic_threshold(min(u.size, v.size)) if use_dynamic_threshold else self.threshold
                    if d < theta and d < best_dist:
                        best_dist = d
                        best_nid = nid

                if best_nid is not None:
                    v = cl_dict[best_nid]
                    # Merge v into u
                    u.pixel_indices.extend(v.pixel_indices)
                    for r, c in v.pixel_indices:
                        label_map[r, c] = uid
                    # Redirect v's neighbours to u
                    for nnid, blen in v.neighbors.items():
                        if nnid != uid and nnid in cl_dict:
                            u.neighbors[nnid] = u.neighbors.get(nnid, 0) + blen
                            cl_dict[nnid].neighbors[uid] = cl_dict[nnid].neighbors.get(uid, 0) + blen
                            if best_nid in cl_dict[nnid].neighbors:
                                del cl_dict[nnid].neighbors[best_nid]
                    if best_nid in u.neighbors:
                        del u.neighbors[best_nid]
                    u.size = len(u.pixel_indices)
                    del cl_dict[best_nid]
                    changed = True
            iterations += 1

        return label_map, list(cl_dict.values())