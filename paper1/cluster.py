from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import numpy as np
@dataclass
class Cluster:
    cluster_id: int
    pixel_indices: List[Tuple[int, int]] = field(default_factory=list)
    mean_color: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mean_texture: float = 0.0
    size: int = 0
    border_length: int = 0
    neighbors: Dict[int, int] = field(default_factory=dict)   # {neighbor_id: shared_border_len}

    def update_stats(self, bhs_image: np.ndarray):
        if not self.pixel_indices:
            return
        pixels = np.array([bhs_image[r, c] for r, c in self.pixel_indices])
        self.mean_color = pixels.mean(axis=0)
        self.size = len(self.pixel_indices)
        # Simple texture estimate: local std of brightness
        brightness = pixels[:, 0]
        self.mean_texture = float(brightness.std())

