
from dataclasses import dataclass
import numpy as np

@dataclass
class FragmentState:
    """Bounding rectangle of a detected micro-object fragment."""
    x: float   # centre x
    y: float   # centre y
    w: float   # width  (a_E)
    h: float   # height (b_E)
    frame: int = 0

    def dmax(self) -> float:
        """Eq. 3: threshold based on bounding rectangle."""
        return np.sqrt(self.w**2 + self.h**2)

