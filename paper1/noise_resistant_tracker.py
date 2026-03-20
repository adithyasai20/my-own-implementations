from typing import List, Dict, Optional
import numpy as np

from fragment_state import FragmentState
import cv2

class NoiseResistantTracker:
    """
    API + NRT tracking (Section II-D).

    Metrics P1–P4 (Table I):
      P1 – mean absolute centre error
      P2 – MSD of centre error
      P3 – ratio σ / d_max
      P4 – K_cl tracking efficiency coefficient
    """

    def __init__(self):
        self.history: List[FragmentState] = []
        self.errors_x: List[float] = []
        self.errors_y: List[float] = []
        self.losses: int = 0
        self.total: int = 0

    def _find_fragment(self, gray: np.ndarray) -> Optional[FragmentState]:
        """Simple contour-based fragment detection on a grayscale frame."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 16:
            return None
        x, y, w, h = cv2.boundingRect(c)
        return FragmentState(x=x + w / 2, y=y + h / 2, w=w, h=h)

    def track_sequence(self, frames: List[np.ndarray],
                       references: List[FragmentState]) -> Dict:
        """
        Track micro-objects across frames and compute P1–P4 metrics.
        'references' are the ground-truth centre positions.
        """
        self.errors_x, self.errors_y = [], []
        self.losses, self.total = 0, 0

        for frame, ref in zip(frames, references):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            detected = self._find_fragment(gray)
            self.total += 1

            if detected is None:
                self.losses += 1
                continue

            # Eq. 4
            ex = detected.x - ref.x
            ey = detected.y - ref.y
            ec = np.sqrt(ex**2 + ey**2)

            # Eq. 5
            d_max = ref.dmax()
            ec_capped = min(ec, d_max)

            if ec > d_max:
                self.losses += 1
            else:
                self.errors_x.append(ex)
                self.errors_y.append(ey)

        return self._compute_metrics(references)

    def _compute_metrics(self, references: List[FragmentState]) -> Dict:
        errors = [np.sqrt(ex**2 + ey**2) for ex, ey in zip(self.errors_x, self.errors_y)]
        N = max(len(errors), 1)
        P1 = float(np.mean(errors)) if errors else 0.0
        P2 = float(np.std(errors)) if errors else 0.0

        avg_dmax = np.mean([r.dmax() for r in references]) if references else 1.0
        P3 = P2 / avg_dmax if avg_dmax > 0 else 0.0
        P3_pct = min(P3 * 100, 100.0)

        L = self.losses
        P4_pct = (1 - L / max(self.total, 1)) * 100

        return {'P1': P1, 'P2': P2, 'P3': P3_pct, 'P4': P4_pct,
                'losses': L, 'total': self.total}

