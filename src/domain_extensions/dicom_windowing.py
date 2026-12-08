from typing import List, Sequence


class DicomWindowNormalizer:
    """Applies radiological window-center / window-width normalization to [0, 1]."""

    def __init__(self, center: float = 40.0, width: float = 400.0) -> None:
        if width <= 0:
            raise ValueError("width must be positive")
        self.center = center
        self.width = width

    def normalize(self, pixels: Sequence[float]) -> List[float]:
        lo = self.center - self.width / 2.0
        hi = self.center + self.width / 2.0
        return [round((min(max(float(p), lo), hi) - lo) / self.width, 6) for p in pixels]
