"""Project-specific frequency exclusions. Store and compare all values in Hz."""

import math
import re
from dataclasses import dataclass

import numpy as np

SCALE = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
VALUE = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(?:([eE][+-]?\d+))?([kmg]?hz)?", re.IGNORECASE)


@dataclass(frozen=True)
class Exclusions:
    hz: tuple[float, ...] = ()
    tolerance: float = 0.01

    def __post_init__(self):
        if not math.isfinite(self.tolerance) or not 0 <= self.tolerance <= 1e8:
            raise ValueError("排除容差须在 0 至 100 MHz 之间")
        if any(not math.isfinite(x) or x < 0 for x in self.hz):
            raise ValueError("频率必须为非负有限数")
        object.__setattr__(self, "hz", tuple(sorted(set(map(float, self.hz)))))

    @classmethod
    def parse(cls, text, tolerance=0.01):
        # A bare number denotes GHz. Keep units attached when splitting on whitespace.
        text = re.sub(r"(?<=\d)[ \t]+(?=[kmg]?hz\b)", "", text, flags=re.IGNORECASE)
        points = []
        for token in re.split(r"[\s,，;；、]+", text.strip()):
            if not token:
                continue
            match = VALUE.fullmatch(token)
            if not match:
                raise ValueError(f"无法识别频率「{token}」")
            number, exponent, unit = match.groups()
            points.append(float(number + (exponent or "")) * SCALE[(unit or "GHz").lower()])
        return cls(tuple(points), tolerance)

    def mask(self, f):
        """True for every sample within the inclusive tolerance of any listed point."""
        if not self.hz:
            return np.zeros(len(f), dtype=bool)
        points = np.array(self.hz)
        left = points.searchsorted(f - self.tolerance)
        right = points.searchsorted(f + self.tolerance, side="right")
        return right > left

    def text(self):
        return "\n".join(
            f"{x / 1e9!r} GHz" if (x / 1e9) * 1e9 == x else f"{x!r} Hz" for x in self.hz
        )


def gaps(keep):
    """Positions in the retained grid immediately following an omitted run."""
    return np.flatnonzero(np.diff(np.flatnonzero(keep)) > 1) + 1


NO_EXCLUSIONS = Exclusions()
