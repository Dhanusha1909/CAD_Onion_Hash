"""Configuration dataclasses and constants for Onion-Hash."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Literal

HASH_MAX_VALUE: int = (1 << 16) - 1  # H = 2^16 - 1 = 65535 (uint16)


class SimilarityMethod(str, Enum):
    """All five Onion-Hash comparison methods defined in the paper."""

    OH_T = "OH-T"    # Threshold-based angle hash similarity
    OH_L = "OH-L"    # Larger-hash normalized angle hash similarity
    OH_D = "OH-D"    # Larger-hash normalized distance hash similarity
    OH_TD = "OH-TD"  # Combined OH-T and OH-D (used in Fig. 6)
    OH_LD = "OH-LD"  # Combined OH-L and OH-D (best overall in paper)


WeightMode = Literal["layer", "global"]


@dataclass(frozen=True)
class OnionHashConfig:
    """Configurable parameters for Onion-Hash generation and comparison.

    Default values match Section 3.1 of Prummer et al. (2024):
    - N = 10: number of concentric onion-layer spheres (2 bytes * N per hash)
    - R = 0.01: DBSCAN clustering epsilon as fraction of each sphere's radius
    - W = 0.01: minimum cluster weight fraction to keep prevalent features
    - S = 0.05: minimum inner sphere radius as fraction of max bounding radius
    - T = 250: tolerance threshold for OH-T comparison
    - tau = 0.8: similarity decision threshold for counterfeit/similar flagging
    """

    num_slices: int = 10             # N
    cluster_radius: float = 0.01     # R (fraction of slice radius r_i)
    min_weight: float = 0.01         # W (fraction of total weight)
    min_sphere_ratio: float = 0.05   # S (innermost sphere radius / r_max)
    threshold_t: float = 250.0       # T (OH-T tolerance)
    tau: float = 0.8                 # tau (similarity classification threshold)
    preselect_ratio: float = 0.95    # 95% closest vertices via k-d tree (Sec 2.1)
    separate_disconnected: bool = False  # Optional multi-component hashing (Sec 2.1, 4.2)
    normalize_unit_sphere: bool = False  # Optional deform-scaling robustness (Sec 3.2, 5.2)
    weight_mode: WeightMode = "layer"    # "layer" (Sec 2.3) or "global" (Sec 2.4)
    center_override: tuple[float, float, float] | None = None  # For Sec 2.1 center tampering test

    def validate(self) -> None:
        if self.num_slices < 1:
            raise ValueError("num_slices (N) must be >= 1")
        if self.cluster_radius < 0:
            raise ValueError("cluster_radius (R) must be >= 0")
        if not (0.0 <= self.min_weight <= 1.0):
            raise ValueError("min_weight (W) must be in [0, 1]")
        if not (0.0 < self.min_sphere_ratio <= 1.0):
            raise ValueError("min_sphere_ratio (S) must be in (0, 1]")
        if self.threshold_t <= 0:
            raise ValueError("threshold_t (T) must be > 0")
        if not (0.0 <= self.tau <= 1.0):
            raise ValueError("tau must be in [0, 1]")
        if not (0.1 <= self.preselect_ratio <= 1.0):
            raise ValueError("preselect_ratio must be in [0.1, 1.0]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def tampering_preset(cls) -> "OnionHashConfig":
        """Configuration used in Table 5 tampering evaluation (N=10, R=0.15, W=0.05)."""
        return cls(num_slices=10, cluster_radius=0.15, min_weight=0.05, min_sphere_ratio=0.05)

    @classmethod
    def strict_preset(cls) -> "OnionHashConfig":
        """Most distinctive configuration found in Table 4 (N=20, R=0.01, W=0.01)."""
        return cls(num_slices=20, cluster_radius=0.01, min_weight=0.01, min_sphere_ratio=0.05)
