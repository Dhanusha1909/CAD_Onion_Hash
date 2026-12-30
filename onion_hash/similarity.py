"""Hash comparison and similarity methods (Section 2.5 & 3.4 of Prummer et al., 2024).

Implements all five similarity variants evaluated in the paper:
- OH-L : Larger-hash normalized similarity on angle hash
- OH-T : Threshold-based similarity on angle hash (tolerance T)
- OH-D : Larger-hash normalized similarity on distance hash
- OH-LD: Combined angle + distance larger-hash similarity (best in paper)
- OH-TD: Combined threshold angle + distance similarity (Fig. 6)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .config import SimilarityMethod
from .core import OnionHashResult


def _validate_same_length(hash_a: Sequence[int], hash_b: Sequence[int]) -> int:
    if len(hash_a) != len(hash_b):
        raise ValueError(
            f"Cannot compare hashes of different slice counts: {len(hash_a)} vs {len(hash_b)}"
        )
    if len(hash_a) == 0:
        raise ValueError("Cannot compare empty hashes")
    return len(hash_a)


def similarity_oh_l(hash_a: Sequence[int], hash_b: Sequence[int]) -> float:
    """OH-L: Larger-hash normalized similarity (Section 2.5 pseudocode).

    for i in layers:
        distance = |hash_a[i] - hash_b[i]|
        larger_hash = max(hash_a[i], hash_b[i])
        diffs.append(1 - distance / larger_hash)
    return sum(diffs) / num_of_layers
    """
    n = _validate_same_length(hash_a, hash_b)
    total = 0.0
    for a, b in zip(hash_a, hash_b):
        distance = abs(int(a) - int(b))
        larger = max(int(a), int(b))
        if larger == 0:
            total += 1.0  # Both empty slices (e.g., torus center hole) match perfectly
        else:
            total += 1.0 - (distance / larger)
    return total / n


def similarity_oh_t(
    hash_a: Sequence[int],
    hash_b: Sequence[int],
    threshold_t: float = 250.0,
) -> float:
    """OH-T: Threshold-based similarity (Section 2.5 pseudocode).

    distance_norm = sum(|hash_a[i] - hash_b[i]|) / num_of_layers
    return max(0, 1 - distance_norm / T)
    """
    if threshold_t <= 0:
        raise ValueError("threshold_t must be > 0")
    n = _validate_same_length(hash_a, hash_b)
    total_dist = sum(abs(int(a) - int(b)) for a, b in zip(hash_a, hash_b))
    distance_norm = total_dist / n
    return max(0.0, 1.0 - (distance_norm / threshold_t))


def similarity_oh_d(dist_a: Sequence[int], dist_b: Sequence[int]) -> float:
    """OH-D: Distance-hash similarity using larger-hash normalization."""
    return similarity_oh_l(dist_a, dist_b)


def similarity_oh_ld(
    angle_a: Sequence[int],
    dist_a: Sequence[int],
    angle_b: Sequence[int],
    dist_b: Sequence[int],
    angle_weight: float = 0.5,
) -> float:
    """OH-LD: Combined Larger-hash angle + distance similarity."""
    s_l = similarity_oh_l(angle_a, angle_b)
    s_d = similarity_oh_d(dist_a, dist_b)
    return angle_weight * s_l + (1.0 - angle_weight) * s_d


def similarity_oh_td(
    angle_a: Sequence[int],
    dist_a: Sequence[int],
    angle_b: Sequence[int],
    dist_b: Sequence[int],
    threshold_t: float = 250.0,
    angle_weight: float = 0.5,
) -> float:
    """OH-TD: Combined Threshold angle + distance similarity."""
    s_t = similarity_oh_t(angle_a, angle_b, threshold_t=threshold_t)
    s_d = similarity_oh_t(dist_a, dist_b, threshold_t=threshold_t)
    return angle_weight * s_t + (1.0 - angle_weight) * s_d


@dataclass(frozen=True)
class ComparisonResult:
    """Detailed comparison outcome across all five Onion-Hash similarity methods."""

    oh_t: float
    oh_l: float
    oh_d: float
    oh_td: float
    oh_ld: float
    is_exact_angle_collision: bool
    is_exact_distance_collision: bool
    is_exact_combined_collision: bool
    threshold_t: float
    tau: float

    def score_for(self, method: SimilarityMethod | str) -> float:
        m = SimilarityMethod(method)
        return {
            SimilarityMethod.OH_T: self.oh_t,
            SimilarityMethod.OH_L: self.oh_l,
            SimilarityMethod.OH_D: self.oh_d,
            SimilarityMethod.OH_TD: self.oh_td,
            SimilarityMethod.OH_LD: self.oh_ld,
        }[m]

    def is_similar(self, method: SimilarityMethod | str = SimilarityMethod.OH_LD, tau: float | None = None) -> bool:
        t = self.tau if tau is None else tau
        return self.score_for(method) > t

    def to_dict(self) -> dict:
        return {
            "OH-T": round(self.oh_t, 6),
            "OH-L": round(self.oh_l, 6),
            "OH-D": round(self.oh_d, 6),
            "OH-TD": round(self.oh_td, 6),
            "OH-LD": round(self.oh_ld, 6),
            "exact_angle_collision": self.is_exact_angle_collision,
            "exact_distance_collision": self.is_exact_distance_collision,
            "exact_combined_collision": self.is_exact_combined_collision,
            "similar_OH_LD": self.oh_ld > self.tau,
            "threshold_t": self.threshold_t,
            "tau": self.tau,
        }


def compare_hashes(
    hash_a: OnionHashResult | tuple[Sequence[int], Sequence[int]],
    hash_b: OnionHashResult | tuple[Sequence[int], Sequence[int]],
    threshold_t: float = 250.0,
    tau: float = 0.8,
) -> ComparisonResult:
    """Compare two Onion-Hashes across all five methods (OH-T, OH-L, OH-D, OH-TD, OH-LD)."""
    if isinstance(hash_a, OnionHashResult):
        ang_a, dist_a = hash_a.angle_hash, hash_a.distance_hash
        threshold_t = hash_a.config.threshold_t
        tau = hash_a.config.tau
    else:
        ang_a, dist_a = hash_a

    if isinstance(hash_b, OnionHashResult):
        ang_b, dist_b = hash_b.angle_hash, hash_b.distance_hash
    else:
        ang_b, dist_b = hash_b

    _validate_same_length(ang_a, ang_b)
    _validate_same_length(dist_a, dist_b)

    oh_t = similarity_oh_t(ang_a, ang_b, threshold_t=threshold_t)
    oh_l = similarity_oh_l(ang_a, ang_b)
    oh_d = similarity_oh_d(dist_a, dist_b)
    oh_td = similarity_oh_td(ang_a, dist_a, ang_b, dist_b, threshold_t=threshold_t)
    oh_ld = similarity_oh_ld(ang_a, dist_a, ang_b, dist_b)

    exact_a = list(ang_a) == list(ang_b)
    exact_d = list(dist_a) == list(dist_b)

    return ComparisonResult(
        oh_t=oh_t,
        oh_l=oh_l,
        oh_d=oh_d,
        oh_td=oh_td,
        oh_ld=oh_ld,
        is_exact_angle_collision=exact_a,
        is_exact_distance_collision=exact_d,
        is_exact_combined_collision=(exact_a and exact_d),
        threshold_t=threshold_t,
        tau=tau,
    )


def compare_pair_score(
    hash_a: OnionHashResult | tuple[Sequence[int], Sequence[int]],
    hash_b: OnionHashResult | tuple[Sequence[int], Sequence[int]],
    method: SimilarityMethod | str = SimilarityMethod.OH_LD,
    threshold_t: float = 250.0,
) -> float:
    """Fast single-method similarity score between two Onion-Hashes."""
    res = compare_hashes(hash_a, hash_b, threshold_t=threshold_t)
    return res.score_for(method)


def slice_angle_to_hash_value(angle_degrees: float) -> int:
    """Convert an inter-face angle in degrees [0, 180] to its theoretical uint16 hash value.

    Example: 90 deg -> sqrt(2)/2 * 65535 = 46340 (cube benchmark in Section 2.5);
             180 deg -> 65535 (opposite parallel plane surfaces).
    """
    import math

    rad = math.radians(max(0.0, min(180.0, angle_degrees)))
    chord_ratio = math.sin(rad / 2.0)  # chord length / (2 * r)
    return int(round(chord_ratio * 65535))


def hash_value_to_slice_angle(hash_value: int) -> float:
    """Inverse mapping from uint16 angle hash value back to degrees [0, 180]."""
    import math

    ratio = max(0.0, min(1.0, float(hash_value) / 65535.0))
    return math.degrees(2.0 * math.asin(ratio))
