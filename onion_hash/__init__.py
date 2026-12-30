"""Onion-Hash: A robust 3D perceptual hash for asset authentication.

Full reproduction of Prummer, Regnath & Kosch (2024), Elsevier Computer-Aided Design.
"""

from .config import HASH_MAX_VALUE, OnionHashConfig, SimilarityMethod
from .core import (
    LayerDebugData,
    OnionHashResult,
    compute_file_sha256,
    compute_onion_hash,
    decode_hash_hex,
    encode_hash_hex,
    load_mesh,
)
from .similarity import (
    ComparisonResult,
    compare_hashes,
    compare_pair_score,
    hash_value_to_slice_angle,
    similarity_oh_d,
    similarity_oh_l,
    similarity_oh_ld,
    similarity_oh_t,
    similarity_oh_td,
    slice_angle_to_hash_value,
)

__version__ = "1.0.0"

__all__ = [
    "HASH_MAX_VALUE",
    "OnionHashConfig",
    "SimilarityMethod",
    "LayerDebugData",
    "OnionHashResult",
    "ComparisonResult",
    "compute_onion_hash",
    "compute_file_sha256",
    "load_mesh",
    "encode_hash_hex",
    "decode_hash_hex",
    "compare_hashes",
    "compare_pair_score",
    "similarity_oh_l",
    "similarity_oh_t",
    "similarity_oh_d",
    "similarity_oh_ld",
    "similarity_oh_td",
    "slice_angle_to_hash_value",
    "hash_value_to_slice_angle",
]
