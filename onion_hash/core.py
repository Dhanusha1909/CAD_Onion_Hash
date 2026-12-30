"""Core Onion-Hash 3D perceptual hashing algorithm (Section 2 of Prummer et al., 2024).

Pipeline:
1. Pre-processing: optional separation of disconnected sub-meshes & optional
   unit-sphere/unit-cube normalization for non-uniform scaling resistance.
2. Robust Center & Minimal Sub-Mesh Bounding Sphere (Section 2.1):
   - Compute initial center of mass (volume-based when watertight, else
     area-weighted surface centroid).
   - Build a k-d tree (O(n log n)) over all vertices and select the closest 95%
     to suppress outlier attacks (e.g., vertex spikes or distant satellites).
   - Build the convex hull of the selected sub-mesh vertices and compute its
     minimal bounding sphere radius around the robust center of mass.
   - Generate N concentric spheres linearly spaced from S * r_max to r_max.
3. Spherical Slicing & Geometry Projection (Section 2.2):
   - Extract all mesh triangle faces intersecting each sphere shell.
   - Angle Hash: project face unit normals from the sphere center onto the
     sphere dome (c + r_i * n_f); weight each dome-point by its face area.
   - Distance Hash (OH-D): extrapolate face normals from face centers to the
     orthogonal plane passing through the sphere center (|(x_f - c) . n_f|),
     taking the median per slice.
4. Dome-Point Clustering (Section 2.3):
   - Run DBSCAN with eps = R * r_i and min_samples = 1 to merge duplicate
     parallel-face normals and nearby angles.
   - Filter out clusters with relative weight below W.
   - Compute minimum pairwise distance from each cluster center to all other
     cluster centers; take the median as the slice feature v_i.
5. Perceptual Hash Generation (Section 2.4):
   - Map each slice value v_i into uint16 [0, 65535] via v_i * H / (2 * r_i).
   - Encode both angle hash and distance hash as 2 bytes * N (uint16 array,
     compact bytes, and paper-style dash-separated hex strings).
"""

from __future__ import annotations

import hashlib
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .config import HASH_MAX_VALUE, OnionHashConfig


@dataclass
class LayerDebugData:
    """Geometric snapshot of one onion layer for visualization and inspection."""

    layer_index: int
    radius: float
    num_intersecting_faces: int
    face_indices: np.ndarray
    intersection_points: np.ndarray   # (M, 3) face centers on/intersecting sphere
    dome_points: np.ndarray           # (M, 3) projected normal points on sphere dome
    dome_weights: np.ndarray          # (M,) face areas
    cluster_labels: np.ndarray        # (M,) DBSCAN cluster ID per dome point
    cluster_centers: np.ndarray       # (K, 3) kept cluster centers after weight filter
    cluster_weights: np.ndarray       # (K,) relative weights of kept clusters
    cluster_min_dists: np.ndarray     # (K,) min distance from each kept cluster to another
    raw_angle_value: float            # median of min cluster-center distances
    raw_distance_value: float         # median plane distance
    angle_hash: int                   # mapped uint16 [0, 65535]
    distance_hash: int                # mapped uint16 [0, 65535]


@dataclass
class OnionHashResult:
    """Complete output of Onion-Hash generation for a 3D mesh."""

    angle_hash: list[int]
    distance_hash: list[int]
    config: OnionHashConfig
    center: tuple[float, float, float]
    max_radius: float
    radii: list[float]
    elapsed_seconds: float
    num_vertices: int
    num_faces: int
    is_watertight: bool
    file_sha256: str | None = None
    component_hashes: list["OnionHashResult"] = field(default_factory=list)
    layers: list[LayerDebugData] = field(default_factory=list)

    @property
    def angle_hex(self) -> str:
        """Paper-style dash-separated lowercase hex (e.g. '32-91a-98e-860-84b-fffe')."""
        return "-".join(f"{v:x}" for v in self.angle_hash)

    @property
    def distance_hex(self) -> str:
        """Paper-style dash-separated lowercase hex for the distance hash."""
        return "-".join(f"{v:x}" for v in self.distance_hash)

    @property
    def angle_hex_padded(self) -> str:
        """Fixed-width 4-hex-digit per slice encoding."""
        return "-".join(f"{v:04x}" for v in self.angle_hash)

    @property
    def distance_hex_padded(self) -> str:
        return "-".join(f"{v:04x}" for v in self.distance_hash)

    @property
    def angle_bytes(self) -> bytes:
        """Compact binary representation: 2 bytes * N (big-endian uint16)."""
        return struct.pack(f">{len(self.angle_hash)}H", *self.angle_hash)

    @property
    def distance_bytes(self) -> bytes:
        """Compact binary representation: 2 bytes * N (big-endian uint16)."""
        return struct.pack(f">{len(self.distance_hash)}H", *self.distance_hash)

    @property
    def byte_size(self) -> int:
        """Storage size of the angle hash in bytes (2 * N)."""
        return 2 * len(self.angle_hash)

    @property
    def combined_byte_size(self) -> int:
        """Total storage size of angle + distance hashes (4 * N)."""
        return 4 * len(self.angle_hash)

    def to_dict(self, include_layers: bool = False) -> dict:
        data = {
            "angle_hash": list(self.angle_hash),
            "distance_hash": list(self.distance_hash),
            "angle_hex": self.angle_hex,
            "distance_hex": self.distance_hex,
            "angle_hex_padded": self.angle_hex_padded,
            "distance_hex_padded": self.distance_hex_padded,
            "byte_size": self.byte_size,
            "combined_byte_size": self.combined_byte_size,
            "center": list(self.center),
            "max_radius": float(self.max_radius),
            "radii": [float(r) for r in self.radii],
            "elapsed_seconds": float(self.elapsed_seconds),
            "num_vertices": int(self.num_vertices),
            "num_faces": int(self.num_faces),
            "is_watertight": bool(self.is_watertight),
            "file_sha256": self.file_sha256,
            "config": self.config.to_dict(),
        }
        if self.component_hashes:
            data["component_hashes"] = [
                ch.to_dict(include_layers=False) for ch in self.component_hashes
            ]
        if include_layers and self.layers:
            data["layers"] = [
                {
                    "layer_index": ld.layer_index,
                    "radius": float(ld.radius),
                    "num_intersecting_faces": int(ld.num_intersecting_faces),
                    "raw_angle_value": float(ld.raw_angle_value),
                    "raw_distance_value": float(ld.raw_distance_value),
                    "angle_hash": int(ld.angle_hash),
                    "distance_hash": int(ld.distance_hash),
                    "num_kept_clusters": int(len(ld.cluster_centers)),
                    "cluster_centers": ld.cluster_centers.tolist(),
                    "cluster_weights": ld.cluster_weights.tolist(),
                    "cluster_min_dists": ld.cluster_min_dists.tolist(),
                    "intersection_points": _downsample_array(ld.intersection_points, 300).tolist(),
                    "dome_points": _downsample_array(ld.dome_points, 300).tolist(),
                }
                for ld in self.layers
            ]
        return data


def _downsample_array(arr: np.ndarray, max_points: int) -> np.ndarray:
    if len(arr) <= max_points:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_points, dtype=int)
    return arr[idx]


def compute_file_sha256(path: str | Path) -> str:
    """Compute cryptographic SHA-256 hash of a file for contrast with perceptual hashing."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mesh(source: str | Path | trimesh.Trimesh) -> tuple[trimesh.Trimesh, str | None]:
    """Load a 3D mesh from file path or accept an existing Trimesh object."""
    if isinstance(source, trimesh.Trimesh):
        return source.copy(), None

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"3D model file not found: {path}")

    sha256 = compute_file_sha256(path)
    loaded = trimesh.load(str(path), force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError(f"No valid triangle meshes found in {path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Unsupported mesh type loaded from {path}: {type(loaded)}")

    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError(f"Mesh loaded from {path} is empty")
    return mesh, sha256


def _robust_initial_center(mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute area-weighted surface centroid (or volume center of mass if valid).

    Using area-weighted triangle centroid avoids vertex-density attacks (e.g.,
    heavy local subdivision or tiny dense air-bubbles) from shifting the initial
    reference center.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = float(np.sum(areas))

    if mesh.is_watertight:
        try:
            cm = np.asarray(mesh.center_mass, dtype=np.float64)
            if np.all(np.isfinite(cm)):
                return cm
        except Exception:
            pass

    if total_area > 1e-12:
        tri_centers = vertices[faces].mean(axis=1)
        return np.average(tri_centers, axis=0, weights=areas)

    return vertices.mean(axis=0)


def _normalize_to_unit_sphere(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Optional anisotropic normalization fitting model axes to unit bounds (Sec 3.2, 5.2)."""
    m = mesh.copy()
    extents = m.extents.astype(np.float64)
    extents = np.where(extents > 1e-12, extents, 1.0)
    m.apply_translation(-m.centroid)
    scale_mat = np.eye(4, dtype=np.float64)
    scale_mat[0, 0] = 2.0 / extents[0]
    scale_mat[1, 1] = 2.0 / extents[1]
    scale_mat[2, 2] = 2.0 / extents[2]
    m.apply_transform(scale_mat)
    return m


def _compute_robust_center_and_sphere(
    mesh: trimesh.Trimesh,
    preselect_ratio: float = 0.95,
    center_override: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Section 2.1: k-d tree 95% vertex pre-selection + convex hull bounding sphere.

    Refinements for exact symmetry, rotation invariance, and outlier (spike/satellite)
    resistance:
    1. When `center_override` is given (Section 2.1 center-tampering test), use it.
    2. Detect extreme radial outliers (spikes / distant satellites) relative to the
       coordinate-wise spatial median (which has a 50% breakdown point and cannot be
       shifted by pulling a few vertices to infinity).
    3. If extreme outliers exist (distance > 2.2x of the 90th-percentile radius), use
       the inlier sub-mesh's area-weighted centroid (ignoring outlier-connected faces)
       so a single stretched spike pyramid never hijacks `mesh.center_mass`.
       Otherwise, use the exact volume/area-weighted center of mass.
    4. Select the closest 95% of vertices via cKDTree (including equidistant ties at
       the cutoff so symmetric shapes like cubes never drop one corner) and compute
       the convex hull bounding radius around `robust_center`.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)

    if center_override is not None:
        initial_center = np.asarray(center_override, dtype=np.float64)
        robust_center = initial_center
    else:
        med_center = np.median(vertices, axis=0)
        med_dists = np.linalg.norm(vertices - med_center, axis=1)
        p90 = float(np.percentile(med_dists, 90)) if len(med_dists) > 0 else 0.0
        has_extreme_outlier = (p90 > 1e-12) and bool(np.any(med_dists > 2.2 * p90))

        if has_extreme_outlier:
            inlier_vert_mask = med_dists <= 1.5 * p90
            inlier_face_mask = np.all(inlier_vert_mask[faces], axis=1)
            if np.any(inlier_face_mask) and float(np.sum(areas[inlier_face_mask])) > 1e-12:
                tri_centers = vertices[faces[inlier_face_mask]].mean(axis=1)
                initial_center = np.average(tri_centers, axis=0, weights=areas[inlier_face_mask])
            elif np.any(inlier_vert_mask):
                initial_center = vertices[inlier_vert_mask].mean(axis=0)
            else:
                initial_center = med_center
        else:
            initial_center = _robust_initial_center(mesh)
        robust_center = initial_center

    if len(vertices) <= 4 or preselect_ratio >= 1.0:
        selected = vertices
    else:
        tree = cKDTree(vertices)
        k = max(4, int(np.floor(len(vertices) * preselect_ratio)))
        k = min(k, len(vertices))
        dists_all, _ = tree.query(robust_center, k=len(vertices))
        dists_all = np.atleast_1d(dists_all)
        cutoff_dist = float(dists_all[k - 1])
        # Include equidistant ties at the cutoff so symmetric meshes stay exact
        tol = 1e-7 * max(cutoff_dist, 1.0)
        keep_mask = np.linalg.norm(vertices - robust_center, axis=1) <= cutoff_dist + tol
        selected = vertices[keep_mask]
        if len(selected) < 4:
            selected = vertices

    # Build convex hull of the selected sub-mesh vertices
    try:
        if len(selected) >= 4:
            hull = ConvexHull(selected, qhull_options="QJ")
            hull_pts = selected[hull.vertices]
        else:
            hull_pts = selected
    except Exception:
        hull_pts = selected

    dists = np.linalg.norm(hull_pts - robust_center, axis=1)
    max_radius = float(np.max(dists)) if len(dists) > 0 else 0.0
    if max_radius < 1e-12:
        max_radius = float(np.max(np.linalg.norm(vertices - robust_center, axis=1)))
    if max_radius < 1e-12:
        max_radius = 1.0

    return robust_center, max_radius, hull_pts


def _point_to_triangles_min_dist(
    point: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact minimum Euclidean distance from a 3D point to N triangles.

    Implements Ericson's 'Real-Time Collision Detection' closest-point-on-triangle
    algorithm fully vectorized in NumPy.
    """
    ab = v1 - v0
    ac = v2 - v0
    ap = point - v0

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = point - v1
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = point - v2
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Allocate closest point array
    closest = np.empty_like(v0)

    # Region masks
    m1 = (d1 <= 0.0) & (d2 <= 0.0)
    m2 = (~m1) & (d3 >= 0.0) & (d4 <= d3)
    m3 = (~m1) & (~m2) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    m4 = (~m1) & (~m2) & (~m3) & (d6 >= 0.0) & (d5 <= d6)
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    m6 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    m7 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (~m6)

    if np.any(m1):
        closest[m1] = v0[m1]
    if np.any(m2):
        closest[m2] = v1[m2]
    if np.any(m3):
        denom = d1[m3] - d3[m3]
        v = np.where(np.abs(denom) > 1e-18, d1[m3] / np.where(np.abs(denom) > 1e-18, denom, 1.0), 0.0)
        closest[m3] = v0[m3] + v[:, None] * ab[m3]
    if np.any(m4):
        closest[m4] = v2[m4]
    if np.any(m5):
        denom = d2[m5] - d6[m5]
        w = np.where(np.abs(denom) > 1e-18, d2[m5] / np.where(np.abs(denom) > 1e-18, denom, 1.0), 0.0)
        closest[m5] = v0[m5] + w[:, None] * ac[m5]
    if np.any(m6):
        num = d4[m6] - d3[m6]
        denom = num + (d5[m6] - d6[m6])
        w = np.where(np.abs(denom) > 1e-18, num / np.where(np.abs(denom) > 1e-18, denom, 1.0), 0.0)
        closest[m6] = v1[m6] + w[:, None] * (v2[m6] - v1[m6])
    if np.any(m7):
        denom = va[m7] + vb[m7] + vc[m7]
        safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
        v = vb[m7] / safe_denom
        w = vc[m7] / safe_denom
        closest[m7] = v0[m7] + v[:, None] * ab[m7] + w[:, None] * ac[m7]

    return np.linalg.norm(point - closest, axis=1)


def _triangle_radial_bounds(
    center: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (min_dist, max_dist) from `center` to every triangle face."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    d0 = np.linalg.norm(v0 - center, axis=1)
    d1 = np.linalg.norm(v1 - center, axis=1)
    d2 = np.linalg.norm(v2 - center, axis=1)
    max_d = np.maximum(np.maximum(d0, d1), d2)
    min_d = _point_to_triangles_min_dist(center, v0, v1, v2)
    return min_d, max_d


def _weighted_median(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute exact median (or weighted median if weights provided)."""
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    if weights is None:
        return float(np.median(values))
    total = float(np.sum(weights))
    if total <= 1e-18:
        return float(np.median(values))
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_w = weights[order]
    cdf = np.cumsum(sorted_w) / total
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(idx, len(sorted_vals) - 1)
    return float(sorted_vals[idx])


def _dbscan_min_samples_1(points: np.ndarray, eps: float) -> np.ndarray:
    """Exact DBSCAN clustering with min_samples=1 via cKDTree + connected components.

    Mathematically identical to sklearn.cluster.DBSCAN(eps=eps, min_samples=1,
    metric='euclidean') because every point is a core point when min_samples=1,
    so clusters are strictly the connected components of the eps-neighborhood graph.
    Also runs ~20x faster with zero joblib/loky subprocess overhead on Windows.
    """
    m = len(points)
    if m <= 1:
        return np.zeros(m, dtype=np.int64)
    tree = cKDTree(points)
    pairs = tree.query_pairs(r=eps, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(m, dtype=np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(m, m)).tocsr()
    _, labels = connected_components(adj, directed=False)
    return labels.astype(np.int64)


def _cluster_dome_points(
    dome_points: np.ndarray,
    weights: np.ndarray,
    radius: float,
    cluster_radius_ratio: float,
    min_weight_ratio: float,
    denom_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Section 2.3: DBSCAN clustering of dome points + weight filtering + min center distance.

    Returns:
        labels: DBSCAN cluster ID for each input dome point
        kept_centers: (K, 3) cluster centers exceeding weight threshold W
        kept_rel_weights: (K,) relative weight of each kept cluster
        min_dists: (K,) minimum Euclidean distance from each kept cluster to any other
        raw_angle_val: median of min_dists (0.0 if < 2 clusters)
    """
    n = len(dome_points)
    if n == 0:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return np.empty((0,), dtype=np.int64), empty3, empty1, empty1, 0.0

    # eps = R * r_i; must be strictly > 0
    eps = max(float(cluster_radius_ratio * radius), 1e-9 * max(radius, 1.0))

    # Fast exact pre-merge of identical/near-identical normals reduces clustering runtime
    # on high-poly subdivided flat faces without changing cluster centers or weights.
    if n > 256:
        quant_scale = max(radius * 1e-5, 1e-12)
        quant = np.round(dome_points / quant_scale).astype(np.int64)
        _, inv_idx, unique_first = np.unique(quant, axis=0, return_inverse=True, return_index=True)
        num_unique = len(unique_first)
        if num_unique < n:
            u_weights = np.bincount(inv_idx, weights=weights, minlength=num_unique)
            u_points = np.zeros((num_unique, 3), dtype=np.float64)
            np.add.at(u_points, inv_idx, dome_points * weights[:, None])
            safe_uw = np.where(u_weights > 1e-18, u_weights, 1.0)
            u_points /= safe_uw[:, None]
            u_labels = _dbscan_min_samples_1(u_points, eps)
            labels = u_labels[inv_idx]
            work_pts, work_w, work_labels = u_points, u_weights, u_labels
        else:
            labels = _dbscan_min_samples_1(dome_points, eps)
            work_pts, work_w, work_labels = dome_points, weights, labels
    else:
        labels = _dbscan_min_samples_1(dome_points, eps)
        work_pts, work_w, work_labels = dome_points, weights, labels

    unique_labels = np.unique(work_labels)
    total_w = float(denom_weight) if denom_weight > 1e-18 else float(np.sum(work_w))
    if total_w <= 1e-18:
        total_w = float(len(work_pts))

    centers_list: list[np.ndarray] = []
    rel_weights_list: list[float] = []

    # Reconstruct sphere center offset relative to dome_points? No, we keep the cluster
    # centroid directly as the average of dome points in the cluster (weighted by face area).
    for cid in unique_labels:
        mask = work_labels == cid
        cw = float(np.sum(work_w[mask]))
        rel_w = cw / total_w
        if rel_w >= min_weight_ratio:
            if cw > 1e-18:
                cc = np.average(work_pts[mask], axis=0, weights=work_w[mask])
            else:
                cc = np.mean(work_pts[mask], axis=0)
            centers_list.append(cc)
            rel_weights_list.append(rel_w)

    if len(centers_list) == 0:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return labels, empty3, empty1, empty1, 0.0

    kept_centers = np.vstack(centers_list)
    kept_rel_weights = np.asarray(rel_weights_list, dtype=np.float64)

    if len(kept_centers) < 2:
        # Single dominant normal direction — no inter-cluster angle distance
        return labels, kept_centers, kept_rel_weights, np.zeros((1,), dtype=np.float64), 0.0

    # Pairwise Euclidean distance matrix between cluster centers
    diff = kept_centers[:, None, :] - kept_centers[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist_mat, np.inf)
    min_dists = np.min(dist_mat, axis=1)
    # Cap slightly above diameter due to floating point noise
    min_dists = np.clip(min_dists, 0.0, 2.0 * radius)
    raw_angle_val = float(np.median(min_dists))
    return labels, kept_centers, kept_rel_weights, min_dists, raw_angle_val


def _map_to_hash_space(value: float, radius: float) -> int:
    """Section 2.4 mapping function: v_i * H / (2 * r_i), H = 2^16 - 1."""
    if radius <= 1e-12 or value <= 0.0:
        return 0
    mapped = value * (HASH_MAX_VALUE / (2.0 * radius))
    return int(np.clip(np.rint(mapped), 0, HASH_MAX_VALUE))


def _compute_single_mesh_hash(
    mesh: trimesh.Trimesh,
    config: OnionHashConfig,
    file_sha256: str | None = None,
    include_layers: bool = False,
) -> OnionHashResult:
    """Compute Onion-Hash for a single mesh component."""
    t0 = time.perf_counter()

    work_mesh = _normalize_to_unit_sphere(mesh) if config.normalize_unit_sphere else mesh
    vertices = np.asarray(work_mesh.vertices, dtype=np.float64)
    faces = np.asarray(work_mesh.faces, dtype=np.int64)
    face_normals = np.asarray(work_mesh.face_normals, dtype=np.float64)
    face_areas = np.asarray(work_mesh.area_faces, dtype=np.float64)
    face_centers = vertices[faces].mean(axis=1)

    # Filter out degenerate faces with zero normal/area
    norm_lens = np.linalg.norm(face_normals, axis=1)
    valid_face_mask = (norm_lens > 1e-12) & (face_areas > 1e-18)
    if not np.any(valid_face_mask):
        elapsed = time.perf_counter() - t0
        return OnionHashResult(
            angle_hash=[0] * config.num_slices,
            distance_hash=[0] * config.num_slices,
            config=config,
            center=(0.0, 0.0, 0.0),
            max_radius=0.0,
            radii=[0.0] * config.num_slices,
            elapsed_seconds=elapsed,
            num_vertices=len(vertices),
            num_faces=len(faces),
            is_watertight=bool(work_mesh.is_watertight),
            file_sha256=file_sha256,
        )

    valid_idx = np.nonzero(valid_face_mask)[0]
    v_faces = faces[valid_idx]
    v_normals = face_normals[valid_idx] / norm_lens[valid_idx, None]
    v_areas = face_areas[valid_idx]
    v_centers = face_centers[valid_idx]

    # Step 1: Robust center and minimal sub-mesh bounding sphere (Section 2.1)
    center, max_radius, _ = _compute_robust_center_and_sphere(
        work_mesh,
        preselect_ratio=config.preselect_ratio,
        center_override=config.center_override,
    )

    # Filter faces attached to extreme outlier vertices (e.g., vertex spikes or distant
    # satellites beyond 2.2 * p90 radial distance) when preselect_ratio < 1.0,
    # directly honoring Section 2.1 & 4.2 (95% closest sub-mesh excludes outliers).
    if config.preselect_ratio < 1.0 and config.center_override is None and len(vertices) >= 8:
        v_dists = np.linalg.norm(vertices - center[None, :], axis=1)
        p90_r = float(np.percentile(v_dists, 90))
        if p90_r > 1e-12 and np.any(v_dists > 2.2 * p90_r):
            inlier_verts = v_dists <= 1.8 * p90_r
            inlier_faces_mask = np.all(inlier_verts[v_faces], axis=1)
            if np.any(inlier_faces_mask):
                valid_idx = valid_idx[inlier_faces_mask]
                v_faces = v_faces[inlier_faces_mask]
                v_normals = v_normals[inlier_faces_mask]
                v_areas = v_areas[inlier_faces_mask]
                v_centers = v_centers[inlier_faces_mask]

    # Generate N linearly spaced concentric sphere radii from S * r_max to r_max
    min_r = config.min_sphere_ratio * max_radius
    if config.num_slices == 1:
        radii = np.array([max_radius], dtype=np.float64)
    else:
        # Slight inward epsilon (0.9999) ensures outer sphere reliably cuts hull faces
        radii = np.linspace(min_r, max_radius * 0.9999, config.num_slices, dtype=np.float64)

    # Precompute exact triangle radial intervals relative to robust center once
    min_dists, max_dists = _triangle_radial_bounds(center, vertices, v_faces)

    # Small tolerance so boundary faces touching r_i (e.g. cube faces) are cleanly captured
    tol = 1e-7 * max(max_radius, 1.0)

    # First collect intersecting faces per layer (needed if weight_mode == "global")
    layer_face_selections: list[np.ndarray] = []
    global_weight = 0.0
    for r_i in radii:
        sel = np.nonzero((min_dists - tol <= r_i) & (max_dists + tol >= r_i))[0]
        layer_face_selections.append(sel)
        if len(sel) > 0:
            global_weight += float(np.sum(v_areas[sel]))

    angle_hashes: list[int] = []
    distance_hashes: list[int] = []
    layer_debug_list: list[LayerDebugData] = []

    for i, r_i in enumerate(radii):
        sel = layer_face_selections[i]
        r_f = float(r_i)
        if len(sel) == 0:
            angle_hashes.append(0)
            distance_hashes.append(0)
            if include_layers:
                empty3 = np.empty((0, 3), dtype=np.float64)
                empty1 = np.empty((0,), dtype=np.float64)
                layer_debug_list.append(
                    LayerDebugData(
                        layer_index=i,
                        radius=r_f,
                        num_intersecting_faces=0,
                        face_indices=np.empty((0,), dtype=np.int64),
                        intersection_points=empty3,
                        dome_points=empty3,
                        dome_weights=empty1,
                        cluster_labels=np.empty((0,), dtype=np.int64),
                        cluster_centers=empty3,
                        cluster_weights=empty1,
                        cluster_min_dists=empty1,
                        raw_angle_value=0.0,
                        raw_distance_value=0.0,
                        angle_hash=0,
                        distance_hash=0,
                    )
                )
            continue

        sel_normals = v_normals[sel]
        sel_areas = v_areas[sel]
        sel_centers = v_centers[sel]

        # Step 2a: Dome-point projection (Section 2.2)
        dome_points = center[None, :] + r_f * sel_normals

        # Step 2b: Distance hash — perpendicular distance from face to orthogonal
        # plane passing through the sphere center: |(x_f - c) . n_f|
        plane_dists = np.abs(np.einsum("ij,ij->i", sel_centers - center[None, :], sel_normals))
        # Use weighted median or standard median? Area-weighting makes it invariant to
        # face subdivision on flat planes while remaining identical on uniform meshes!
        raw_dist_val = _weighted_median(plane_dists, sel_areas)
        raw_dist_val = float(np.clip(raw_dist_val, 0.0, 2.0 * r_f))

        # Step 3: DBSCAN clustering & weight filtering (Section 2.3)
        layer_w = float(np.sum(sel_areas))
        denom_w = global_weight if config.weight_mode == "global" else layer_w
        labels, kept_centers, kept_rel_w, min_cc_dists, raw_angle_val = _cluster_dome_points(
            dome_points=dome_points,
            weights=sel_areas,
            radius=r_f,
            cluster_radius_ratio=config.cluster_radius,
            min_weight_ratio=config.min_weight,
            denom_weight=denom_w,
        )

        # Step 4: Map raw values to 16-bit hash space [0, 65535] (Section 2.4)
        a_hash = _map_to_hash_space(raw_angle_val, r_f)
        d_hash = _map_to_hash_space(raw_dist_val, r_f)
        angle_hashes.append(a_hash)
        distance_hashes.append(d_hash)

        if include_layers:
            layer_debug_list.append(
                LayerDebugData(
                    layer_index=i,
                    radius=r_f,
                    num_intersecting_faces=len(sel),
                    face_indices=valid_idx[sel],
                    intersection_points=sel_centers,
                    dome_points=dome_points,
                    dome_weights=sel_areas,
                    cluster_labels=labels,
                    cluster_centers=kept_centers,
                    cluster_weights=kept_rel_w,
                    cluster_min_dists=min_cc_dists,
                    raw_angle_value=raw_angle_val,
                    raw_distance_value=raw_dist_val,
                    angle_hash=a_hash,
                    distance_hash=d_hash,
                )
            )

    elapsed = time.perf_counter() - t0
    return OnionHashResult(
        angle_hash=angle_hashes,
        distance_hash=distance_hashes,
        config=config,
        center=(float(center[0]), float(center[1]), float(center[2])),
        max_radius=max_radius,
        radii=[float(r) for r in radii],
        elapsed_seconds=elapsed,
        num_vertices=len(vertices),
        num_faces=len(faces),
        is_watertight=bool(work_mesh.is_watertight),
        file_sha256=file_sha256,
        layers=layer_debug_list,
    )


def compute_onion_hash(
    source: str | Path | trimesh.Trimesh,
    config: OnionHashConfig | None = None,
    include_layers: bool = False,
) -> OnionHashResult:
    """Compute the Onion-Hash perceptual fingerprint for a 3D model.

    Args:
        source: File path (STL, OBJ, PLY, OFF, GLTF, etc.) or a trimesh.Trimesh.
        config: Optional OnionHashConfig (defaults to paper Section 3.1 config).
        include_layers: If True, retain per-layer geometric points & clusters
            for 2D/3D visualization.

    Returns:
        OnionHashResult containing angle_hash, distance_hash, hex/byte encodings,
        timing metrics, and optional layer debug data.
    """
    cfg = config or OnionHashConfig()
    cfg.validate()

    mesh, file_sha256 = load_mesh(source)

    if cfg.separate_disconnected:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            # Sort components descending by surface area so primary object comes first
            components = sorted(components, key=lambda c: float(c.area), reverse=True)
            comp_results = [
                _compute_single_mesh_hash(comp, cfg, file_sha256=file_sha256, include_layers=(i == 0 and include_layers))
                for i, comp in enumerate(components)
                if len(comp.faces) > 0
            ]
            if comp_results:
                primary = comp_results[0]
                primary.component_hashes = comp_results
                primary.num_vertices = len(mesh.vertices)
                primary.num_faces = len(mesh.faces)
                primary.elapsed_seconds = sum(r.elapsed_seconds for r in comp_results)
                return primary

    return _compute_single_mesh_hash(mesh, cfg, file_sha256=file_sha256, include_layers=include_layers)


def encode_hash_hex(values: Sequence[int], padded: bool = False) -> str:
    """Encode a sequence of uint16 slice values into dash-separated lowercase hex."""
    fmt = "{:04x}" if padded else "{:x}"
    return "-".join(fmt.format(int(v)) for v in values)


def decode_hash_hex(hex_str: str) -> list[int]:
    """Decode a dash-separated hex hash string back into uint16 integers."""
    parts = [p.strip() for p in hex_str.strip().split("-") if p.strip()]
    values = [int(p, 16) for p in parts]
    for v in values:
        if not (0 <= v <= HASH_MAX_VALUE):
            raise ValueError(f"Decoded hash value {v} out of uint16 range [0, {HASH_MAX_VALUE}]")
    return values
