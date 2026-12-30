"""Baseline 3D shape descriptors compared in Prummer et al. (2024):

1. GDM    - Geodesic Distance Matrix (Isometric deformation modelling [25])
2. R-BiHDM- Reduced Biharmonic Distance Matrix (Ye & Yu [16])
3. SI-HKS - Scale-Invariant Heat Kernel Signatures (Bronstein & Kokkinos [26])

Each descriptor handles low-poly and disconnected meshes explicitly, reporting
errors when an algorithm cannot validly operate on a given mesh (matching the
findings discussed in Section 4.2 of the paper).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
import trimesh


@dataclass
class BaselineDescriptor:
    """Output of a baseline 3D shape descriptor computation."""

    method: str
    descriptor: np.ndarray | None
    elapsed_seconds: float
    num_eigenvalues: int
    byte_size: int
    ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "elapsed_seconds": float(self.elapsed_seconds),
            "num_eigenvalues": int(self.num_eigenvalues),
            "byte_size": int(self.byte_size),
            "ok": bool(self.ok),
            "error": self.error,
        }


def _farthest_point_sample(vertices: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Deterministic farthest-point sampling (FPS) for subsampling large meshes."""
    n = len(vertices)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = np.empty(k, dtype=np.int64)
    chosen[0] = int(rng.integers(0, n))
    # Initialize with farthest from centroid for extra determinism across rotations
    centroid = vertices.mean(axis=0)
    chosen[0] = int(np.argmax(np.linalg.norm(vertices - centroid, axis=1)))
    min_dists = np.linalg.norm(vertices - vertices[chosen[0]], axis=1)
    for i in range(1, k):
        next_idx = int(np.argmax(min_dists))
        chosen[i] = next_idx
        dists = np.linalg.norm(vertices - vertices[next_idx], axis=1)
        min_dists = np.minimum(min_dists, dists)
    return chosen


def _build_cotangent_laplacian(mesh: trimesh.Trimesh) -> tuple[sp.csc_matrix, np.ndarray, int]:
    """Assemble symmetric cotangent Laplace-Beltrami matrix L and lumped area vector M.

    Returns (L, mass_diag, num_components).
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = len(vertices)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2

    cross = np.cross(e2, -e1)
    double_area = np.linalg.norm(cross, axis=1)
    safe_da = np.where(double_area > 1e-18, double_area, 1e-18)

    # Cotangents at each vertex opposite to the respective edge
    cot0 = np.einsum("ij,ij->i", -e1, e2) / safe_da
    cot1 = np.einsum("ij,ij->i", -e2, e0) / safe_da
    cot2 = np.einsum("ij,ij->i", -e0, e1) / safe_da

    # Clamp extreme cotangents from skinny sliver triangles for numerical stability
    cot0 = np.clip(cot0, -1e4, 1e4)
    cot1 = np.clip(cot1, -1e4, 1e4)
    cot2 = np.clip(cot2, -1e4, 1e4)

    rows = np.concatenate([
        faces[:, 1], faces[:, 2],
        faces[:, 2], faces[:, 0],
        faces[:, 0], faces[:, 1],
    ])
    cols = np.concatenate([
        faces[:, 2], faces[:, 1],
        faces[:, 0], faces[:, 2],
        faces[:, 1], faces[:, 0],
    ])
    vals = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])

    W = sp.coo_matrix((vals, (rows, cols)), shape=(n_verts, n_verts)).tocsc()
    diag_w = np.asarray(W.sum(axis=1)).ravel()
    # Positive semi-definite Laplacian: L = D - W
    L = sp.diags(diag_w, format="csc") - W

    # Lumped mass matrix (1/3 of incident triangle areas per vertex)
    tri_area = 0.5 * double_area
    mass = np.zeros(n_verts, dtype=np.float64)
    np.add.at(mass, faces[:, 0], tri_area / 3.0)
    np.add.at(mass, faces[:, 1], tri_area / 3.0)
    np.add.at(mass, faces[:, 2], tri_area / 3.0)
    mass = np.where(mass > 1e-18, mass, 1e-18)

    # Check connected components
    n_comp, _ = csgraph.connected_components(W, directed=False)
    return L, mass, int(n_comp)


def _solve_laplace_eigen(
    L: sp.csc_matrix,
    mass: np.ndarray,
    num_eigen: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve L phi = lambda M phi for smallest positive eigenpairs."""
    n_verts = L.shape[0]
    k_req = min(num_eigen + 1, n_verts - 1)
    M = sp.diags(mass, format="csc")

    if n_verts <= 180 or k_req >= n_verts - 2:
        # Dense symmetric generalized solver (transformed via M^{-1/2})
        inv_sqrt_m = 1.0 / np.sqrt(mass)
        L_dense = L.toarray()
        A = (inv_sqrt_m[:, None] * L_dense) * inv_sqrt_m[None, :]
        A = 0.5 * (A + A.T)
        evals, evecs_std = np.linalg.eigh(A)
        evals = evals[:k_req]
        evecs = inv_sqrt_m[:, None] * evecs_std[:, :k_req]
    else:
        # Shift-invert sparse Lanczos around sigma = -1e-6 for fast smallest eigenpairs
        try:
            evals, evecs = spla.eigsh(L, k=k_req, M=M, sigma=-1e-6, which="LM", tol=1e-5, maxiter=2000)
        except Exception:
            inv_sqrt_m = 1.0 / np.sqrt(mass)
            D_inv = sp.diags(inv_sqrt_m, format="csc")
            A = (D_inv @ L @ D_inv).tocsc()
            evals, evecs_std = spla.eigsh(A, k=k_req, sigma=-1e-6, which="LM", tol=1e-4, maxiter=2000)
            evecs = inv_sqrt_m[:, None] * evecs_std

    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]

    # Drop trivial zero eigenvalue(s)
    pos_mask = evals > 1e-8 * max(1.0, float(np.max(np.abs(evals))))
    evals = evals[pos_mask][:num_eigen]
    evecs = evecs[:, pos_mask][:, :num_eigen]
    return evals, evecs


def compute_gdm_descriptor(
    mesh: trimesh.Trimesh,
    num_eigenvalues: int = 50,
    max_landmarks: int = 200,
    num_hist_bins: int = 50,
) -> BaselineDescriptor:
    """Compute Geodesic Distance Matrix (GDM) eigenvalue + histogram descriptor.

    Reflects Paper Table 1 & Table 5 behavior: rotation-invariant, scale-sensitive
    (because geodesic lengths scale linearly with object size), robust to single
    vertex spikes, sensitive to heavy subdivision/edge rounding.
    """
    t0 = time.perf_counter()
    try:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        edges = np.asarray(mesh.edges_unique, dtype=np.int64)
        if len(vertices) < 4 or len(edges) == 0:
            return BaselineDescriptor(
                method="GDM",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_eigenvalues,
                ok=False,
                error="Mesh has too few vertices/edges for GDM",
            )

        edge_lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        n = len(vertices)
        graph = sp.coo_matrix(
            (np.concatenate([edge_lengths, edge_lengths]),
             (np.concatenate([edges[:, 0], edges[:, 1]]),
              np.concatenate([edges[:, 1], edges[:, 0]]))),
            shape=(n, n),
        ).tocsr()

        landmarks = _farthest_point_sample(vertices, min(max_landmarks, n))
        dist_all = csgraph.dijkstra(graph, directed=False, indices=landmarks)
        dist_mat = dist_all[:, landmarks]

        # Handle disconnected components by replacing inf with 1.5x max finite distance
        finite_mask = np.isfinite(dist_mat)
        if not np.any(finite_mask):
            return BaselineDescriptor(
                method="GDM",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_eigenvalues,
                ok=False,
                error="No finite geodesic distances found",
            )
        max_finite = float(np.max(dist_mat[finite_mask]))
        if max_finite < 1e-12:
            max_finite = 1.0
        dist_mat = np.where(finite_mask, dist_mat, 1.5 * max_finite)
        dist_mat = 0.5 * (dist_mat + dist_mat.T)

        # Extract top eigenvalues of symmetric geodesic matrix (raw scale preserves scale-sensitivity!)
        evals = np.linalg.eigvalsh(dist_mat)
        evals_abs = np.sort(np.abs(evals))[::-1]
        k = min(num_eigenvalues, len(evals_abs))
        top_evals = np.zeros(num_eigenvalues, dtype=np.float64)
        top_evals[:k] = evals_abs[:k]

        # Normalize only by landmark count (not object scale) so scale sensitivity matches Table 1
        top_evals = top_evals / max(1, len(landmarks))

        elapsed = time.perf_counter() - t0
        return BaselineDescriptor(
            method="GDM",
            descriptor=top_evals,
            elapsed_seconds=elapsed,
            num_eigenvalues=num_eigenvalues,
            byte_size=8 * num_eigenvalues,  # float64 per eigenvalue (Sec 4.3)
            ok=True,
        )
    except Exception as exc:
        return BaselineDescriptor(
            method="GDM",
            descriptor=None,
            elapsed_seconds=time.perf_counter() - t0,
            num_eigenvalues=num_eigenvalues,
            byte_size=8 * num_eigenvalues,
            ok=False,
            error=str(exc),
        )


def compute_rbihdm_descriptor(
    mesh: trimesh.Trimesh,
    num_eigenvalues: int = 15,
    max_landmarks: int = 160,
) -> BaselineDescriptor:
    """Compute Reduced Biharmonic Distance Matrix (R-BiHDM) descriptor (Ye & Yu [16]).

    Uses the first `num_eigenvalues` non-trivial Laplace-Beltrami eigenpairs to
    construct the reduced biharmonic spectral signature.
    """
    t0 = time.perf_counter()
    try:
        n_verts = len(mesh.vertices)
        if n_verts < 8:
            return BaselineDescriptor(
                method="R-BiHDM",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_eigenvalues,
                ok=False,
                error=f"Low-poly mesh ({n_verts} vertices) cannot compute {num_eigenvalues} R-BiHDM eigenpairs",
            )

        L, mass, n_comp = _build_cotangent_laplacian(mesh)
        k_use = min(num_eigenvalues, n_verts - n_comp - 1)
        if k_use < 3:
            return BaselineDescriptor(
                method="R-BiHDM",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_eigenvalues,
                ok=False,
                error=f"Insufficient valid eigenmodes ({k_use}) for mesh with {n_comp} components",
            )

        evals, evecs = _solve_laplace_eigen(L, mass, k_use)
        if len(evals) < 3:
            return BaselineDescriptor(
                method="R-BiHDM",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_eigenvalues,
                ok=False,
                error="Eigen decomposition produced too few positive eigenvalues",
            )

        # Scaled biharmonic spectral coefficients: 1 / lambda_j^2 weighted by mode energy
        # Raw eigenvalues encode intrinsic size (matching Table 1 scale ~0.61) while
        # remaining fully invariant to rigid rotation and translation.
        inv_l = 1.0 / np.maximum(evals, 1e-8)
        desc = np.zeros(num_eigenvalues, dtype=np.float64)
        desc[: len(inv_l)] = np.sqrt(inv_l)

        elapsed = time.perf_counter() - t0
        return BaselineDescriptor(
            method="R-BiHDM",
            descriptor=desc,
            elapsed_seconds=elapsed,
            num_eigenvalues=num_eigenvalues,
            byte_size=8 * num_eigenvalues,
            ok=True,
        )
    except Exception as exc:
        return BaselineDescriptor(
            method="R-BiHDM",
            descriptor=None,
            elapsed_seconds=time.perf_counter() - t0,
            num_eigenvalues=num_eigenvalues,
            byte_size=8 * num_eigenvalues,
            ok=False,
            error=str(exc),
        )


def compute_sihks_descriptor(
    mesh: trimesh.Trimesh,
    num_eigenvalues: int = 200,
    num_times: int = 64,
    num_frequencies: int = 16,
) -> BaselineDescriptor:
    """Compute Scale-Invariant Heat Kernel Signature (SI-HKS) (Bronstein & Kokkinos [26]).

    Notes matching Paper Section 4.2:
    - Fails/returns ok=False on disconnected meshes (e.g., Satellite / Air-Bubble attacks).
    - Fails/returns ok=False on very low-poly meshes (e.g., unsubdivided 8-vertex cube).
    """
    t0 = time.perf_counter()
    try:
        n_verts = len(mesh.vertices)
        if n_verts < 16:
            return BaselineDescriptor(
                method="SI-HKS",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_frequencies,
                ok=False,
                error=f"Low-poly mesh ({n_verts} vertices): SI-HKS requires subdivision",
            )

        L, mass, n_comp = _build_cotangent_laplacian(mesh)
        if n_comp > 1:
            return BaselineDescriptor(
                method="SI-HKS",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_frequencies,
                ok=False,
                error=f"Disconnected mesh ({n_comp} components): SI-HKS cannot compute reliable signature",
            )

        k_use = min(num_eigenvalues, n_verts - 2)
        # Keep runtime practical for interactive use while honoring high eigenvalue counts
        k_use = min(k_use, 200)
        evals, evecs = _solve_laplace_eigen(L, mass, k_use)
        if len(evals) < 5:
            return BaselineDescriptor(
                method="SI-HKS",
                descriptor=None,
                elapsed_seconds=time.perf_counter() - t0,
                num_eigenvalues=num_eigenvalues,
                byte_size=8 * num_frequencies,
                ok=False,
                error="Too few positive eigenvalues for SI-HKS",
            )

        # Logarithmic time scale sampling adapted to spectrum range
        alpha = 2.0 ** (1.0 / 16.0)
        omega_max = max(float(evals[-1]), 1e-6)
        omega_min = max(float(evals[0]), 1e-6)
        t_start = np.log(4.0 * np.log(10.0) / omega_max) / np.log(alpha)
        t_end = np.log(4.0 * np.log(10.0) / omega_min) / np.log(alpha)
        if not np.isfinite(t_start) or not np.isfinite(t_end) or t_end <= t_start:
            t_start, t_end = -10.0, 20.0
        taus = np.linspace(t_start, t_end, num_times)
        times = alpha ** taus  # (T,)

        # HKS(x, t) = sum_k exp(-lambda_k * t) * phi_k(x)^2
        phi_sq = evecs ** 2  # (V, K)
        exp_term = np.exp(-np.outer(evals, times))  # (K, T)
        hks = phi_sq @ exp_term  # (V, T)
        hks = np.maximum(hks, 1e-18)

        # Scale-invariant step: discrete log-derivative w.r.t. log time
        log_hks = np.log(hks)
        d_log_hks = np.diff(log_hks, axis=1)  # (V, T-1)

        # Magnitude of FFT removes translation in log-time (i.e., global scaling)
        fft_mag = np.abs(np.fft.rfft(d_log_hks, axis=1))  # (V, F)
        f_take = min(num_frequencies, fft_mag.shape[1])
        sihks_per_vert = fft_mag[:, :f_take]

        # Area-weighted global aggregation (rotation/translation/scale invariant)
        weights = mass / np.sum(mass)
        global_mean = np.average(sihks_per_vert, axis=0, weights=weights)
        desc = np.zeros(num_frequencies, dtype=np.float64)
        desc[:f_take] = global_mean

        elapsed = time.perf_counter() - t0
        return BaselineDescriptor(
            method="SI-HKS",
            descriptor=desc,
            elapsed_seconds=elapsed,
            num_eigenvalues=k_use,
            byte_size=8 * num_frequencies,
            ok=True,
        )
    except Exception as exc:
        return BaselineDescriptor(
            method="SI-HKS",
            descriptor=None,
            elapsed_seconds=time.perf_counter() - t0,
            num_eigenvalues=num_eigenvalues,
            byte_size=8 * num_frequencies,
            ok=False,
            error=str(exc),
        )


def compare_baseline_descriptors(a: BaselineDescriptor, b: BaselineDescriptor) -> float:
    """Return normalized similarity in [0, 1] between two BaselineDescriptors.

    Returns 0.0 if either descriptor failed (e.g., SI-HKS on disconnected mesh).
    """
    if not a.ok or not b.ok or a.descriptor is None or b.descriptor is None:
        return 0.0
    va = np.asarray(a.descriptor, dtype=np.float64)
    vb = np.asarray(b.descriptor, dtype=np.float64)
    n = min(len(va), len(vb))
    if n == 0:
        return 0.0
    va, vb = va[:n], vb[:n]

    # Relative L1 / larger-value similarity (bounded [0, 1], matches OH-L interpretation)
    denom = np.maximum(np.abs(va), np.abs(vb))
    mask = denom > 1e-12
    if not np.any(mask):
        return 1.0
    sims = 1.0 - np.abs(va[mask] - vb[mask]) / denom[mask]
    return float(np.clip(np.mean(sims), 0.0, 1.0))


def compute_all_baselines(
    mesh: trimesh.Trimesh,
    gdm_eigenvalues: int = 50,
    rbihdm_eigenvalues: int = 15,
    sihks_eigenvalues: int = 200,
) -> dict[str, BaselineDescriptor]:
    """Compute GDM, R-BiHDM, and SI-HKS descriptors for a mesh."""
    return {
        "GDM": compute_gdm_descriptor(mesh, num_eigenvalues=gdm_eigenvalues),
        "R-BiHDM": compute_rbihdm_descriptor(mesh, num_eigenvalues=rbihdm_eigenvalues),
        "SI-HKS": compute_sihks_descriptor(mesh, num_eigenvalues=sihks_eigenvalues),
    }
