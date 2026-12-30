"""Basic 3D transformations and all 8 malicious tampering attacks (Fig. 5, Tables 1 & 5).

Basic modifications (Section 3.2):
- Rotation (45 deg steps around all axes, or arbitrary random)
- Translation
- Uniform scaling (0.1, 3.0, random)
- Combined rotation + uniform scaling
- Non-uniform (deform) scaling ([1, 1.2, 1], [1, 3.0, 1], [2, 1, 1])
- Center-of-mass tampering perturbation (1% randomized scalar, Section 2.1)

Malicious tampering attacks (Figure 5 & Table 5):
(a) Bevel          - Bevel sharp edges (1mm, 2mm, 5mm)
(b) Spike          - Drag 1, 2, or 3 vertices far outside the mesh
(c) Air-Bubbles    - Insert 1, 2, or 3 internal spheres merged into mesh
(d) Subdivide      - Flat-preserving midpoint mesh subdivision (1, 2, 3 steps)
(e) Rounding       - Round/fillet edges creating curved segments (40, 80, 120, 160mm)
(f) Satellite      - Add 1 or 2 unconnected distant icospheres
(g) Merged Faces   - Randomly merge/re-triangulate coplanar faces (1, 2, 3 steps)
(h) Noise          - Random vertex displacement noise (intensity 1, 2)
"""

from __future__ import annotations

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Basic 3D Modifications (Section 3.2 & Table 1)
# ---------------------------------------------------------------------------

def rotate_mesh(
    mesh: trimesh.Trimesh,
    angles_deg: tuple[float, float, float] = (45.0, 45.0, 45.0),
) -> trimesh.Trimesh:
    """Rotate mesh around X, Y, Z axes by given angles in degrees."""
    m = mesh.copy()
    ax, ay, az = [np.deg2rad(a) for a in angles_deg]
    R = trimesh.transformations.euler_matrix(ax, ay, az, axes="sxyz")
    m.apply_transform(R)
    return m


def translate_mesh(
    mesh: trimesh.Trimesh,
    offset: tuple[float, float, float] = (12.5, -7.3, 21.0),
) -> trimesh.Trimesh:
    """Translate mesh by a 3D vector offset."""
    m = mesh.copy()
    m.apply_translation(np.asarray(offset, dtype=np.float64))
    return m


def uniform_scale_mesh(mesh: trimesh.Trimesh, factor: float = 3.0) -> trimesh.Trimesh:
    """Uniformly scale mesh by a positive scalar factor."""
    if factor <= 0:
        raise ValueError("Scale factor must be > 0")
    m = mesh.copy()
    m.apply_scale(float(factor))
    return m


def rotate_and_scale_mesh(
    mesh: trimesh.Trimesh,
    angles_deg: tuple[float, float, float] = (45.0, 90.0, 135.0),
    factor: float = 0.1,
) -> trimesh.Trimesh:
    """Apply both rotation and uniform scaling."""
    return uniform_scale_mesh(rotate_mesh(mesh, angles_deg), factor)


def deform_scale_mesh(
    mesh: trimesh.Trimesh,
    factors: tuple[float, float, float] = (1.0, 1.2, 1.0),
) -> trimesh.Trimesh:
    """Apply non-uniform scaling (deform) along X, Y, Z axes."""
    m = mesh.copy()
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[1, 1], T[2, 2] = factors
    m.apply_transform(T)
    return m


def perturb_center(
    center: tuple[float, float, float],
    max_radius: float,
    fraction: float = 0.01,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Perturb model center by a randomized scalar up to `fraction` (Section 2.1)."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=3)
    norm = np.linalg.norm(direction)
    if norm > 1e-12:
        direction /= norm
    delta = direction * (fraction * max_radius)
    c = np.asarray(center, dtype=np.float64) + delta
    return (float(c[0]), float(c[1]), float(c[2]))


# ---------------------------------------------------------------------------
# All 8 Malicious Tampering Attacks (Figure 5 & Table 5)
# ---------------------------------------------------------------------------

def _mesh_extent_scale(mesh: trimesh.Trimesh) -> float:
    diag = float(np.linalg.norm(mesh.extents))
    return diag if diag > 1e-9 else 1.0


def attack_bevel(
    mesh: trimesh.Trimesh,
    width_mm: float = 2.0,
    angle_threshold_deg: float = 35.0,
) -> trimesh.Trimesh:
    """(a) Bevel sharp edges creating fine-grained beveled segments.

    Identifies vertices sitting on sharp edges (dihedral angle >= threshold),
    pulls them slightly inward along their averaged outward normal, and refines
    adjacent triangles so edge angles shift slightly proportional to width_mm.
    """
    m = mesh.copy()
    if len(m.faces) == 0:
        return m

    scale = _mesh_extent_scale(m)
    # Map mm bevel width gracefully to mesh coordinate size
    rel_width = min(0.08, (float(width_mm) / 100.0) * (1.0 if scale < 20.0 else scale / 100.0))
    if scale >= 20.0:
        bevel_dist = min(float(width_mm), 0.06 * scale)
    else:
        bevel_dist = min(float(width_mm) * 0.008 * scale, 0.06 * scale)

    # Identify sharp edges from face adjacency angles
    adj_edges = m.face_adjacency_edges
    adj_angles = m.face_adjacency_angles
    sharp_mask = adj_angles >= np.deg2rad(angle_threshold_deg)

    if not np.any(sharp_mask):
        # Fallback: bevel edges of subdivided mesh slightly
        m = m.subdivide()
        return m

    sharp_verts = np.unique(adj_edges[sharp_mask].ravel())

    # Subdivide once so bevel creates new small chamfer faces without collapsing interior
    v_orig_count = len(m.vertices)
    m_sub = m.subdivide()
    verts = np.asarray(m_sub.vertices, dtype=np.float64).copy()
    v_normals = np.asarray(m_sub.vertex_normals, dtype=np.float64)

    # Only displace the original sharp-edge corner vertices inward
    sharp_valid = sharp_verts[sharp_verts < v_orig_count]
    verts[sharp_valid] -= bevel_dist * v_normals[sharp_valid]
    m_sub.vertices = verts
    m_sub.fix_normals()
    return m_sub


def attack_spike(
    mesh: trimesh.Trimesh,
    num_spikes: int = 1,
    spike_factor: float = 3.0,
    seed: int = 42,
) -> trimesh.Trimesh:
    """(b) Drag 1, 2, or 3 vertices far outside the mesh to form sharp spikes."""
    m = mesh.copy()
    verts = np.asarray(m.vertices, dtype=np.float64).copy()
    if len(verts) == 0:
        return m

    rng = np.random.default_rng(seed)
    center = m.centroid
    scale = _mesh_extent_scale(m)
    k = max(1, min(int(num_spikes), len(verts)))
    chosen = rng.choice(len(verts), size=k, replace=False)

    for idx in chosen:
        direction = verts[idx] - center
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            direction = rng.normal(size=3)
            norm = np.linalg.norm(direction)
        direction /= max(norm, 1e-12)
        verts[idx] = verts[idx] + direction * (spike_factor * scale)

    m.vertices = verts
    m.fix_normals()
    return m


def attack_air_bubbles(
    mesh: trimesh.Trimesh,
    num_bubbles: int = 1,
    radius_ratio: float = 0.08,
    seed: int = 42,
) -> trimesh.Trimesh:
    """(c) Insert 1, 2, or 3 small internal spheres (air-bubbles) and merge."""
    m = mesh.copy()
    rng = np.random.default_rng(seed)
    center = m.centroid
    extents = np.asarray(m.extents, dtype=np.float64)
    min_half = max(float(np.min(extents)) * 0.5, 1e-3)
    bubble_r = max(min_half * radius_ratio * 2.0, 1e-3)

    parts = [m]
    for _ in range(max(1, int(num_bubbles))):
        offset = rng.uniform(-0.35, 0.35, size=3) * extents
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=bubble_r)
        sphere.apply_translation(center + offset)
        # Invert bubble normals to represent internal void / cavity
        sphere.invert()
        parts.append(sphere)

    return trimesh.util.concatenate(parts)


def attack_subdivide(mesh: trimesh.Trimesh, iterations: int = 1) -> trimesh.Trimesh:
    """(d) Subdivide mesh faces in 1, 2, or 3 flat-preserving midpoint steps."""
    m = mesh.copy()
    iters = max(1, min(int(iterations), 3))
    for _ in range(iters):
        # Guard against memory blowup on very large meshes
        if len(m.faces) > 250000:
            break
        m = m.subdivide()
    return m


def attack_rounding(
    mesh: trimesh.Trimesh,
    radius_mm: float = 40.0,
    segments: int = 2,
) -> trimesh.Trimesh:
    """(e) Round/fillet edges into smooth curved multi-segment transitions.

    Subdivides and applies Taubin/Laplacian smoothing weighted by radius_mm
    (matching Table 5's 40mm, 80mm, 120mm, 160mm rounding levels).
    """
    m = mesh.copy()
    if len(m.faces) == 0:
        return m

    for _ in range(max(1, min(int(segments), 2))):
        if len(m.faces) < 80000:
            m = m.subdivide()

    # Scale smoothing strength smoothly across 40, 80, 120, 160mm
    iters = int(np.clip(round(radius_mm / 12.0), 2, 18))
    lamb = float(np.clip(0.25 + (radius_mm / 400.0), 0.25, 0.6))
    try:
        trimesh.smoothing.filter_taubin(m, lamb=lamb, nu=-lamb * 0.92, iterations=iters)
    except Exception:
        trimesh.smoothing.filter_laplacian(m, lamb=lamb, iterations=iters)
    m.fix_normals()
    return m


def attack_satellite(
    mesh: trimesh.Trimesh,
    num_satellites: int = 1,
    distance_factor: float = 3.0,
    radius_ratio: float = 0.12,
    seed: int = 42,
) -> trimesh.Trimesh:
    """(f) Add 1 or 2 unconnected distant surrounding icospheres."""
    m = mesh.copy()
    rng = np.random.default_rng(seed)
    center = m.centroid
    scale = _mesh_extent_scale(m)
    sat_r = max(scale * radius_ratio, 1e-3)

    parts = [m]
    for i in range(max(1, int(num_satellites))):
        direction = np.array([1.0, 0.35 * (i + 1), -0.25 * (i + 1)], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        if i >= 2:
            direction = rng.normal(size=3)
            direction /= max(np.linalg.norm(direction), 1e-12)
        sat_center = center + direction * (distance_factor * scale * (1.0 + 0.3 * i))
        sat = trimesh.creation.icosphere(subdivisions=2, radius=sat_r)
        sat.apply_translation(sat_center)
        parts.append(sat)

    return trimesh.util.concatenate(parts)


def attack_merged_faces(
    mesh: trimesh.Trimesh,
    iterations: int = 1,
    seed: int = 42,
) -> trimesh.Trimesh:
    """(g) Randomly merge & re-triangulate coplanar faces without altering shape.

    Mirrors Figure 3 & Figure 5(g): restructures flat regions with completely
    different triangle layouts/diagonals while preserving exact perceived geometry
    and normals.
    """
    m = mesh.copy()
    rng = np.random.default_rng(seed)

    for step in range(max(1, int(iterations))):
        verts = np.asarray(m.vertices, dtype=np.float64).copy()
        faces = np.asarray(m.faces, dtype=np.int64).copy()
        normals = np.asarray(m.face_normals, dtype=np.float64)

        if len(faces) == 0:
            break

        # Find adjacent coplanar face pairs (normal dot product > 0.9999)
        adj = m.face_adjacency
        adj_edges = m.face_adjacency_edges
        if len(adj) == 0:
            break

        dots = np.einsum("ij,ij->i", normals[adj[:, 0]], normals[adj[:, 1]])
        coplanar_idx = np.nonzero(dots > 0.9995)[0]
        if len(coplanar_idx) == 0:
            # First subdivide so coplanar triangles exist on flat regions (like a cube)
            if len(faces) < 50000:
                m = m.subdivide()
            continue

        # Flip shared diagonals on a random subset of coplanar quads
        rng.shuffle(coplanar_idx)
        n_flip = max(1, int(len(coplanar_idx) * 0.45))
        used_faces: set[int] = set()
        new_faces = faces.copy()
        extra_tris: list[np.ndarray] = []

        for idx in coplanar_idx[:n_flip * 2]:
            f0, f1 = int(adj[idx, 0]), int(adj[idx, 1])
            if f0 in used_faces or f1 in used_faces:
                continue
            e0, e1 = int(adj_edges[idx, 0]), int(adj_edges[idx, 1])
            t0 = faces[f0]
            t1 = faces[f1]
            opp0 = [int(v) for v in t0 if v != e0 and v != e1]
            opp1 = [int(v) for v in t1 if v != e0 and v != e1]
            if len(opp0) != 1 or len(opp1) != 1:
                continue
            a, b = opp0[0], opp1[0]
            if a == b:
                continue

            # Replace quad (f0, f1) with flipped diagonal (a, b) or centroid fan split
            if step % 2 == 0:
                new_t0 = np.array([a, b, e0], dtype=np.int64)
                new_t1 = np.array([b, a, e1], dtype=np.int64)
                # Ensure consistent winding with original face normal
                orig_n = normals[f0]
                if np.dot(np.cross(verts[new_t0[1]] - verts[new_t0[0]], verts[new_t0[2]] - verts[new_t0[0]]), orig_n) < 0:
                    new_t0 = new_t0[[0, 2, 1]]
                if np.dot(np.cross(verts[new_t1[1]] - verts[new_t1[0]], verts[new_t1[2]] - verts[new_t1[0]]), orig_n) < 0:
                    new_t1 = new_t1[[0, 2, 1]]
                new_faces[f0] = new_t0
                new_faces[f1] = new_t1
                used_faces.add(f0)
                used_faces.add(f1)
            else:
                # Unequal random split on coplanar quad centroid (exact Figure 3 demo!)
                c_pt = (verts[e0] + verts[e1] + verts[a] + verts[b]) * 0.25
                c_idx = len(verts)
                verts = np.vstack([verts, c_pt[None, :]])
                orig_n = normals[f0]
                quad_tris = [
                    np.array([c_idx, e0, a], dtype=np.int64),
                    np.array([c_idx, a, e1], dtype=np.int64),
                    np.array([c_idx, e1, b], dtype=np.int64),
                    np.array([c_idx, b, e0], dtype=np.int64),
                ]
                fixed = []
                for qt in quad_tris:
                    if np.dot(np.cross(verts[qt[1]] - verts[qt[0]], verts[qt[2]] - verts[qt[0]]), orig_n) < 0:
                        qt = qt[[0, 2, 1]]
                    fixed.append(qt)
                new_faces[f0] = fixed[0]
                new_faces[f1] = fixed[1]
                extra_tris.extend(fixed[2:])
                used_faces.add(f0)
                used_faces.add(f1)
                if len(used_faces) >= n_flip * 2:
                    break

        if extra_tris:
            new_faces = np.vstack([new_faces, np.vstack(extra_tris)])

        m = trimesh.Trimesh(vertices=verts, faces=new_faces, process=True)

    return m


def attack_noise(
    mesh: trimesh.Trimesh,
    intensity: int = 1,
    seed: int = 42,
) -> trimesh.Trimesh:
    """(h) Apply random vertex displacement noise (intensity 1 or 2)."""
    m = mesh.copy()
    # Subdivide very low-poly meshes so surface displacement matches Fig 5(h)
    if len(m.vertices) < 50:
        m = m.subdivide().subdivide()

    verts = np.asarray(m.vertices, dtype=np.float64).copy()
    scale = _mesh_extent_scale(m)
    rng = np.random.default_rng(seed)
    sigma = 0.012 * scale * float(max(1, intensity))
    displacement = rng.normal(loc=0.0, scale=sigma, size=verts.shape)
    m.vertices = verts + displacement
    m.fix_normals()
    return m


# ---------------------------------------------------------------------------
# Unified Dispatcher for CLI / Dashboard / Benchmarks
# ---------------------------------------------------------------------------

TAMPER_REGISTRY: dict[str, dict] = {
    "bevel": {"fn": attack_bevel, "param": "width_mm", "default": 2.0, "description": "(a) Bevel sharp edges (mm)"},
    "spike": {"fn": attack_spike, "param": "num_spikes", "default": 1, "description": "(b) Drag vertex spike(s) far outside"},
    "air_bubbles": {"fn": attack_air_bubbles, "param": "num_bubbles", "default": 1, "description": "(c) Insert internal air-bubble sphere(s)"},
    "subdivide": {"fn": attack_subdivide, "param": "iterations", "default": 1, "description": "(d) Flat-preserving midpoint subdivision"},
    "rounding": {"fn": attack_rounding, "param": "radius_mm", "default": 80.0, "description": "(e) Round/fillet edges (mm)"},
    "satellite": {"fn": attack_satellite, "param": "num_satellites", "default": 1, "description": "(f) Add unconnected distant icosphere(s)"},
    "merged_faces": {"fn": attack_merged_faces, "param": "iterations", "default": 1, "description": "(g) Randomly merge/re-triangulate coplanar faces"},
    "noise": {"fn": attack_noise, "param": "intensity", "default": 1, "description": "(h) Random vertex displacement noise"},
    "rotate": {"fn": rotate_mesh, "param": "angles_deg", "default": (45.0, 45.0, 45.0), "description": "Basic: 3D Rotation"},
    "translate": {"fn": translate_mesh, "param": "offset", "default": (12.5, -7.3, 21.0), "description": "Basic: 3D Translation"},
    "scale": {"fn": uniform_scale_mesh, "param": "factor", "default": 3.0, "description": "Basic: Uniform Scaling"},
    "deform": {"fn": deform_scale_mesh, "param": "factors", "default": (1.0, 1.2, 1.0), "description": "Basic: Non-uniform Deform Scaling"},
}


def apply_tamper(
    mesh: trimesh.Trimesh,
    attack_name: str,
    level: float | int | tuple | None = None,
    seed: int = 42,
) -> trimesh.Trimesh:
    """Apply a named tampering attack or basic modification to a mesh."""
    key = attack_name.lower().strip()
    if key not in TAMPER_REGISTRY:
        raise ValueError(f"Unknown attack '{attack_name}'. Available: {sorted(TAMPER_REGISTRY)}")
    entry = TAMPER_REGISTRY[key]
    fn = entry["fn"]
    param = entry["param"]
    val = entry["default"] if level is None else level
    kwargs = {param: val}
    if key in {"spike", "air_bubbles", "satellite", "merged_faces", "noise"}:
        kwargs["seed"] = seed
    return fn(mesh, **kwargs)
