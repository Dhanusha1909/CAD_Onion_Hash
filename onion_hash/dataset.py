"""Dataset generator (all 27 FabWave classes from Table 2) & external dataset loaders.

Provides:
1. Primitive benchmark shapes: Cube ('C'), Plane, Torus (for exact paper checks).
2. Reference industrial models: M0..M5 (including high-poly M4 option for Table 6).
3. Procedural synthetic FabWave-27 CAD dataset generator covering EVERY class in
   Table 2 of Prummer et al. (2024):
   Bearings, Bolts, Boxes, Brackets, Bushing, Collars, Collets, Damping, Eyebolts,
   Gasket, Grommets, Mach. Key, Nuts, Nuts Flat, O-Rings, Pipe fits, Pipe Joints,
   Pipes, Rollers, Screws, Heads, Sockets, Hex, Shafts, Keys, Thumbs, Washers.
4. External directory loader so real FabWave or ShapeNet STL/OBJ/PLY folders plug
   straight into every benchmark without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

# Exact 27 FabWave categories from Table 2 of the paper
FABWAVE_27_CLASSES: list[str] = [
    "Bearings",
    "Bolts",
    "Boxes",
    "Brackets",
    "Bushing",
    "Collars",
    "Collets",
    "Damping",
    "Eyebolts",
    "Gasket",
    "Grommets",
    "Mach. Key",
    "Nuts",
    "Nuts Flat",
    "O-Rings",
    "Pipe fits",
    "Pipe Joints",
    "Pipes",
    "Rollers",
    "Screws",
    "Heads",
    "Sockets",
    "Hex",
    "Shafts",
    "Keys",
    "Thumbs",
    "Washers",
]

SUPPORTED_EXTENSIONS = {".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf"}


@dataclass
class DatasetItem:
    """One labeled 3D model entry in an evaluation dataset."""

    item_id: str
    category: str
    path: Path | None
    mesh: trimesh.Trimesh | None = None

    def get_mesh(self) -> trimesh.Trimesh:
        if self.mesh is not None:
            return self.mesh.copy()
        if self.path is None:
            raise ValueError(f"DatasetItem {self.item_id} has neither mesh nor path")
        loaded = trimesh.load(str(self.path), force="mesh", process=True)
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
            return trimesh.util.concatenate(geoms)
        return loaded


# ---------------------------------------------------------------------------
# Primitive & Paper Reference Models (C, Plane, Torus, M0..M5)
# ---------------------------------------------------------------------------

def make_cube(size: float = 100.0) -> trimesh.Trimesh:
    """Primitive cube ('C' in Table 5): exact 90-degree angle hash = 46340."""
    return trimesh.creation.box(extents=[size, size, size])


def make_plane(width: float = 100.0, thickness: float = 1e-2) -> trimesh.Trimesh:
    """Thin planar slab approximating a plane surface (opposite normals -> 65535)."""
    return trimesh.creation.box(extents=[width, width, thickness])


def make_torus(major_radius: float = 30.0, minor_radius: float = 10.0, sections: int = 32) -> trimesh.Trimesh:
    """Torus with central hole (inner spheres return slice value 0, Sec 2.5)."""
    return trimesh.creation.torus(
        major_radius=major_radius,
        minor_radius=minor_radius,
        major_sections=sections,
        minor_sections=max(16, sections // 2),
    )


def _hollow_cylinder(r_outer: float, r_inner: float, height: float, sections: int = 24) -> trimesh.Trimesh:
    """Build a watertight hollow cylinder (annular ring/tube) via polygon extrusion."""
    theta = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    outer = np.column_stack([r_outer * np.cos(theta), r_outer * np.sin(theta)])
    inner = np.column_stack([r_inner * np.cos(theta), r_inner * np.sin(theta)])
    # Build side quads + caps manually so no shapely/mapbox_earcut dependency is required!
    verts = []
    faces = []
    n = sections
    hz = height * 0.5

    # Ring 0: outer bottom, Ring 1: outer top, Ring 2: inner bottom, Ring 3: inner top
    for i in range(n):
        verts.append([outer[i, 0], outer[i, 1], -hz])
    for i in range(n):
        verts.append([outer[i, 0], outer[i, 1], hz])
    for i in range(n):
        verts.append([inner[i, 0], inner[i, 1], -hz])
    for i in range(n):
        verts.append([inner[i, 0], inner[i, 1], hz])

    for i in range(n):
        j = (i + 1) % n
        ob0, ob1 = i, j
        ot0, ot1 = n + i, n + j
        ib0, ib1 = 2 * n + i, 2 * n + j
        it0, it1 = 3 * n + i, 3 * n + j
        # Outer wall
        faces.append([ob0, ob1, ot1])
        faces.append([ob0, ot1, ot0])
        # Inner wall (inward facing)
        faces.append([ib0, it1, ib1])
        faces.append([ib0, it0, it1])
        # Top cap
        faces.append([ot0, ot1, it1])
        faces.append([ot0, it1, it0])
        # Bottom cap
        faces.append([ob0, ib1, ob1])
        faces.append([ob0, ib0, ib1])

    m = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=True)
    m.fix_normals()
    return m


def _hex_prism(radius: float, height: float) -> trimesh.Trimesh:
    return trimesh.creation.cylinder(radius=radius, height=height, sections=6)


def _l_bracket(length: float, width: float, height: float, thickness: float) -> trimesh.Trimesh:
    b1 = trimesh.creation.box(extents=[length, width, thickness])
    b1.apply_translation([length * 0.5, 0, thickness * 0.5])
    b2 = trimesh.creation.box(extents=[thickness, width, height])
    b2.apply_translation([thickness * 0.5, 0, height * 0.5])
    return trimesh.util.concatenate([b1, b2])


def _make_class_mesh(category: str, rng: np.random.Generator) -> trimesh.Trimesh:
    """Procedural geometric generator producing distinct industrial CAD parts per class."""
    jitter = lambda lo, hi: float(rng.uniform(lo, hi))

    if category == "Bearings":
        r_o = jitter(18, 28)
        r_i = r_o * jitter(0.45, 0.6)
        h = r_o * jitter(0.45, 0.7)
        outer = _hollow_cylinder(r_o, r_o * 0.84, h, sections=28)
        inner = _hollow_cylinder(r_i * 1.18, r_i, h, sections=28)
        balls = []
        n_balls = int(rng.integers(6, 10))
        mid_r = 0.5 * (r_o * 0.84 + r_i * 1.18)
        br = min(h * 0.38, (r_o * 0.84 - r_i * 1.18) * 0.45)
        for k in range(n_balls):
            ang = 2 * np.pi * k / n_balls
            b = trimesh.creation.icosphere(subdivisions=1, radius=max(br, 1.0))
            b.apply_translation([mid_r * np.cos(ang), mid_r * np.sin(ang), 0])
            balls.append(b)
        return trimesh.util.concatenate([outer, inner] + balls)

    if category == "Bolts":
        head = _hex_prism(jitter(7, 11), jitter(5, 8))
        head.apply_translation([0, 0, jitter(14, 22)])
        shank = trimesh.creation.cylinder(radius=jitter(3.5, 5.5), height=jitter(26, 40), sections=18)
        return trimesh.util.concatenate([head, shank])

    if category == "Boxes":
        return trimesh.creation.box(extents=[jitter(12, 45), jitter(12, 45), jitter(10, 40)])

    if category == "Brackets":
        return _l_bracket(jitter(20, 40), jitter(10, 22), jitter(18, 36), jitter(3, 6))

    if category == "Bushing":
        r_o = jitter(12, 20)
        return _hollow_cylinder(r_o, r_o * jitter(0.55, 0.72), jitter(18, 35), sections=24)

    if category == "Collars":
        r_o = jitter(14, 22)
        h = jitter(8, 14)
        ring = _hollow_cylinder(r_o, r_o * 0.65, h, sections=24)
        tab = trimesh.creation.box(extents=[r_o * 0.5, 4.0, h * 0.8])
        tab.apply_translation([r_o * 0.9, 0, 0])
        return trimesh.util.concatenate([ring, tab])

    if category == "Collets":
        r_top = jitter(8, 14)
        cone = trimesh.creation.cone(radius=r_top, height=jitter(18, 28), sections=20)
        base = trimesh.creation.cylinder(radius=r_top * 0.75, height=jitter(8, 14), sections=20)
        base.apply_translation([0, 0, -8])
        return trimesh.util.concatenate([cone, base])

    if category == "Damping":
        parts = []
        r = jitter(8, 14)
        for z in np.linspace(-15, 15, 4):
            disc = trimesh.creation.cylinder(radius=r, height=4.0, sections=20)
            disc.apply_translation([0, 0, z])
            parts.append(disc)
        rod = trimesh.creation.cylinder(radius=r * 0.35, height=36, sections=16)
        parts.append(rod)
        return trimesh.util.concatenate(parts)

    if category == "Eyebolts":
        ring = trimesh.creation.torus(major_radius=jitter(10, 14), minor_radius=jitter(2.2, 3.4), major_sections=24, minor_sections=12)
        ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        ring.apply_translation([0, 0, 14])
        shank = trimesh.creation.cylinder(radius=jitter(3, 4.5), height=20, sections=16)
        return trimesh.util.concatenate([ring, shank])

    if category == "Gasket":
        r_o = jitter(18, 28)
        return _hollow_cylinder(r_o, r_o * jitter(0.65, 0.8), jitter(1.2, 2.5), sections=28)

    if category == "Grommets":
        return trimesh.creation.torus(major_radius=jitter(10, 16), minor_radius=jitter(3.2, 5.0), major_sections=24, minor_sections=12)

    if category == "Mach. Key":
        return trimesh.creation.box(extents=[jitter(25, 42), jitter(6, 10), jitter(6, 10)])

    if category == "Nuts":
        return _hex_prism(jitter(9, 15), jitter(6, 11))

    if category == "Nuts Flat":
        return _hex_prism(jitter(10, 16), jitter(2.5, 4.5))

    if category == "O-Rings":
        return trimesh.creation.torus(major_radius=jitter(14, 24), minor_radius=jitter(1.5, 2.8), major_sections=28, minor_sections=12)

    if category == "Pipe fits":
        p1 = _hollow_cylinder(jitter(10, 14), jitter(7, 9), jitter(24, 34), sections=20)
        p2 = _hollow_cylinder(jitter(9, 13), jitter(6, 8), jitter(22, 32), sections=20)
        p2.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        return trimesh.util.concatenate([p1, p2])

    if category == "Pipe Joints":
        flange1 = trimesh.creation.cylinder(radius=jitter(15, 22), height=4.0, sections=22)
        flange1.apply_translation([0, 0, -10])
        flange2 = trimesh.creation.cylinder(radius=jitter(15, 22), height=4.0, sections=22)
        flange2.apply_translation([0, 0, 10])
        pipe = _hollow_cylinder(jitter(9, 13), jitter(6, 8), 24, sections=22)
        return trimesh.util.concatenate([flange1, flange2, pipe])

    if category == "Pipes":
        r_o = jitter(8, 15)
        return _hollow_cylinder(r_o, r_o * jitter(0.72, 0.85), jitter(38, 60), sections=24)

    if category == "Rollers":
        return trimesh.creation.cylinder(radius=jitter(8, 15), height=jitter(16, 30), sections=26)

    if category == "Screws":
        head = trimesh.creation.icosphere(subdivisions=2, radius=jitter(5.5, 8))
        head.apply_scale([1.0, 1.0, 0.55])
        head.apply_translation([0, 0, jitter(12, 18)])
        shaft = trimesh.creation.cylinder(radius=jitter(2.2, 3.8), height=jitter(24, 36), sections=16)
        return trimesh.util.concatenate([head, shaft])

    if category == "Heads":
        cap = trimesh.creation.cylinder(radius=jitter(8, 13), height=jitter(7, 12), sections=20)
        slot = trimesh.creation.box(extents=[jitter(12, 18), 2.5, 3.0])
        slot.apply_translation([0, 0, 4.5])
        return trimesh.util.concatenate([cap, slot])

    if category == "Sockets":
        body = _hollow_cylinder(jitter(9, 14), jitter(5, 8), jitter(20, 32), sections=12)
        base = trimesh.creation.cylinder(radius=jitter(9, 14), height=5.0, sections=12)
        base.apply_translation([0, 0, -12])
        return trimesh.util.concatenate([body, base])

    if category == "Hex":
        return _hex_prism(jitter(5, 10), jitter(28, 46))

    if category == "Shafts":
        s1 = trimesh.creation.cylinder(radius=jitter(4, 7), height=jitter(45, 70), sections=20)
        s2 = trimesh.creation.cylinder(radius=jitter(7, 11), height=jitter(12, 18), sections=20)
        return trimesh.util.concatenate([s1, s2])

    if category == "Keys":
        bar1 = trimesh.creation.box(extents=[jitter(28, 42), jitter(4, 6), jitter(4, 6)])
        bar2 = trimesh.creation.box(extents=[jitter(4, 6), jitter(14, 22), jitter(4, 6)])
        bar2.apply_translation([12, 8, 0])
        return trimesh.util.concatenate([bar1, bar2])

    if category == "Thumbs":
        knob = trimesh.creation.cylinder(radius=jitter(11, 16), height=jitter(5, 8), sections=10)
        knob.apply_translation([0, 0, 10])
        stem = trimesh.creation.cylinder(radius=jitter(3.5, 5), height=20, sections=16)
        return trimesh.util.concatenate([knob, stem])

    if category == "Washers":
        r_o = jitter(12, 22)
        return _hollow_cylinder(r_o, r_o * jitter(0.45, 0.62), jitter(1.5, 3.5), sections=28)

    # Default fallback
    return make_cube(20.0)


def make_reference_models(high_poly_m4: bool = False) -> dict[str, trimesh.Trimesh]:
    """Build reference industrial test models C, Plane, Torus, and M0..M5."""
    rng = np.random.default_rng(123)
    models: dict[str, trimesh.Trimesh] = {
        "C": make_cube(100.0),
        "Plane": make_plane(100.0),
        "Torus": make_torus(30.0, 10.0),
        "M0": _l_bracket(42.0, 18.0, 34.0, 5.5),       # Clipper-like mechanical part
        "M1": _make_class_mesh("Bearings", rng),
        "M2": _make_class_mesh("Pipe Joints", rng),
        "M3": _make_class_mesh("Keys", rng),
        "M5": trimesh.creation.box(extents=[40.0, 40.0, 40.0]),  # Simple boxy industrial part
    }

    # M4: complex industrial bracket/bearing assembly (Table 6 high-poly option)
    m4 = _make_class_mesh("Bearings", np.random.default_rng(42))
    flange = _hollow_cylinder(32.0, 14.0, 8.0, sections=36)
    flange.apply_translation([0, 0, -10])
    m4 = trimesh.util.concatenate([m4, flange])
    if high_poly_m4:
        # Subdivide to approach paper's Table 6 scale (~30k verts / ~60k faces)
        while len(m4.faces) < 55000:
            m4 = m4.subdivide()
    models["M4"] = m4
    return models


def generate_fabwave_synthetic(
    output_dir: str | Path,
    models_per_class: int = 4,
    classes: list[str] | None = None,
    seed: int = 42,
    save_reference: bool = True,
) -> list[DatasetItem]:
    """Generate a synthetic FabWave-27 STL dataset on disk for evaluation & demos."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected_classes = classes or FABWAVE_27_CLASSES
    rng = np.random.default_rng(seed)
    items: list[DatasetItem] = []

    for cat in selected_classes:
        safe_name = cat.replace(" ", "_").replace(".", "")
        cat_dir = out / safe_name
        cat_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(models_per_class):
            mesh = _make_class_mesh(cat, rng)
            file_path = cat_dir / f"{safe_name}_{idx:03d}.stl"
            mesh.export(str(file_path))
            items.append(
                DatasetItem(
                    item_id=f"{safe_name}_{idx:03d}",
                    category=cat,
                    path=file_path,
                    mesh=None,
                )
            )

    if save_reference:
        ref_dir = out / "_reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        refs = make_reference_models(high_poly_m4=False)
        for name, mesh in refs.items():
            mesh.export(str(ref_dir / f"{name}.stl"))

    return items


def load_dataset_from_directory(
    root_dir: str | Path,
    max_per_class: int | None = None,
    max_total: int | None = None,
) -> list[DatasetItem]:
    """Load real FabWave or ShapeNet 3D models structured as <root>/<category>/*.stl."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    items: list[DatasetItem] = []
    # Subdirectories define categories (skip internal _reference dir)
    subdirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if subdirs:
        for d in subdirs:
            files = sorted(
                f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if max_per_class is not None:
                files = files[:max_per_class]
            for f in files:
                items.append(DatasetItem(item_id=f"{d.name}/{f.stem}", category=d.name, path=f))
                if max_total is not None and len(items) >= max_total:
                    return items
    else:
        # Flat directory (e.g., uncategorized ShapeNet collision test folder)
        files = sorted(
            f for f in root.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for f in files:
            items.append(DatasetItem(item_id=f.stem, category="uncategorized", path=f))
            if max_total is not None and len(items) >= max_total:
                return items

    return items
