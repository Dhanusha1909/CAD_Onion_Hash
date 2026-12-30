"""Publication-quality visualizations reproducing Figures 2, 4, 5, 6, 7, 8 & Tables 4–5."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .config import OnionHashConfig
from .core import OnionHashResult, compute_onion_hash
from .tampering import apply_tamper


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_onion_layers(
    mesh: trimesh.Trimesh,
    oh_result: OnionHashResult | None = None,
    output_path: str | Path = "results/fig4_onion_layers.png",
    title: str = "Onion-Hash Spherical Slicing & Dome-Point Projection",
) -> Path:
    """Reproduce Figures 2 & 4: 3D onion slices, orange intersections, blue dome points & clusters."""
    res = oh_result if (oh_result and oh_result.layers) else compute_onion_hash(mesh, include_layers=True)
    out = _ensure_parent(output_path)

    fig = plt.figure(figsize=(14, 4.6), dpi=150)

    # Panel 1: 3D mesh + outer bounding sphere + center
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if len(faces) > 1500:
        idx = np.linspace(0, len(faces) - 1, 1500, dtype=int)
        tris = verts[faces[idx]]
    else:
        tris = verts[faces]
    poly = Poly3DCollection(tris, alpha=0.22, facecolor="#7a8fa6", edgecolor="#334155", linewidth=0.2)
    ax1.add_collection3d(poly)

    c = np.asarray(res.center)
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)
    sx = c[0] + res.max_radius * np.outer(np.cos(u), np.sin(v))
    sy = c[1] + res.max_radius * np.outer(np.sin(u), np.sin(v))
    sz = c[2] + res.max_radius * np.outer(np.ones_like(u), np.cos(v))
    ax1.plot_wireframe(sx, sy, sz, color="#2563eb", alpha=0.14, linewidth=0.4)
    ax1.scatter([c[0]], [c[1]], [c[2]], color="#dc2626", s=50, label="Robust Center")
    ax1.set_xlim(c[0] - res.max_radius, c[0] + res.max_radius)
    ax1.set_ylim(c[1] - res.max_radius, c[1] + res.max_radius)
    ax1.set_zlim(c[2] - res.max_radius, c[2] + res.max_radius)
    ax1.set_title("(a) Sub-Mesh Sphere", fontsize=10, fontweight="bold")
    ax1.set_axis_off()

    # Panel 2: Dome-points (blue) + Intersection points (orange) + kept clusters (green)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    all_int = [ld.intersection_points for ld in res.layers if len(ld.intersection_points) > 0]
    all_dome = [ld.dome_points for ld in res.layers if len(ld.dome_points) > 0]
    all_cc = [ld.cluster_centers for ld in res.layers if len(ld.cluster_centers) > 0]

    if all_int:
        pts = np.vstack(all_int)
        if len(pts) > 800:
            pts = pts[np.linspace(0, len(pts) - 1, 800, dtype=int)]
        ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=4, c="#f97316", alpha=0.6, label="Intersections")
    if all_dome:
        pts = np.vstack(all_dome)
        if len(pts) > 800:
            pts = pts[np.linspace(0, len(pts) - 1, 800, dtype=int)]
        ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=5, c="#2563eb", alpha=0.45, label="Dome-Points")
    if all_cc:
        pts = np.vstack(all_cc)
        ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=26, c="#16a34a", marker="^", label="Clusters")

    ax2.set_xlim(c[0] - res.max_radius, c[0] + res.max_radius)
    ax2.set_ylim(c[1] - res.max_radius, c[1] + res.max_radius)
    ax2.set_zlim(c[2] - res.max_radius, c[2] + res.max_radius)
    ax2.set_title("(b) Onion Layers & Clusters", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7, frameon=True)
    ax2.set_axis_off()

    # Panel 3: Angle & Distance Hash Slice Profile
    ax3 = fig.add_subplot(1, 3, 3)
    xs = np.arange(1, len(res.angle_hash) + 1)
    ax3.plot(xs, res.angle_hash, marker="o", color="#2563eb", linewidth=2, label="Angle Hash (OH-A)")
    ax3.plot(xs, res.distance_hash, marker="s", color="#f97316", linewidth=2, label="Distance Hash (OH-D)")
    ax3.set_xlabel("Onion Layer Slice Index (i)")
    ax3.set_ylabel("uint16 Hash Value [0, 65535]")
    ax3.set_ylim(-1500, 67500)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8)
    ax3.set_title(f"(c) Fingerprint ({res.byte_size} bytes)", fontsize=10, fontweight="bold")

    fig.suptitle(f"{title}\nHex: {res.angle_hex}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_tampering_gallery(
    mesh: trimesh.Trimesh,
    output_path: str | Path = "results/fig5_tampering_gallery.png",
) -> Path:
    """Reproduce Figure 5: Original + all 8 tampering attacks visual gallery."""
    out = _ensure_parent(output_path)
    cfg = OnionHashConfig.tampering_preset()
    base_oh = compute_onion_hash(mesh, cfg)

    specs = [
        ("Original", None, None),
        ("(a) Bevel (5mm)", "bevel", 5.0),
        ("(b) Spike (1)", "spike", 1),
        ("(c) Air-Bubbles (2)", "air_bubbles", 2),
        ("(d) Subdivide (1)", "subdivide", 1),
        ("(e) Rounding (80mm)", "rounding", 80.0),
        ("(f) Satellite (1)", "satellite", 1),
        ("(g) Merged Faces (2)", "merged_faces", 2),
        ("(h) Noise (1)", "noise", 1),
    ]

    fig = plt.figure(figsize=(12, 10), dpi=130)
    for idx, (label, atk, lvl) in enumerate(specs, start=1):
        ax = fig.add_subplot(3, 3, idx, projection="3d")
        m = mesh if atk is None else apply_tamper(mesh, atk, lvl)
        oh = base_oh if atk is None else compute_onion_hash(m, cfg)
        from .similarity import compare_hashes

        sim = 1.0 if atk is None else compare_hashes(base_oh, oh).oh_ld
        verts = np.asarray(m.vertices)
        faces = np.asarray(m.faces)
        if len(faces) > 1200:
            tris = verts[faces[np.linspace(0, len(faces) - 1, 1200, dtype=int)]]
        else:
            tris = verts[faces]
        color = "#60a5fa" if atk is None else "#94a3b8"
        ax.add_collection3d(Poly3DCollection(tris, alpha=0.55, facecolor=color, edgecolor="#1e293b", linewidth=0.15))
        b = m.bounds
        span = max(float(np.max(b[1] - b[0])) * 0.55, 1e-3)
        ctr = m.centroid
        ax.set_xlim(ctr[0] - span, ctr[0] + span)
        ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span)
        ax.set_title(f"{label}\nOH-LD: {sim*100:.1f}%", fontsize=9, fontweight="bold")
        ax.set_axis_off()

    fig.suptitle("Onion-Hash Tampering Attacks Gallery (Figure 5 Reproduction)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_retrieval_benchmark(
    metrics_df: pd.DataFrame,
    output_path: str | Path = "results/fig7_retrieval_benchmark.png",
) -> Path:
    """Reproduce Figure 7: Grouped bar chart for NN, FT, ST with dotted max lines."""
    out = _ensure_parent(output_path)
    methods = metrics_df["Method"].tolist()
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    b1 = ax.bar(x - width, metrics_df["NN"], width, label="NN", color="#1d4ed8")
    b2 = ax.bar(x, metrics_df["FT"], width, label="FT", color="#60a5fa")
    b3 = ax.bar(x + width, metrics_df["ST"], width, label="ST", color="#94a3b8")

    # Dotted horizontal reference lines marking highest score for each metric
    ax.axhline(float(metrics_df["NN"].max()), color="#1d4ed8", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axhline(float(metrics_df["FT"].max()), color="#60a5fa", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axhline(float(metrics_df["ST"].max()), color="#64748b", linestyle=":", linewidth=1.2, alpha=0.7)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=6.5, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Precision Score")
    ax.set_title("3D Shape Retrieval Benchmark: NN, FT, ST (Figure 7 Reproduction)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", ncol=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_distance_matrix(
    sim_matrix: np.ndarray,
    labels: list[str],
    tau: float = 0.8,
    output_path: str | Path = "results/fig8_distance_matrix.png",
) -> Path:
    """Reproduce Figure 8: Red = exact match, Orange = tau > 0.8, White = lower."""
    out = _ensure_parent(output_path)

    # Discretize matrix: 0 = below tau (white), 1 = similar > tau (orange), 2 = exact (red)
    cat_mat = np.zeros_like(sim_matrix, dtype=np.int32)
    cat_mat[sim_matrix > tau] = 1
    cat_mat[sim_matrix >= 1.0 - 1e-9] = 2

    cmap = ListedColormap(["#ffffff", "#f59e0b", "#dc2626"])
    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=150)
    ax.imshow(cat_mat, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

    # Category tick boundaries
    tick_pos: list[float] = []
    tick_lab: list[str] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            mid = 0.5 * (start + i - 1)
            tick_pos.append(mid)
            tick_lab.append(labels[start])
            ax.axhline(i - 0.5, color="#e2e8f0", linewidth=0.3)
            ax.axvline(i - 0.5, color="#e2e8f0", linewidth=0.3)
            start = i

    if len(tick_lab) <= 30:
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_lab, rotation=90, fontsize=6.5)
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_lab, fontsize=6.5)

    ax.set_title(
        f"OH-LD Similarity Matrix (Figure 8 Reproduction)\n"
        f"Red = Exact Match | Orange = Similar (τ > {tau}) | White = Lower",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_tampering_comparison(
    table5_df: pd.DataFrame,
    output_path: str | Path = "results/table5_tampering_comparison.png",
) -> Path:
    """Bar chart comparing OH-LD vs GDM, R-BiHDM, SI-HKS averaged per attack family."""
    out = _ensure_parent(output_path)
    methods = [c for c in ["OH-LD", "GDM", "R-BiHDM", "SI-HKS"] if c in table5_df.columns]
    grouped = table5_df.groupby("A", sort=False)[methods].mean()

    colors = {"OH-LD": "#1d4ed8", "GDM": "#f59e0b", "R-BiHDM": "#10b981", "SI-HKS": "#ef4444"}
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    x = np.arange(len(grouped.index))
    w = 0.8 / max(1, len(methods))

    for i, m in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2.0) * w
        ax.bar(x + offset, grouped[m].values, w, label=m, color=colors.get(m, "#64748b"))

    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index.tolist(), fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean Similarity Score")
    ax.set_title("Tampering Robustness: OH-LD vs Baseline Methods (Table 5)", fontsize=11, fontweight="bold")
    ax.legend(ncol=len(methods), loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_heatmap(
    table4_df: pd.DataFrame,
    output_path: str | Path = "results/table4_ablation_heatmap.png",
) -> Path:
    """Heatmap visualizing Table 4 similar-model counts across N and (R, W)."""
    out = _ensure_parent(output_path)
    pivot = table4_df.pivot_table(index="N", columns=["R", "W"], values="Sim.", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    im = ax.imshow(pivot.values, cmap="YlGnBu_r", aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"R={r}\nW={w}" for r, w in pivot.columns], fontsize=8)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"N={n}" for n in pivot.index], fontsize=9, fontweight="bold")

    vmin = float(np.nanmin(pivot.values))
    vmax = float(np.nanmax(pivot.values))
    mid = vmin + 0.45 * (vmax - vmin)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                tcolor = "#ffffff" if val < mid else "#0f172a"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=tcolor, fontsize=8.5, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Similar Models Count (τ > 0.8)")
    ax.set_title("Table 4 Parameter Ablation (Lower = Higher Distinctiveness)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
