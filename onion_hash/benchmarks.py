"""Complete benchmark suite reproducing all experiments in Prummer et al. (2024):

- Center tampering test (Section 2.1: 1% randomized scalar on center of mass)
- Table 1: Rotation, uniform scale, rot+scale, deform (1.2 & 3.0), similar count, collisions
- Table 3: Large-scale d x d collision test across all 5 OH similarity variants
- Table 4: Parameter ablation grid over N, R, W
- Table 5: All 8 malicious tampering attacks across intensities (OH-LD vs GDM, R-BiHDM, SI-HKS)
- Table 6: Hash generation time comparison on complex model M4
- Section 3.4 / Figures 7 & 8: Princeton Shape Benchmark (NN with ties, FT, ST) & distance matrix
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import trimesh

from .baselines import (
    BaselineDescriptor,
    compare_baseline_descriptors,
    compute_gdm_descriptor,
    compute_rbihdm_descriptor,
    compute_sihks_descriptor,
)
from .config import OnionHashConfig, SimilarityMethod
from .core import OnionHashResult, compute_onion_hash
from .dataset import DatasetItem, make_reference_models
from .similarity import compare_hashes
from .tampering import (
    attack_air_bubbles,
    attack_bevel,
    attack_merged_faces,
    attack_noise,
    attack_rounding,
    attack_satellite,
    attack_spike,
    attack_subdivide,
    deform_scale_mesh,
    perturb_center,
    rotate_and_scale_mesh,
    rotate_mesh,
    uniform_scale_mesh,
)


def _ensure_mesh(item: DatasetItem | trimesh.Trimesh) -> trimesh.Trimesh:
    return item.get_mesh() if isinstance(item, DatasetItem) else item.copy()


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


# ---------------------------------------------------------------------------
# Section 2.1: Center-of-Mass Perturbation Test
# ---------------------------------------------------------------------------

def run_center_tampering_test(
    items: list[DatasetItem],
    config: OnionHashConfig | None = None,
    fraction: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Perturb each model's center of mass by `fraction` (1%) and report similarity."""
    cfg = config or OnionHashConfig()
    sims_ld: list[float] = []
    sims_l: list[float] = []
    sims_d: list[float] = []

    for idx, item in enumerate(items):
        mesh = item.get_mesh()
        base = compute_onion_hash(mesh, cfg)
        p_center = perturb_center(base.center, base.max_radius, fraction=fraction, seed=seed + idx)
        p_cfg = OnionHashConfig(
            num_slices=cfg.num_slices,
            cluster_radius=cfg.cluster_radius,
            min_weight=cfg.min_weight,
            min_sphere_ratio=cfg.min_sphere_ratio,
            threshold_t=cfg.threshold_t,
            tau=cfg.tau,
            preselect_ratio=cfg.preselect_ratio,
            weight_mode=cfg.weight_mode,
            center_override=p_center,
        )
        tampered = compute_onion_hash(mesh, p_cfg)
        c = compare_hashes(base, tampered)
        sims_ld.append(c.oh_ld)
        sims_l.append(c.oh_l)
        sims_d.append(c.oh_d)

    return {
        "fraction": fraction,
        "num_models": len(items),
        "mean_OH_LD": round(_safe_mean(sims_ld), 4),
        "mean_OH_L": round(_safe_mean(sims_l), 4),
        "mean_OH_D": round(_safe_mean(sims_d), 4),
    }


# ---------------------------------------------------------------------------
# Table 1: Rotation, Scaling, Deform, Similar Count, Collisions
# ---------------------------------------------------------------------------

def run_table1_benchmark(
    items: list[DatasetItem],
    config: OnionHashConfig | None = None,
    include_baselines: bool = True,
    max_models: int | None = None,
) -> pd.DataFrame:
    """Reproduce Table 1 across OH-T, OH-L, OH-D, OH-TD, OH-LD and optional baselines."""
    cfg = config or OnionHashConfig()
    subset = items[:max_models] if max_models else items

    oh_methods = ["OH-T", "OH-L", "OH-D", "OH-TD", "OH-LD"]
    bl_methods = ["GDM", "R-BiHDM", "SI-HKS"] if include_baselines else []
    all_methods = oh_methods + bl_methods

    rows = ["Rotation", "Scale", "Rot. and Scale", "Deform (1.2)", "Deform (3.0)", "Similar", "Collision"]
    accum: dict[str, dict[str, list[float]]] = {
        r: {m: [] for m in all_methods} for r in rows[:5]
    }

    base_oh: list[OnionHashResult] = []
    base_bl: dict[str, list[BaselineDescriptor]] = {m: [] for m in bl_methods}

    for item in subset:
        mesh = item.get_mesh()
        b_oh = compute_onion_hash(mesh, cfg)
        base_oh.append(b_oh)

        mods = {
            "Rotation": rotate_mesh(mesh, (45.0, 90.0, 135.0)),
            "Scale": uniform_scale_mesh(mesh, 3.0),
            "Rot. and Scale": rotate_and_scale_mesh(mesh, (45.0, 45.0, 90.0), 0.1),
            "Deform (1.2)": deform_scale_mesh(mesh, (1.0, 1.2, 1.0)),
            "Deform (3.0)": deform_scale_mesh(mesh, (1.0, 3.0, 1.0)),
        }

        for mod_name, mod_mesh in mods.items():
            m_oh = compute_onion_hash(mod_mesh, cfg)
            comp = compare_hashes(b_oh, m_oh)
            for m in oh_methods:
                accum[mod_name][m].append(comp.score_for(m))

        if include_baselines:
            g_b = compute_gdm_descriptor(mesh, num_eigenvalues=50, max_landmarks=120)
            r_b = compute_rbihdm_descriptor(mesh, num_eigenvalues=15)
            s_b = compute_sihks_descriptor(mesh, num_eigenvalues=60)
            base_bl["GDM"].append(g_b)
            base_bl["R-BiHDM"].append(r_b)
            base_bl["SI-HKS"].append(s_b)

            for mod_name, mod_mesh in mods.items():
                accum[mod_name]["GDM"].append(
                    compare_baseline_descriptors(g_b, compute_gdm_descriptor(mod_mesh, num_eigenvalues=50, max_landmarks=120))
                )
                accum[mod_name]["R-BiHDM"].append(
                    compare_baseline_descriptors(r_b, compute_rbihdm_descriptor(mod_mesh, num_eigenvalues=15))
                )
                accum[mod_name]["SI-HKS"].append(
                    compare_baseline_descriptors(s_b, compute_sihks_descriptor(mod_mesh, num_eigenvalues=60))
                )

    # Pairwise Similar (tau > 0.8) and Collisions (i < j)
    sim_counts = {m: 0 for m in all_methods}
    col_counts = {m: 0 for m in all_methods}
    n = len(subset)

    for i in range(n):
        for j in range(i + 1, n):
            comp = compare_hashes(base_oh[i], base_oh[j], threshold_t=cfg.threshold_t, tau=cfg.tau)
            for m in oh_methods:
                if comp.score_for(m) > cfg.tau:
                    sim_counts[m] += 1
            if comp.is_exact_angle_collision:
                col_counts["OH-T"] += 1
                col_counts["OH-L"] += 1
            if comp.is_exact_distance_collision:
                col_counts["OH-D"] += 1
            if comp.is_exact_combined_collision:
                col_counts["OH-TD"] += 1
                col_counts["OH-LD"] += 1

            for m in bl_methods:
                s = compare_baseline_descriptors(base_bl[m][i], base_bl[m][j])
                if s > cfg.tau:
                    sim_counts[m] += 1
                if s >= 1.0 - 1e-12:
                    col_counts[m] += 1

    records = []
    for r in rows[:5]:
        row = {"Mod.": r}
        for m in all_methods:
            row[m] = round(_safe_mean(accum[r][m]), 2)
        records.append(row)

    sim_row = {"Mod.": "Similar"}
    col_row = {"Mod.": "Collision"}
    for m in all_methods:
        sim_row[m] = sim_counts[m]
        col_row[m] = col_counts[m]
    records.extend([sim_row, col_row])
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Table 3: Collision Testing (d^2 Comparisons)
# ---------------------------------------------------------------------------

def run_table3_collision_benchmark(
    items: list[DatasetItem],
    config: OnionHashConfig | None = None,
) -> pd.DataFrame:
    """Reproduce Table 3 pairwise collision test across all 5 OH similarity variants."""
    cfg = config or OnionHashConfig()
    hashes = [compute_onion_hash(it.get_mesh(), cfg) for it in items]
    n = len(hashes)
    methods = ["OH-T", "OH-L", "OH-D", "OH-TD", "OH-LD"]
    sim_counts = {m: 0 for m in methods}
    col_counts = {m: 0 for m in methods}

    for i in range(n):
        for j in range(i + 1, n):
            comp = compare_hashes(hashes[i], hashes[j], threshold_t=cfg.threshold_t, tau=cfg.tau)
            for m in methods:
                if comp.score_for(m) > cfg.tau:
                    # Table 3 counts ordered pairs (d^2 comparisons excluding diagonal)
                    sim_counts[m] += 2
            if comp.is_exact_angle_collision:
                col_counts["OH-T"] += 2
                col_counts["OH-L"] += 2
            if comp.is_exact_distance_collision:
                col_counts["OH-D"] += 2
            if comp.is_exact_combined_collision:
                col_counts["OH-TD"] += 2
                col_counts["OH-LD"] += 2

    return pd.DataFrame(
        [
            {"Mod.": "Similar", **sim_counts},
            {"Mod.": "Collisions", **col_counts},
        ]
    )


# ---------------------------------------------------------------------------
# Table 4: Parameter Ablation (N, R, W)
# ---------------------------------------------------------------------------

def run_table4_ablation_benchmark(
    items: list[DatasetItem],
    n_values: tuple[int, ...] = (5, 10, 15, 20),
    r_values: tuple[float, ...] = (0.01, 0.03, 0.10),
    w_values: tuple[float, ...] = (0.01, 0.05),
    tau: float = 0.8,
) -> pd.DataFrame:
    """Reproduce Table 4 parameter sweep evaluating similar-model count (OH-LD > tau)."""
    meshes = [it.get_mesh() for it in items]
    n_items = len(meshes)
    rows: list[dict[str, Any]] = []

    for N in n_values:
        for R in r_values:
            for W in w_values:
                cfg = OnionHashConfig(num_slices=N, cluster_radius=R, min_weight=W, tau=tau)
                hashes = [compute_onion_hash(m, cfg) for m in meshes]
                sim_count = 0
                for i in range(n_items):
                    for j in range(i + 1, n_items):
                        if compare_hashes(hashes[i], hashes[j], tau=tau).oh_ld > tau:
                            sim_count += 1
                # Spot-check rotation & deform robustness on up to 8 models
                probe = min(8, n_items)
                rot_sims = []
                def_sims = []
                for i in range(probe):
                    rot_sims.append(compare_hashes(hashes[i], compute_onion_hash(rotate_mesh(meshes[i]), cfg)).oh_ld)
                    def_sims.append(compare_hashes(hashes[i], compute_onion_hash(deform_scale_mesh(meshes[i], (1.0, 1.2, 1.0)), cfg)).oh_ld)

                rows.append(
                    {
                        "N": N,
                        "R": R,
                        "W": W,
                        "Sim.": sim_count,
                        "Rot_Sim": round(_safe_mean(rot_sims), 3),
                        "Deform_Sim": round(_safe_mean(def_sims), 3),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 5: Full 8-Attack Malicious Tampering Benchmark
# ---------------------------------------------------------------------------

def run_table5_tampering_benchmark(
    models: dict[str, trimesh.Trimesh] | None = None,
    config: OnionHashConfig | None = None,
    include_baselines: bool = True,
    quick: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce Table 5 tampering matrix across all 8 attack families.

    Returns (dataframe, summary_dict) where summary_dict computes the exact
    percentage advantage of OH-LD vs the baseline average.
    """
    cfg = config or OnionHashConfig.tampering_preset()
    refs = models or make_reference_models(high_poly_m4=False)

    # Full Table 5 test specification
    spec: list[tuple[str, str, str, Any]] = [
        ("Bevel", "1mm", "M0", lambda m: attack_bevel(m, 1.0)),
        ("Bevel", "2mm", "M0", lambda m: attack_bevel(m, 2.0)),
        ("Bevel", "5mm", "M0", lambda m: attack_bevel(m, 5.0)),
        ("Bevel", "5mm", "M5", lambda m: attack_bevel(m, 5.0)),
        ("Spike", "1", "M0", lambda m: attack_spike(m, 1)),
        ("Spike", "2", "M0", lambda m: attack_spike(m, 2)),
        ("Spike", "3", "M0", lambda m: attack_spike(m, 3)),
        ("Bubble", "1", "M0", lambda m: attack_air_bubbles(m, 1)),
        ("Bubble", "2", "M0", lambda m: attack_air_bubbles(m, 2)),
        ("Bubble", "3", "M0", lambda m: attack_air_bubbles(m, 3)),
        ("Subdivid", "1", "M0", lambda m: attack_subdivide(m, 1)),
        ("Subdivid", "1", "C", lambda m: attack_subdivide(m, 1)),
        ("Sat.", "1", "M3", lambda m: attack_satellite(m, 1)),
        ("Sat.", "2", "M3", lambda m: attack_satellite(m, 2)),
        ("Rounded", "40mm", "C", lambda m: attack_rounding(m, 40.0)),
        ("Rounded", "80mm", "C", lambda m: attack_rounding(m, 80.0)),
        ("Rounded", "120mm", "C", lambda m: attack_rounding(m, 120.0)),
        ("Rounded", "160mm", "C", lambda m: attack_rounding(m, 160.0)),
        ("Merged", "1", "C", lambda m: attack_merged_faces(m, 1)),
        ("Merged", "2", "C", lambda m: attack_merged_faces(m, 2)),
        ("Merged", "3", "C", lambda m: attack_merged_faces(m, 3)),
        ("Noise", "1", "C", lambda m: attack_noise(m, 1)),
        ("Noise", "2", "C", lambda m: attack_noise(m, 2)),
    ]

    if not quick:
        spec.insert(11, ("Subdivid", "2", "M0", lambda m: attack_subdivide(m, 2)))
        spec.insert(13, ("Subdivid", "2", "C", lambda m: attack_subdivide(m, 2)))

    # Cache base descriptors per reference model
    base_oh_cache: dict[str, OnionHashResult] = {}
    base_bl_cache: dict[str, dict[str, BaselineDescriptor]] = {}

    def get_base_oh(key: str) -> OnionHashResult:
        if key not in base_oh_cache:
            base_oh_cache[key] = compute_onion_hash(refs[key], cfg)
        return base_oh_cache[key]

    def get_base_bl(key: str) -> dict[str, BaselineDescriptor]:
        if key not in base_bl_cache:
            m = refs[key]
            # Mirror paper Sec 4.2: subdivide tiny cube so spectral baselines can run
            m_bl = m.subdivide().subdivide() if len(m.vertices) < 20 else m
            base_bl_cache[key] = {
                "GDM": compute_gdm_descriptor(m_bl, num_eigenvalues=50, max_landmarks=120),
                "R-BiHDM": compute_rbihdm_descriptor(m_bl, num_eigenvalues=15),
                "SI-HKS": compute_sihks_descriptor(m_bl, num_eigenvalues=60),
            }
        return base_bl_cache[key]

    rows: list[dict[str, Any]] = []
    oh_vals: list[float] = []
    bl_vals: dict[str, list[float]] = {"GDM": [], "R-BiHDM": [], "SI-HKS": []}

    for attack_label, mod_label, m_key, fn in spec:
        orig = refs[m_key]
        tampered = fn(orig)

        b_oh = get_base_oh(m_key)
        t_oh = compute_onion_hash(tampered, cfg)
        oh_sim = compare_hashes(b_oh, t_oh).oh_ld
        oh_vals.append(oh_sim)

        row: dict[str, Any] = {
            "A": attack_label,
            "Mod.": mod_label,
            "M": m_key,
            "OH-LD": round(oh_sim, 2),
            "OH-LD_s": round(t_oh.elapsed_seconds, 3),
        }

        if include_baselines:
            b_bl = get_base_bl(m_key)
            t_bl_mesh = tampered.subdivide() if len(tampered.vertices) < 20 else tampered
            g_t = compute_gdm_descriptor(t_bl_mesh, num_eigenvalues=50, max_landmarks=120)
            r_t = compute_rbihdm_descriptor(t_bl_mesh, num_eigenvalues=15)
            s_t = compute_sihks_descriptor(t_bl_mesh, num_eigenvalues=60)

            gs = compare_baseline_descriptors(b_bl["GDM"], g_t)
            rs = compare_baseline_descriptors(b_bl["R-BiHDM"], r_t)
            ss = compare_baseline_descriptors(b_bl["SI-HKS"], s_t)
            bl_vals["GDM"].append(gs)
            bl_vals["R-BiHDM"].append(rs)
            bl_vals["SI-HKS"].append(ss)

            row.update(
                {
                    "GDM": round(gs, 2),
                    "GDM_s": round(g_t.elapsed_seconds, 3),
                    "R-BiHDM": round(rs, 2),
                    "R-BiHDM_s": round(r_t.elapsed_seconds, 3),
                    "SI-HKS": round(ss, 2),
                    "SI-HKS_s": round(s_t.elapsed_seconds, 3),
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    mean_oh = _safe_mean(oh_vals)
    summary: dict[str, Any] = {"mean_OH_LD": round(mean_oh, 4)}
    if include_baselines:
        mean_bl = {k: _safe_mean(v) for k, v in bl_vals.items()}
        best_bl_mean = max(mean_bl.values())
        avg_bl_mean = _safe_mean(list(mean_bl.values()))
        summary.update(
            {
                "mean_GDM": round(mean_bl["GDM"], 4),
                "mean_R_BiHDM": round(mean_bl["R-BiHDM"], 4),
                "mean_SI_HKS": round(mean_bl["SI-HKS"], 4),
                "mean_all_baselines": round(avg_bl_mean, 4),
                "delta_vs_avg_baseline_pct": round((mean_oh - avg_bl_mean) * 100.0, 2),
                "delta_vs_best_baseline_pct": round((mean_oh - best_bl_mean) * 100.0, 2),
            }
        )
    return df, summary


# ---------------------------------------------------------------------------
# Table 6: Hash Generation Time on Complex Model M4
# ---------------------------------------------------------------------------

def run_table6_timing_benchmark(
    model_m4: trimesh.Trimesh | None = None,
    high_poly: bool = False,
) -> pd.DataFrame:
    """Reproduce Table 6 hash generation timing comparison on model M4."""
    m4 = model_m4 if model_m4 is not None else make_reference_models(high_poly_m4=high_poly)["M4"]
    oh = compute_onion_hash(m4, OnionHashConfig(num_slices=10))
    gdm = compute_gdm_descriptor(m4, num_eigenvalues=50, max_landmarks=180)
    rb = compute_rbihdm_descriptor(m4, num_eigenvalues=15)
    sihks = compute_sihks_descriptor(m4, num_eigenvalues=200)
    sihks_30 = compute_sihks_descriptor(m4, num_eigenvalues=30)

    return pd.DataFrame(
        [
            {"Method": "OH", "Projection": "10 Slices", "t/s": round(oh.elapsed_seconds, 4), "Bytes": oh.byte_size},
            {"Method": "GDM", "Projection": "50 Eigenvalues", "t/s": round(gdm.elapsed_seconds, 4), "Bytes": gdm.byte_size},
            {"Method": "R-BiHDM", "Projection": "15 Eigenvalues", "t/s": round(rb.elapsed_seconds, 4), "Bytes": rb.byte_size},
            {"Method": "SI-HKS", "Projection": "200 Eigenvalues", "t/s": round(sihks.elapsed_seconds, 4), "Bytes": sihks.byte_size},
            {"Method": "SI-HKS (fast)", "Projection": "30 Eigenvalues", "t/s": round(sihks_30.elapsed_seconds, 4), "Bytes": sihks_30.byte_size},
        ]
    )


# ---------------------------------------------------------------------------
# Section 3.4: Princeton Shape Benchmark (NN, FT, ST) & Distance Matrix
# ---------------------------------------------------------------------------

def compute_psb_metrics(
    sim_matrix: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    """Compute exact Nearest Neighbor (NN), First Tier (FT), and Second Tier (ST).

    Follows Section 3.4 verbatim:
    - NN: precision of the first retrieved object; if multiple top objects tie
      with the exact same similarity value, ALL tied models must match the class.
    - FT: precision when retrieving C models (C = # other models in same class).
    - ST: precision when retrieving 2C models.
    """
    n = len(labels)
    if n < 2:
        return {"NN": 0.0, "FT": 0.0, "ST": 0.0}

    label_counts: dict[str, int] = {}
    for lab in labels:
        label_counts[lab] = label_counts.get(lab, 0) + 1

    nn_scores: list[float] = []
    ft_scores: list[float] = []
    st_scores: list[float] = []

    for i in range(n):
        c_total = label_counts[labels[i]] - 1  # Exclude self
        if c_total <= 0:
            continue

        row = sim_matrix[i].copy()
        others = [j for j in range(n) if j != i]
        scores = np.array([row[j] for j in others], dtype=np.float64)
        order = np.argsort(-scores, kind="mergesort")
        sorted_idx = [others[k] for k in order]
        sorted_scores = scores[order]

        # NN with strict tie rule
        top_score = sorted_scores[0]
        tied = [sorted_idx[k] for k in range(len(sorted_scores)) if abs(sorted_scores[k] - top_score) <= 1e-12]
        nn_scores.append(1.0 if all(labels[j] == labels[i] for j in tied) else 0.0)

        # FT (top C)
        top_c = sorted_idx[:c_total]
        ft_hits = sum(1 for j in top_c if labels[j] == labels[i])
        ft_scores.append(ft_hits / c_total)

        # ST (top 2C)
        top_2c = sorted_idx[: min(2 * c_total, len(sorted_idx))]
        st_hits = sum(1 for j in top_2c if labels[j] == labels[i])
        st_scores.append(st_hits / c_total)

    return {
        "NN": round(_safe_mean(nn_scores), 4),
        "FT": round(_safe_mean(ft_scores), 4),
        "ST": round(_safe_mean(st_scores), 4),
    }


def run_retrieval_benchmark(
    items: list[DatasetItem],
    config: OnionHashConfig | None = None,
    include_baselines: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Run Section 3.4 retrieval benchmark (NN, FT, ST) & build OH-LD matrix (Fig. 8).

    Returns (metrics_df, oh_ld_similarity_matrix, sorted_labels, sorted_ids).
    """
    cfg = config or OnionHashConfig()
    # Sort items by category so the Figure 8 matrix shows clean diagonal blocks
    sorted_items = sorted(items, key=lambda it: (it.category, it.item_id))
    labels = [it.category for it in sorted_items]
    ids = [it.item_id for it in sorted_items]
    n = len(sorted_items)

    meshes = [it.get_mesh() for it in sorted_items]
    oh_hashes = [compute_onion_hash(m, cfg) for m in meshes]

    oh_methods = ["OH-L", "OH-T", "OH-LD", "OH-TD", "OH-D"]
    sim_mats: dict[str, np.ndarray] = {m: np.eye(n, dtype=np.float64) for m in oh_methods}

    for i in range(n):
        for j in range(i + 1, n):
            comp = compare_hashes(oh_hashes[i], oh_hashes[j], threshold_t=cfg.threshold_t, tau=cfg.tau)
            for m in oh_methods:
                s = comp.score_for(m)
                sim_mats[m][i, j] = s
                sim_mats[m][j, i] = s

    if include_baselines:
        g_list = [compute_gdm_descriptor(m, num_eigenvalues=50, max_landmarks=100) for m in meshes]
        r_list = [compute_rbihdm_descriptor(m, num_eigenvalues=15) for m in meshes]
        s_list = [compute_sihks_descriptor(m, num_eigenvalues=60) for m in meshes]
        for bname, dlist in [("GDM", g_list), ("R-BiHDM", r_list), ("SI-HKS", s_list)]:
            mat = np.eye(n, dtype=np.float64)
            for i in range(n):
                for j in range(i + 1, n):
                    s = compare_baseline_descriptors(dlist[i], dlist[j])
                    mat[i, j] = s
                    mat[j, i] = s
            sim_mats[bname] = mat

    method_order = (["GDM", "R-BiHDM", "SI-HKS"] if include_baselines else []) + ["OH-L", "OH-T", "OH-LD", "OH-TD"]
    rows = []
    for m in method_order:
        metrics = compute_psb_metrics(sim_mats[m], labels)
        rows.append({"Method": m, **metrics})

    return pd.DataFrame(rows), sim_mats["OH-LD"], labels, ids


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep] + body)


def save_benchmark_report(
    output_dir: str | Path,
    results: dict[str, Any],
) -> Path:
    """Save benchmark dataframes and JSON summary to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    serializable: dict[str, Any] = {}
    md_lines = ["# Onion-Hash Reproduction Benchmark Report", ""]

    for key, val in results.items():
        if isinstance(val, pd.DataFrame):
            csv_path = out / f"{key}.csv"
            val.to_csv(csv_path, index=False)
            serializable[key] = val.to_dict(orient="records")
            md_lines.append(f"## {key}")
            md_lines.append("")
            md_lines.append(_df_to_markdown(val))
            md_lines.append("")
        elif isinstance(val, np.ndarray):
            np.save(out / f"{key}.npy", val)
        else:
            serializable[key] = val
            if isinstance(val, dict):
                md_lines.append(f"## {key}")
                md_lines.append("")
                md_lines.append("```json")
                md_lines.append(json.dumps(val, indent=2))
                md_lines.append("```")
                md_lines.append("")

    json_path = out / "benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    md_path = out / "REPORT.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    return md_path
