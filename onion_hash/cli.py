"""Command-line interface for Onion-Hash reproduction suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .auth_db import AssetAuthDB
from .baselines import compare_baseline_descriptors, compute_all_baselines
from .benchmarks import (
    run_center_tampering_test,
    run_retrieval_benchmark,
    run_table1_benchmark,
    run_table3_collision_benchmark,
    run_table4_ablation_benchmark,
    run_table5_tampering_benchmark,
    run_table6_timing_benchmark,
    save_benchmark_report,
)
from .config import OnionHashConfig
from .core import compute_onion_hash, load_mesh
from .dataset import (
    DatasetItem,
    generate_fabwave_synthetic,
    load_dataset_from_directory,
    make_reference_models,
)
from .similarity import compare_hashes
from .tampering import TAMPER_REGISTRY, apply_tamper
from .visualize import (
    plot_ablation_heatmap,
    plot_distance_matrix,
    plot_onion_layers,
    plot_retrieval_benchmark,
    plot_tampering_comparison,
    plot_tampering_gallery,
)


def _cfg_from_args(args: argparse.Namespace) -> OnionHashConfig:
    return OnionHashConfig(
        num_slices=args.slices,
        cluster_radius=args.radius,
        min_weight=args.weight,
        min_sphere_ratio=args.min_sphere,
        threshold_t=args.threshold_t,
        tau=args.tau,
        separate_disconnected=getattr(args, "separate", False),
        normalize_unit_sphere=getattr(args, "unit_sphere", False),
    )


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-N", "--slices", type=int, default=10, help="Number of onion-layer spheres (default: 10)")
    p.add_argument("-R", "--radius", type=float, default=0.01, help="DBSCAN cluster radius ratio (default: 0.01)")
    p.add_argument("-W", "--weight", type=float, default=0.01, help="Minimum cluster weight ratio (default: 0.01)")
    p.add_argument("-S", "--min-sphere", type=float, default=0.05, help="Min inner sphere ratio (default: 0.05)")
    p.add_argument("-T", "--threshold-t", type=float, default=250.0, help="OH-T threshold T (default: 250)")
    p.add_argument("--tau", type=float, default=0.8, help="Similarity flag threshold tau (default: 0.8)")
    p.add_argument("--separate", action="store_true", help="Separate disconnected sub-meshes before hashing")
    p.add_argument("--unit-sphere", action="store_true", help="Normalize mesh to unit bounds (deform robustness)")


def cmd_hash(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    res = compute_onion_hash(args.model, config=cfg, include_layers=bool(args.plot))
    print(json.dumps(res.to_dict(include_layers=False), indent=2))
    if args.plot:
        mesh, _ = load_mesh(args.model)
        out = plot_onion_layers(mesh, res, output_path=args.plot, title=f"Onion-Hash: {Path(args.model).name}")
        print(f"Saved layer plot to {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    h1 = compute_onion_hash(args.model_a, config=cfg)
    h2 = compute_onion_hash(args.model_b, config=cfg)
    comp = compare_hashes(h1, h2)
    out = {
        "model_a": {"path": args.model_a, "angle_hex": h1.angle_hex, "distance_hex": h1.distance_hex, "sha256": h1.file_sha256},
        "model_b": {"path": args.model_b, "angle_hex": h2.angle_hex, "distance_hex": h2.distance_hex, "sha256": h2.file_sha256},
        "sha256_equal": h1.file_sha256 == h2.file_sha256 if (h1.file_sha256 and h2.file_sha256) else None,
        "similarity": comp.to_dict(),
    }
    if args.baselines:
        m1, _ = load_mesh(args.model_a)
        m2, _ = load_mesh(args.model_b)
        b1 = compute_all_baselines(m1)
        b2 = compute_all_baselines(m2)
        out["baselines"] = {
            k: round(compare_baseline_descriptors(b1[k], b2[k]), 6) for k in b1
        }
    print(json.dumps(out, indent=2))
    return 0


def cmd_tamper(args: argparse.Namespace) -> int:
    cfg = OnionHashConfig.tampering_preset() if args.preset else _cfg_from_args(args)
    mesh, _ = load_mesh(args.model)
    level = None
    if args.level is not None:
        if "," in args.level:
            level = tuple(float(x) for x in args.level.split(","))
        else:
            val = float(args.level)
            level = int(val) if val.is_integer() and args.attack in {"spike", "air_bubbles", "subdivide", "satellite", "merged_faces", "noise"} else val

    tampered = apply_tamper(mesh, args.attack, level=level)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        tampered.export(args.output)

    h1 = compute_onion_hash(mesh, cfg)
    h2 = compute_onion_hash(tampered, cfg)
    comp = compare_hashes(h1, h2)
    print(json.dumps({
        "attack": args.attack,
        "level": level,
        "output": args.output,
        "orig_faces": len(mesh.faces),
        "tampered_faces": len(tampered.faces),
        "orig_angle_hex": h1.angle_hex,
        "tampered_angle_hex": h2.angle_hex,
        "similarity": comp.to_dict(),
    }, indent=2))
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    db = AssetAuthDB(args.db)
    cfg = _cfg_from_args(args)
    rec = db.register_model(args.model, owner=args.owner, name=args.name, category=args.category, config=cfg)
    print(json.dumps(rec.to_dict(), indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    db = AssetAuthDB(args.db)
    cfg = _cfg_from_args(args)
    oh = compute_onion_hash(args.model, config=cfg)
    res = db.verify_hash(oh, method=args.method, tau=args.tau, top_k=args.top_k)
    print(json.dumps(res, indent=2))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    db = AssetAuthDB(args.db)
    hits = db.query_by_slice_angle(args.angle, tolerance_degrees=args.tol, slice_index=args.slice_index)
    print(json.dumps(hits, indent=2))
    return 0


def cmd_ledger(args: argparse.Namespace) -> int:
    db = AssetAuthDB(args.db)
    integrity = db.verify_ledger_integrity()
    blocks = db.get_ledger()
    print(json.dumps({"integrity": integrity, "blocks": blocks}, indent=2))
    return 0


def cmd_generate_dataset(args: argparse.Namespace) -> int:
    items = generate_fabwave_synthetic(
        output_dir=args.output,
        models_per_class=args.per_class,
        seed=args.seed,
    )
    print(f"Generated {len(items)} industrial CAD STL models across 27 FabWave classes in '{args.output}'.")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing dataset or auto-generate synthetic FabWave-27
    if args.dataset and Path(args.dataset).exists():
        items = load_dataset_from_directory(args.dataset, max_per_class=args.per_class)
        print(f"Loaded {len(items)} models from '{args.dataset}'.")
    else:
        ds_dir = Path("data/fabwave_synthetic")
        items = generate_fabwave_synthetic(ds_dir, models_per_class=args.per_class)
        print(f"Generated synthetic FabWave-27 dataset ({len(items)} models) in '{ds_dir}'.")

    refs = make_reference_models(high_poly_m4=args.high_poly_m4)
    include_bl = not args.no_baselines
    report: dict = {}

    print("[1/7] Running Section 2.1 center-of-mass tampering test (1%)...")
    center_res = run_center_tampering_test(items[: min(30, len(items))])
    report["center_tampering"] = center_res

    print("[2/7] Running Table 1 (Rotation, Scale, Deform, Similar, Collisions)...")
    t1_subset = items[: min(30, len(items))]
    t1 = run_table1_benchmark(t1_subset, include_baselines=include_bl)
    report["table1_modifications"] = t1

    print("[3/7] Running Table 3 (Pairwise Collision Test)...")
    t3 = run_table3_collision_benchmark(items)
    report["table3_collisions"] = t3

    print("[4/7] Running Table 4 (N, R, W Parameter Ablation)...")
    t4 = run_table4_ablation_benchmark(
        items[: min(27, len(items))],
        n_values=(5, 10, 15, 20),
        r_values=(0.01, 0.03, 0.10),
        w_values=(0.01, 0.05),
    )
    report["table4_ablation"] = t4

    print("[5/7] Running Table 5 (All 8 Malicious Tampering Attacks)...")
    t5, t5_sum = run_table5_tampering_benchmark(refs, include_baselines=include_bl, quick=args.quick)
    report["table5_tampering"] = t5
    report["table5_summary"] = t5_sum

    print("[6/7] Running Table 6 (Timing Benchmark on M4)...")
    t6 = run_table6_timing_benchmark(refs["M4"], high_poly=args.high_poly_m4)
    report["table6_timing"] = t6

    print("[7/7] Running Section 3.4 Princeton Shape Benchmark (NN, FT, ST)...")
    ret_df, sim_mat, labels, _ = run_retrieval_benchmark(items, include_baselines=include_bl)
    report["retrieval_metrics"] = ret_df
    report["oh_ld_similarity_matrix"] = sim_mat

    md_path = save_benchmark_report(out_dir, report)

    if not args.no_plots:
        print("Generating paper-style plots...")
        plot_onion_layers(refs["M1"], output_path=out_dir / "fig4_onion_layers.png", title="Onion-Hash Layers on M1 (Bearing)")
        plot_tampering_gallery(refs["M0"], output_path=out_dir / "fig5_tampering_gallery.png")
        plot_retrieval_benchmark(ret_df, output_path=out_dir / "fig7_retrieval_benchmark.png")
        plot_distance_matrix(sim_mat, labels, tau=0.8, output_path=out_dir / "fig8_distance_matrix.png")
        plot_tampering_comparison(t5, output_path=out_dir / "table5_tampering_comparison.png")
        plot_ablation_heatmap(t4, output_path=out_dir / "table4_ablation_heatmap.png")

    print(f"\nBenchmark complete! Report saved to: {md_path}")
    print("\n--- Table 5 Summary ---")
    print(json.dumps(t5_sum, indent=2))
    print("\n--- Retrieval Metrics (NN / FT / ST) ---")
    print(ret_df.to_string(index=False))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .web.app import create_app

    app = create_app(db_path=args.db, results_dir=args.results)
    print(f"Starting Onion-Hash Web Dashboard at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onion-hash",
        description="Onion-Hash: A robust 3D perceptual hash for asset authentication (Prummer et al., 2024)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_hash = sub.add_parser("hash", help="Compute Onion-Hash of a 3D model")
    p_hash.add_argument("model", help="Path to 3D model (STL/OBJ/PLY/OFF)")
    p_hash.add_argument("--plot", help="Optional path to save Figure 4 layer visualization PNG")
    _add_config_args(p_hash)
    p_hash.set_defaults(func=cmd_hash)

    p_cmp = sub.add_parser("compare", help="Compare two 3D models across all 5 OH metrics")
    p_cmp.add_argument("model_a")
    p_cmp.add_argument("model_b")
    p_cmp.add_argument("--baselines", action="store_true", help="Also compare GDM, R-BiHDM, SI-HKS")
    _add_config_args(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_tamp = sub.add_parser("tamper", help="Apply a tampering attack or basic mod and compare hashes")
    p_tamp.add_argument("model")
    p_tamp.add_argument("attack", choices=sorted(TAMPER_REGISTRY.keys()))
    p_tamp.add_argument("--level", help="Attack level/parameter (number or comma-separated tuple)")
    p_tamp.add_argument("--output", help="Optional output STL path for tampered mesh")
    p_tamp.add_argument("--preset", action="store_true", help="Use Table 5 tampering preset (N=10, R=0.15, W=0.05)")
    _add_config_args(p_tamp)
    p_tamp.set_defaults(func=cmd_tamper)

    p_reg = sub.add_parser("register", help="Register a 3D asset and owner in the auth database")
    p_reg.add_argument("model")
    p_reg.add_argument("--owner", required=True)
    p_reg.add_argument("--name")
    p_reg.add_argument("--category", default="uncategorized")
    p_reg.add_argument("--db", default="data/onion_hash_auth.db")
    _add_config_args(p_reg)
    p_reg.set_defaults(func=cmd_register)

    p_ver = sub.add_parser("verify", help="Verify a candidate 3D model against the auth database")
    p_ver.add_argument("model")
    p_ver.add_argument("--method", default="OH-LD", choices=["OH-T", "OH-L", "OH-D", "OH-TD", "OH-LD"])
    p_ver.add_argument("--top-k", type=int, default=5)
    p_ver.add_argument("--db", default="data/onion_hash_auth.db")
    _add_config_args(p_ver)
    p_ver.set_defaults(func=cmd_verify)

    p_q = sub.add_parser("query", help="Geometric query by slice angle in degrees (e.g. 90 -> 46340)")
    p_q.add_argument("angle", type=float, help="Target angle in degrees [0, 180]")
    p_q.add_argument("--tol", type=float, default=5.0, help="Tolerance in degrees")
    p_q.add_argument("--slice-index", type=int, default=None)
    p_q.add_argument("--db", default="data/onion_hash_auth.db")
    p_q.set_defaults(func=cmd_query)

    p_led = sub.add_parser("ledger", help="Inspect & verify tamper-evident IP proof ledger")
    p_led.add_argument("--db", default="data/onion_hash_auth.db")
    p_led.set_defaults(func=cmd_ledger)

    p_gen = sub.add_parser("generate-dataset", help="Generate synthetic FabWave-27 STL dataset")
    p_gen.add_argument("--output", default="data/fabwave_synthetic")
    p_gen.add_argument("--per-class", type=int, default=4)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=cmd_generate_dataset)

    p_bm = sub.add_parser("benchmark", help="Run full paper reproduction benchmark suite")
    p_bm.add_argument("--dataset", help="Optional path to real FabWave/ShapeNet directory")
    p_bm.add_argument("--per-class", type=int, default=3)
    p_bm.add_argument("--output", default="results")
    p_bm.add_argument("--quick", action="store_true", help="Skip slowest 2nd-level subdivisions")
    p_bm.add_argument("--no-baselines", action="store_true")
    p_bm.add_argument("--no-plots", action="store_true")
    p_bm.add_argument("--high-poly-m4", action="store_true", help="Use ~60k-face M4 for Table 6")
    p_bm.set_defaults(func=cmd_benchmark)

    p_srv = sub.add_parser("serve", help="Start interactive Onion-Hash Web Dashboard")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--db", default="data/onion_hash_auth.db")
    p_srv.add_argument("--results", default="results")
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
