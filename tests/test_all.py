"""Tests for all 5 Onion-Hash similarity methods, baselines, tampering, DB & benchmarks."""

from pathlib import Path

import numpy as np

from onion_hash.auth_db import AssetAuthDB
from onion_hash.baselines import (
    compare_baseline_descriptors,
    compute_gdm_descriptor,
    compute_rbihdm_descriptor,
    compute_sihks_descriptor,
)
from onion_hash.benchmarks import (
    compute_psb_metrics,
    run_table1_benchmark,
    run_table3_collision_benchmark,
    run_table5_tampering_benchmark,
    run_table6_timing_benchmark,
)
from onion_hash.config import OnionHashConfig
from onion_hash.core import compute_onion_hash
from onion_hash.dataset import generate_fabwave_synthetic, make_cube, make_reference_models
from onion_hash.similarity import (
    compare_hashes,
    similarity_oh_d,
    similarity_oh_l,
    similarity_oh_ld,
    similarity_oh_t,
    similarity_oh_td,
)
from onion_hash.tampering import TAMPER_REGISTRY, apply_tamper, rotate_mesh


def test_similarity_metrics_edge_cases():
    a = [0, 1000, 46340, 65535]
    b = [0, 1000, 46340, 65535]
    assert similarity_oh_l(a, b) == 1.0
    assert similarity_oh_t(a, b, 250.0) == 1.0
    assert similarity_oh_d(a, b) == 1.0
    assert similarity_oh_ld(a, a, b, b) == 1.0
    assert similarity_oh_td(a, a, b, b, 250.0) == 1.0

    # Larger difference exceeds threshold T=250 -> OH-T clamps to 0.0
    c = [0, 2000, 46340, 65535]
    assert similarity_oh_t(a, c, 250.0) == 0.0
    assert 0.0 < similarity_oh_l(a, c) < 1.0


def test_all_three_baselines_and_edge_handling():
    refs = make_reference_models()
    # Single connected watertight mesh (Torus) for happy-path comparison of all 3 baselines
    torus = refs["Torus"]
    torus_rot = rotate_mesh(torus, (35.0, 60.0, 15.0))

    g1, g2 = compute_gdm_descriptor(torus, 30, 80), compute_gdm_descriptor(torus_rot, 30, 80)
    r1, r2 = compute_rbihdm_descriptor(torus, 15), compute_rbihdm_descriptor(torus_rot, 15)
    s1, s2 = compute_sihks_descriptor(torus, 40), compute_sihks_descriptor(torus_rot, 40)

    assert g1.ok and r1.ok and s1.ok
    assert compare_baseline_descriptors(g1, g2) > 0.95
    assert compare_baseline_descriptors(r1, r2) > 0.95
    assert compare_baseline_descriptors(s1, s2) > 0.95

    # Low-poly cube (8 verts) fails SI-HKS cleanly (Sec 4.2)
    cube = make_cube(100.0)
    assert not compute_sihks_descriptor(cube).ok

    # Disconnected satellite mesh fails SI-HKS cleanly (Sec 4.2)
    sat = apply_tamper(refs["M3"], "satellite", 1)
    assert not compute_sihks_descriptor(sat).ok
    # Multi-component bearing assembly (M1) also cleanly flags disconnected mesh
    assert not compute_sihks_descriptor(refs["M1"]).ok


def test_all_tampering_attacks_execute():
    m0 = make_reference_models()["M0"]
    for atk in TAMPER_REGISTRY:
        out = apply_tamper(m0, atk)
        assert len(out.faces) > 0
        assert len(out.vertices) > 0


def test_auth_db_register_verify_query_and_ledger(tmp_path: Path):
    db = AssetAuthDB(tmp_path / "test.db")
    refs = make_reference_models()
    cube_path = tmp_path / "cube.stl"
    m1_path = tmp_path / "m1.stl"
    refs["C"].export(str(cube_path))
    refs["M1"].export(str(m1_path))

    rec_c = db.register_model(cube_path, owner="Alice", category="Boxes")
    db.register_model(m1_path, owner="Bob", category="Bearings")

    # 1. Exact binary match -> AUTHENTIC_EXACT
    res_exact = db.verify_hash(compute_onion_hash(cube_path))
    assert res_exact["verdict"] == "AUTHENTIC_EXACT"

    # 2. Tampered (rotated/subdivided) copy -> COUNTERFEIT_OR_TAMPERED
    tampered_path = tmp_path / "cube_tampered.stl"
    apply_tamper(refs["C"], "subdivide", 1).export(str(tampered_path))
    res_tamp = db.verify_hash(compute_onion_hash(tampered_path))
    assert res_tamp["verdict"] == "COUNTERFEIT_OR_TAMPERED"
    assert res_tamp["matches"][0]["asset"]["owner"] == "Alice"

    # 3. Geometric slice-angle query (90 deg -> ~46340 finds Cube!)
    hits = db.query_by_slice_angle(90.0, tolerance_degrees=3.0)
    assert any(h["asset"]["asset_id"] == rec_c.asset_id for h in hits)

    # 4. Ledger chain integrity check passes
    integrity = db.verify_ledger_integrity()
    assert integrity["valid"] is True
    assert integrity["num_blocks"] == 2


def test_psb_metrics_and_tie_rule():
    # 4 items, 2 classes: [A, A, B, B]
    labels = ["A", "A", "B", "B"]
    sim_perfect = np.array([
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.9],
        [0.1, 0.1, 0.9, 1.0],
    ])
    m = compute_psb_metrics(sim_perfect, labels)
    assert m["NN"] == 1.0 and m["FT"] == 1.0 and m["ST"] == 1.0

    # Strict tie rule: if top score ties with wrong class -> NN = 0.0
    sim_tied = np.array([
        [1.0, 0.8, 0.8, 0.1],
        [0.8, 1.0, 0.8, 0.1],
        [0.8, 0.1, 1.0, 0.8],
        [0.1, 0.8, 0.8, 1.0],
    ])
    m_tied = compute_psb_metrics(sim_tied, labels)
    assert m_tied["NN"] == 0.0


def test_benchmark_smoke(tmp_path: Path):
    items = generate_fabwave_synthetic(
        tmp_path / "fw",
        models_per_class=2,
        classes=["Bearings", "Boxes", "Nuts"],
    )
    assert len(items) == 6
    t1 = run_table1_benchmark(items, include_baselines=False)
    assert len(t1) == 7
    t3 = run_table3_collision_benchmark(items)
    assert len(t3) == 2
    t5, summary = run_table5_tampering_benchmark(include_baselines=False, quick=True)
    assert len(t5) > 15 and "mean_OH_LD" in summary
    t6 = run_table6_timing_benchmark(high_poly=False)
    assert len(t6) == 5
