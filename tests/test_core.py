"""Mathematical & invariance tests for core Onion-Hash algorithm (Sec 2.1–2.4)."""

import numpy as np
import trimesh

from onion_hash import (
    OnionHashConfig,
    compute_onion_hash,
    decode_hash_hex,
    encode_hash_hex,
    hash_value_to_slice_angle,
    slice_angle_to_hash_value,
)
from onion_hash.dataset import make_cube, make_plane, make_reference_models, make_torus
from onion_hash.tampering import (
    attack_merged_faces,
    attack_spike,
    attack_subdivide,
    deform_scale_mesh,
    rotate_and_scale_mesh,
    rotate_mesh,
    translate_mesh,
    uniform_scale_mesh,
)
from onion_hash.similarity import compare_hashes


def test_hex_encode_decode_paper_example():
    """Exact example from Section 2.4: [50, 2330, 2446, 2144, 2123, 65534]."""
    vals = [50, 2330, 2446, 2144, 2123, 65534]
    hex_str = encode_hash_hex(vals)
    assert hex_str == "32-91a-98e-860-84b-fffe"
    assert decode_hash_hex(hex_str) == vals


def test_cube_90_degree_hash_value():
    """Section 2.5: primitive cube yields angle hash 46340 (90-degree faces)."""
    cube = make_cube(100.0)
    res = compute_onion_hash(cube, OnionHashConfig(num_slices=10, min_sphere_ratio=0.58))
    # Outer spheres intersecting cube faces must produce 46340 (within ±1 rounding)
    intersecting = [v for v in res.angle_hash if v > 0]
    assert len(intersecting) >= 1
    for v in intersecting:
        assert abs(v - 46340) <= 2, f"Expected ~46340 for cube, got {v}"
    assert slice_angle_to_hash_value(90.0) == 46340
    assert abs(hash_value_to_slice_angle(46340) - 90.0) < 0.05


def test_plane_opposite_normals_hash_value():
    """Section 2.5: opposite parallel planes produce maximum hash value 65535."""
    plane = make_plane(100.0, thickness=0.01)
    # With high min weight, only the two dominant flat top/bottom normals remain
    res = compute_onion_hash(plane, OnionHashConfig(num_slices=6, min_weight=0.1, min_sphere_ratio=0.1))
    assert any(v == 65535 for v in res.angle_hash), f"Expected 65535 in {res.angle_hash}"


def test_torus_empty_inner_slice_is_zero():
    """Section 2.5: inner sphere inside torus hole has zero intersections -> 0."""
    torus = make_torus(major_radius=30.0, minor_radius=10.0)
    res = compute_onion_hash(torus, OnionHashConfig(num_slices=10, min_sphere_ratio=0.05))
    assert res.angle_hash[0] == 0
    assert res.distance_hash[0] == 0
    assert any(v > 0 for v in res.angle_hash)


def test_byte_size_contract():
    """Section 1.1 & 4.3: 2 bytes * N per hash."""
    cube = make_cube(50.0)
    for n in (5, 10, 20):
        res = compute_onion_hash(cube, OnionHashConfig(num_slices=n))
        assert len(res.angle_hash) == n
        assert len(res.distance_hash) == n
        assert len(res.angle_bytes) == 2 * n
        assert res.byte_size == 2 * n
        assert res.combined_byte_size == 4 * n


def test_rotation_translation_uniform_scale_invariance():
    """Section 3.2: inherent resistance to rotation, translation, uniform scaling."""
    m = make_reference_models()["M1"]
    cfg = OnionHashConfig(num_slices=10, cluster_radius=0.01, min_weight=0.01)
    base = compute_onion_hash(m, cfg)

    rot = compute_onion_hash(rotate_mesh(m, (45.0, 90.0, 135.0)), cfg)
    trans = compute_onion_hash(translate_mesh(m, (123.0, -45.0, 67.0)), cfg)
    sc_sm = compute_onion_hash(uniform_scale_mesh(m, 0.1), cfg)
    sc_lg = compute_onion_hash(uniform_scale_mesh(m, 3.0), cfg)
    both = compute_onion_hash(rotate_and_scale_mesh(m, (45.0, 135.0, 45.0), 0.1), cfg)

    assert compare_hashes(base, rot).oh_ld >= 0.98
    assert compare_hashes(base, trans).oh_ld >= 0.999
    assert compare_hashes(base, sc_sm).oh_ld >= 0.98
    assert compare_hashes(base, sc_lg).oh_ld >= 0.98
    assert compare_hashes(base, both).oh_ld >= 0.98


def test_cube_subdivide_and_merge_exact_invariance():
    """Figure 3 & Table 5: flat subdivision and coplanar merging leave hash unchanged."""
    cube = make_cube(100.0)
    cfg = OnionHashConfig.tampering_preset()
    base = compute_onion_hash(cube, cfg)
    sub1 = compute_onion_hash(attack_subdivide(cube, 1), cfg)
    merged = compute_onion_hash(attack_merged_faces(attack_subdivide(cube, 1), 2), cfg)

    assert compare_hashes(base, sub1).oh_ld >= 0.999
    assert compare_hashes(base, merged).oh_ld >= 0.999


def test_spike_outlier_robustness():
    """Section 2.1 & Table 5: 95% k-d tree preselection resists vertex spikes."""
    # Subdivide M0 once to mimic a real CAD mesh (rather than 16 vertices total)
    m0 = attack_subdivide(make_reference_models()["M0"], 1)
    cfg = OnionHashConfig.tampering_preset()
    base = compute_onion_hash(m0, cfg)
    spiked = compute_onion_hash(attack_spike(m0, num_spikes=1, spike_factor=3.0), cfg)
    assert compare_hashes(base, spiked).oh_ld >= 0.85


def test_unit_sphere_normalization_option():
    """Section 3.2 & 5.2: optional unit normalization handles non-uniform deform scaling."""
    m = make_cube(100.0)
    deformed = deform_scale_mesh(m, (2.0, 1.0, 1.0))

    cfg_std = OnionHashConfig(num_slices=10, normalize_unit_sphere=False)
    sim_std = compare_hashes(compute_onion_hash(m, cfg_std), compute_onion_hash(deformed, cfg_std)).oh_d

    cfg_norm = OnionHashConfig(num_slices=10, normalize_unit_sphere=True)
    sim_norm = compare_hashes(compute_onion_hash(m, cfg_norm), compute_onion_hash(deformed, cfg_norm)).oh_ld

    assert sim_norm >= 0.98
    assert sim_norm > sim_std


def test_disconnected_component_separation():
    """Section 2.1 & 4.2: optional separate_disconnected hashes sub-meshes individually."""
    m = make_cube(50.0)
    sat = trimesh.util.concatenate([
        m,
        trimesh.creation.icosphere(radius=2.0).apply_translation([500.0, 0.0, 0.0]),
    ])
    cfg = OnionHashConfig(num_slices=10, separate_disconnected=True)
    res_orig = compute_onion_hash(m, cfg)
    res_sat = compute_onion_hash(sat, cfg)
    assert len(res_sat.component_hashes) == 2
    assert compare_hashes(res_orig, res_sat).oh_ld >= 0.999
