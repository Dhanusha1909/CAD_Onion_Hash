"""Flask backend serving the interactive Onion-Hash demo & evaluation dashboard.

Uses Flask (instead of FastAPI) for clean compatibility across Python 3.10–3.14
environments without Starlette version skew.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from flask import Flask, jsonify, request, send_from_directory

from ..auth_db import AssetAuthDB
from ..baselines import (
    compare_baseline_descriptors,
    compute_gdm_descriptor,
    compute_rbihdm_descriptor,
    compute_sihks_descriptor,
)
from ..benchmarks import run_table5_tampering_benchmark
from ..config import OnionHashConfig
from ..core import compute_onion_hash, load_mesh
from ..dataset import FABWAVE_27_CLASSES, _make_class_mesh, make_reference_models
from ..similarity import compare_hashes
from ..tampering import TAMPER_REGISTRY, apply_tamper

STATIC_DIR = Path(__file__).parent / "static"


def _mesh_to_preview_json(mesh: trimesh.Trimesh, max_faces: int = 800) -> dict[str, Any]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) > max_faces:
        idx = np.linspace(0, len(faces) - 1, max_faces, dtype=int)
        faces_use = faces[idx]
    else:
        faces_use = faces
    return {
        "vertices": np.round(verts, 4).tolist(),
        "faces": faces_use.tolist(),
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
    }


def _as_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_model(model_name: str, upload: Any = None) -> tuple[trimesh.Trimesh, str, str]:
    """Load mesh from uploaded file or built-in reference/FabWave-27 model name."""
    if upload is not None and getattr(upload, "filename", ""):
        suffix = Path(upload.filename).suffix or ".stl"
        data = upload.read()
        sha = hashlib.sha256(data).hexdigest()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            mesh, _ = load_mesh(tmp_path)
            return mesh, upload.filename, sha
        finally:
            tmp_path.unlink(missing_ok=True)

    refs = make_reference_models(high_poly_m4=False)
    if model_name in refs:
        m = refs[model_name]
        raw = m.export(file_type="stl")
        sha = hashlib.sha256(raw).hexdigest()
        return m, model_name, sha

    if model_name.startswith("FW:"):
        cat = model_name[3:]
        if cat in FABWAVE_27_CLASSES:
            m = _make_class_mesh(cat, np.random.default_rng(abs(hash(cat)) % 100000))
            raw = m.export(file_type="stl")
            return m, cat, hashlib.sha256(raw).hexdigest()

    raise ValueError(f"Unknown model: {model_name}")


def create_app(
    db_path: str | Path = "data/onion_hash_auth.db",
    results_dir: str | Path = "results",
) -> Flask:
    app = Flask(__name__)
    db = AssetAuthDB(db_path)
    res_dir = Path(results_dir).resolve()
    res_dir.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def index():
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/results/<path:filename>")
    def serve_results(filename: str):
        return send_from_directory(str(res_dir), filename)

    @app.get("/api/catalog")
    def catalog():
        return jsonify({
            "reference_models": ["C", "Plane", "Torus", "M0", "M1", "M2", "M3", "M4", "M5"],
            "fabwave_classes": FABWAVE_27_CLASSES,
            "attacks": {
                k: {"default": str(v["default"]), "description": v["description"]}
                for k, v in TAMPER_REGISTRY.items()
            },
        })

    @app.post("/api/hash")
    def api_hash():
        form = request.form
        upload = request.files.get("file")
        try:
            mesh, label, sha = _resolve_model(form.get("model_name", "M1"), upload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        cfg = OnionHashConfig(
            num_slices=int(form.get("N", 10)),
            cluster_radius=float(form.get("R", 0.01)),
            min_weight=float(form.get("W", 0.01)),
            min_sphere_ratio=float(form.get("S", 0.05)),
            threshold_t=float(form.get("T", 250.0)),
            tau=float(form.get("tau", 0.8)),
            separate_disconnected=_as_bool(form.get("separate")),
            normalize_unit_sphere=_as_bool(form.get("unit_sphere")),
        )
        oh = compute_onion_hash(mesh, cfg, include_layers=True)
        oh.file_sha256 = sha
        return jsonify({
            "label": label,
            "hash": oh.to_dict(include_layers=True),
            "mesh": _mesh_to_preview_json(mesh),
        })

    @app.post("/api/tamper")
    def api_tamper():
        form = request.form
        upload = request.files.get("file")
        try:
            orig_mesh, label, orig_sha = _resolve_model(form.get("model_name", "M0"), upload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        attack = form.get("attack", "merged_faces")
        level_raw = form.get("level", "")
        parsed_level: Any = None
        if level_raw.strip():
            if "," in level_raw:
                parsed_level = tuple(float(x) for x in level_raw.split(","))
            else:
                v = float(level_raw)
                parsed_level = (
                    int(v)
                    if v.is_integer() and attack in {"spike", "air_bubbles", "subdivide", "satellite", "merged_faces", "noise"}
                    else v
                )

        tamp_mesh = apply_tamper(orig_mesh, attack, level=parsed_level)
        tamp_sha = hashlib.sha256(tamp_mesh.export(file_type="stl")).hexdigest()

        cfg = OnionHashConfig(
            num_slices=int(form.get("N", 10)),
            cluster_radius=float(form.get("R", 0.15)),
            min_weight=float(form.get("W", 0.05)),
            min_sphere_ratio=float(form.get("S", 0.05)),
            threshold_t=float(form.get("T", 250.0)),
            tau=float(form.get("tau", 0.8)),
        )
        oh_orig = compute_onion_hash(orig_mesh, cfg)
        oh_orig.file_sha256 = orig_sha
        oh_tamp = compute_onion_hash(tamp_mesh, cfg)
        oh_tamp.file_sha256 = tamp_sha
        comp = compare_hashes(oh_orig, oh_tamp)

        payload: dict[str, Any] = {
            "label": label,
            "attack": attack,
            "level": parsed_level,
            "sha256_match": orig_sha == tamp_sha,
            "orig": {"hash": oh_orig.to_dict(), "mesh": _mesh_to_preview_json(orig_mesh, max_faces=600)},
            "tampered": {"hash": oh_tamp.to_dict(), "mesh": _mesh_to_preview_json(tamp_mesh, max_faces=600)},
            "similarity": comp.to_dict(),
        }

        if _as_bool(form.get("include_baselines")):
            mb1 = orig_mesh.subdivide() if len(orig_mesh.vertices) < 20 else orig_mesh
            mb2 = tamp_mesh.subdivide() if len(tamp_mesh.vertices) < 20 else tamp_mesh
            g1, g2 = compute_gdm_descriptor(mb1, 50, 100), compute_gdm_descriptor(mb2, 50, 100)
            r1, r2 = compute_rbihdm_descriptor(mb1, 15), compute_rbihdm_descriptor(mb2, 15)
            s1, s2 = compute_sihks_descriptor(mb1, 60), compute_sihks_descriptor(mb2, 60)
            payload["baselines"] = {
                "GDM": round(compare_baseline_descriptors(g1, g2), 4),
                "R-BiHDM": round(compare_baseline_descriptors(r1, r2), 4),
                "SI-HKS": round(compare_baseline_descriptors(s1, s2), 4),
            }
        return jsonify(payload)

    @app.post("/api/register")
    def api_register():
        form = request.form
        upload = request.files.get("file")
        try:
            mesh, label, sha = _resolve_model(form.get("model_name", "M1"), upload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        cfg = OnionHashConfig(
            num_slices=int(form.get("N", 10)),
            cluster_radius=float(form.get("R", 0.01)),
            min_weight=float(form.get("W", 0.01)),
        )
        oh = compute_onion_hash(mesh, cfg)
        oh.file_sha256 = sha
        rec = db.register_hash(
            oh,
            name=label,
            owner=form.get("owner", "Demo Owner"),
            category=form.get("category", "Industrial"),
        )
        return jsonify({"record": rec.to_dict(), "ledger_integrity": db.verify_ledger_integrity()})

    @app.post("/api/verify")
    def api_verify():
        form = request.form
        upload = request.files.get("file")
        try:
            mesh, label, sha = _resolve_model(form.get("model_name", "M1"), upload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        atk = form.get("attack", "").strip()
        if atk:
            mesh = apply_tamper(mesh, atk)
            sha = hashlib.sha256(mesh.export(file_type="stl")).hexdigest()
        tau = float(form.get("tau", 0.8))
        cfg = OnionHashConfig(
            num_slices=int(form.get("N", 10)),
            cluster_radius=float(form.get("R", 0.01)),
            min_weight=float(form.get("W", 0.01)),
            tau=tau,
        )
        oh = compute_onion_hash(mesh, cfg)
        oh.file_sha256 = sha
        return jsonify(db.verify_hash(oh, method=form.get("method", "OH-LD"), tau=tau, top_k=10))

    @app.get("/api/assets")
    def api_assets():
        return jsonify({
            "assets": [r.to_dict() for r in db.list_assets()],
            "ledger_integrity": db.verify_ledger_integrity(),
        })

    @app.get("/api/ledger")
    def api_ledger():
        return jsonify({
            "integrity": db.verify_ledger_integrity(),
            "blocks": db.get_ledger(),
        })

    @app.get("/api/query")
    def api_query():
        angle = float(request.args.get("angle", 90.0))
        tol = float(request.args.get("tol", 5.0))
        return jsonify({
            "angle_degrees": angle,
            "tolerance_degrees": tol,
            "hits": db.query_by_slice_angle(angle, tol),
        })

    @app.get("/api/results")
    def api_results():
        summary_path = res_dir / "benchmark_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        images = sorted(p.name for p in res_dir.glob("*.png"))
        return jsonify({"summary": summary, "images": [f"/results/{name}" for name in images]})

    @app.post("/api/quick-benchmark")
    def api_quick_benchmark():
        df, summary = run_table5_tampering_benchmark(include_baselines=True, quick=True)
        return jsonify({"summary": summary, "rows": df.to_dict(orient="records")})

    return app
