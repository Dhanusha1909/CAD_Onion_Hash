# Onion-Hash: A Robust 3D Perceptual Hash for Asset Authentication

Complete Python reproduction of **Prummer, Regnath & Kosch (2024)**, *"Onion-Hash: A robust 3D perceptual hash for asset authentication"* (Elsevier *Computer-Aided Design* preprint, August 31, 2024).

## Implemented Features (Zero Omissions)

| Paper Section | Feature | Implementation |
|---|---|---|
| **Sec 2.1** | Robust center of mass via k-d tree 95% vertex pre-selection, convex hull, minimal bounding sphere, $N$ concentric spheres ($S \cdot r_{\max}$ to $r_{\max}$), optional disconnected sub-mesh splitting, 1% center tampering test | [`onion_hash/core.py`](onion_hash/core.py) |
| **Sec 2.2** | Vectorized exact triangle-sphere intersection, face-area-weighted dome-point normal projection (`OH-A`), orthogonal plane extrapolation distance hash (`OH-D`) | [`onion_hash/core.py`](onion_hash/core.py) |
| **Sec 2.3** | DBSCAN dome-point clustering ($\varepsilon = R \cdot r_i$, `min_samples=1`), weight filtering ($W$, both layer & global modes), median of minimum inter-cluster-center distances | [`onion_hash/core.py`](onion_hash/core.py) |
| **Sec 2.4** | Mapping $v_i \cdot \frac{H}{2 r_i}$ ($H = 2^{16}-1 = 65535$), 2 bytes $\times N$ `uint16` encoding, paper-style dash-hex (`32-91a-98e-860-84b-fffe`) | [`onion_hash/core.py`](onion_hash/core.py) |
| **Sec 2.5** | All 5 similarity algorithms: **OH-L**, **OH-T**, **OH-D**, **OH-LD**, **OH-TD**, threshold $\tau$, exact collision checks, and **geometric slice-angle query search** (e.g. $90^\circ \to 46340$) | [`onion_hash/similarity.py`](onion_hash/similarity.py) |
| **Sec 3.1** | Full config presets: Default (`N=10, R=0.01, W=0.01, S=0.05, T=250, τ=0.8`), Table 5 Tampering (`N=10, R=0.15, W=0.05`), Table 4 Strict (`N=20, R=0.01, W=0.01`) | [`onion_hash/config.py`](onion_hash/config.py) |
| **Sec 3.2 & 3.3, Fig. 5** | Basic mods (rotate $45^\circ$/arbitrary, translate, uniform scale $0.1/3.0$, rot+scale, deform $1.2/3.0/[2,1,1]$) + **all 8 malicious tampering attacks**: (a) Bevel, (b) Spike, (c) Air-Bubbles, (d) Subdivide, (e) Rounding, (f) Satellite, (g) Merged Faces, (h) Noise | [`onion_hash/tampering.py`](onion_hash/tampering.py) |
| **Sec 3.3 & 4** | All 3 baseline descriptors: **GDM**, **R-BiHDM**, **SI-HKS** (including low-poly & disconnected-mesh error handling noted in Sec 4.2) | [`onion_hash/baselines.py`](onion_hash/baselines.py) |
| **Table 2** | Built-in procedural **FabWave-27** CAD dataset generator (all 27 classes), reference models `C`, `Plane`, `Torus`, `M0–M5` (including high-poly `M4`), plus external real FabWave/ShapeNet directory loader | [`onion_hash/dataset.py`](onion_hash/dataset.py) |
| **Sec 3.4, Tables 1, 3, 4, 5, 6** | Full benchmark suite: center tampering, Table 1, Table 3 ($d^2$ collisions), Table 4 ($N, R, W$ ablation), Table 5 (8 attacks × intensities, sim & time), Table 6 (M4 timing), and Princeton Shape Benchmark (**NN** with strict tie rule, **FT**, **ST**) | [`onion_hash/benchmarks.py`](onion_hash/benchmarks.py) |
| **Figs. 2, 4, 5, 7, 8** | Publication-quality plots saved to `results/` | [`onion_hash/visualize.py`](onion_hash/visualize.py) |
| **Fig. 1 & Sec 5.3** | SQLite Asset Authentication DB linking hashes to owners, SHA-256 binary contrast, counterfeit detection, and **tamper-evident hash-chained IP proof ledger** | [`onion_hash/auth_db.py`](onion_hash/auth_db.py) |
| **Demo UI & CLI** | Full CLI + offline-ready interactive **FastAPI Web Dashboard** with 3D orbit canvas viewer, Tamper Lab, Asset Auth Registry, and Benchmark Viewer | [`onion_hash/cli.py`](onion_hash/cli.py), [`onion_hash/web/`](onion_hash/web/) |

## Quick Start

```bash
# Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 1. Run full automated test suite
pytest -v

# 2. Generate synthetic FabWave-27 CAD dataset (all 27 Table 2 classes)
python -m onion_hash.cli generate-dataset --output data/fabwave_synthetic --per-class 4

# 3. Hash a 3D model and render its Onion Layers (Fig. 4)
python -m onion_hash.cli hash data/fabwave_synthetic/_reference/M1.stl --plot results/m1_layers.png

# 4. Run full paper reproduction benchmark suite (Tables 1, 3, 4, 5, 6 + PSB + all figures)
python -m onion_hash.cli benchmark --per-class 3 --output results

#    Or plug in the real FabWave / ShapeNet dataset:
python -m onion_hash.cli benchmark --dataset /path/to/FabWave --per-class 10 --output results_fabwave

# 5. Asset Authentication workflow (Register -> Tamper -> Verify -> Check IP Ledger)
python -m onion_hash.cli register data/fabwave_synthetic/_reference/C.stl --owner "Alice" --category Boxes
python -m onion_hash.cli tamper data/fabwave_synthetic/_reference/C.stl merged_faces --level 2 --output data/cube_tampered.stl --preset
python -m onion_hash.cli verify data/cube_tampered.stl
python -m onion_hash.cli query 90 --tol 5
python -m onion_hash.cli ledger

# 6. Launch Interactive Web Dashboard (http://127.0.0.1:8000)
python -m onion_hash.cli serve
```

## Note on Datasets

Because the original paper uses the external **FabWave** (2,112 CAD models across 27 classes) and **ShapeNet** (1,000 models) repositories, this project includes:
1. A deterministic procedural **FabWave-27 generator** covering every single class in Table 2 so the entire project runs end-to-end immediately with zero external downloads.
2. A plug-and-play **directory loader** (`--dataset <path>`) compatible with real FabWave/ShapeNet `.stl`, `.obj`, `.ply`, and `.off` folders to reproduce the exact paper numbers at full scale.

## Citation

```bibtex
@article{prummer2024onionhash,
  title   = {Onion-Hash: A robust 3D perceptual hash for asset authentication},
  author  = {Prummer, Michael and Regnath, Emanuel and Kosch, Harald},
  journal = {Elsevier Computer-Aided Design (Preprint)},
  year    = {2024}
}
```
