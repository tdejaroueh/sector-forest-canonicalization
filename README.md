# Sector Forest Canonicalization

Implementation and experiments for *Shape Graph Isomorphism*, Théodore de Jaroueh, ETH Zürich, 2026.

## Implementation

Python 3.10+; no runtime dependencies. Build the optional C accelerator with a C11 compiler and CPython headers:

```sh
python3 build_sector_forest_native.py
```

```python
import sector_forest as sf

primal = sf.MarkedMap.from_neighbors([[1, 2], [2, 0], [0, 1]])
certificate = sf.canonical_certificate(sf.marked_dual(primal, outer_dart=0))
```

Neighbor rows are clockwise; `outer_dart` selects the outer face and indexes the flattened rows. `canonicalize()` also returns automorphisms. Vertex labels are supported by `sector_forest_labels.Prepared.decorated()`.

The C accelerator loads automatically; check `sf._native is not None`. Set `SECTOR_FOREST_PYTHON_ONLY=1` to force Python execution.

## Reproduce

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python reproduce.py
```

Prepared inputs for all 1,018,382 observations are included in `data/`; raw tracking XML is unnecessary. Results are written to `results/` and checked against the recorded numerical results. Runtime measurements depend on hardware and the active accelerator.

| Stage | Thesis experiments |
|---|---|
| `empirical` | Correctness; A/B/C/D/P diversity; frequencies; depths; `(A,P)` versus D; symmetries; persistence; match subsets and coverage |
| `temporal` | Run-collapsed sequence recurrence |
| `stability` | Coordinate replay and paired Delaunay/shape-graph persistence |
| `benchmark` | Football runtimes; synthetic cycles, grids and nested octagonal layers |

Run one stage with `python reproduce.py --stage <stage>`. `--workers 4` controls coordinate replay; verified checkpoints resume automatically.

```sh
python3 -m unittest discover -s tests
python reproduce.py --stage check
```
