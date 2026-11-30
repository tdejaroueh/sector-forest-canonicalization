"""Observe the existing constructor without changing its decisions or preprocessing."""
import ast
import math
import types
from .support import *


class CapturingConstructor:
    def __init__(self):
        path = REFERENCE / 'shapegraph.py'
        original = ast.parse(path.read_text(), filename=str(path))
        tree = ast.parse(path.read_text(), filename=str(path))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'frame_to_shape_graph')
        points = [i for i, node in enumerate(function.body) if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'threshold' for t in node.targets)]
        assert len(points) == 1
        i = points[0]
        # This statement follows the complete Delaunay-edge insertion loop and
        # precedes threshold calculation, priority creation, and every deletion.
        observer = ast.parse('_experiment_capture(S, tri, frame)').body[0]
        function.body.insert(i, observer)
        stripped = ast.parse(ast.unparse(tree))
        f = next(n for n in stripped.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'frame_to_shape_graph')
        del f.body[i]
        assert ast.dump(stripped, include_attributes=False) == ast.dump(original, include_attributes=False)
        ast.fix_missing_locations(tree)
        self.namespace = {'__name__': '_captured_shapegraph', '_experiment_capture': self.capture}
        exec(compile(tree, str(path), 'exec'), self.namespace)
        self.original = module('_unmodified_shapegraph', path).frame_to_shape_graph
        self.calls = 0

    def capture(self, graph, tri, frame):
        self.calls += 1
        self.initial_edges = tuple(tuple(sorted(map(int, e))) for e in graph.edges)
        self.triangles = tri.simplices.copy()
        self.points = tri.points.copy()
        self.frame = dict(frame)

    def __call__(self, xy, compare_original=False):
        xy = np.asarray(xy, dtype=float)
        assert xy.shape == (10, 2) and np.isfinite(xy).all()
        assert len({tuple(p) for p in xy}) == 10
        frame = {i: tuple(p) for i, p in enumerate(xy)}
        before = self.calls
        result = self.namespace['frame_to_shape_graph'](dict(frame))
        assert self.calls == before + 1
        np.testing.assert_array_equal(self.points, xy)
        assert self.frame == frame
        initial = set(self.initial_edges)
        from_triangles = {tuple(sorted((int(t[i]), int(t[j]))))
                          for t in self.triangles for i in range(3) for j in range(i + 1, 3)}
        assert initial == from_triangles
        retained = {tuple(sorted(map(int, e))) for e in result.edges}
        assert retained <= initial and set(result) == set(range(10))
        if compare_original:
            baseline = self.original(dict(frame))
            assert retained == {tuple(sorted(e)) for e in baseline.edges}
        return initial, retained


def graph_from_edges(edges, xy):
    rows = [[] for _ in range(10)]
    for u, v in edges:
        rows[u].append(v)
        rows[v].append(u)
    for v, row in enumerate(rows):
        row.sort(key=lambda u: math.atan2(xy[u, 1] - xy[v, 1], xy[u, 0] - xy[v, 0]), reverse=True)
    rotation = normalize_rows(rows)
    return dict(edges=sorted(edges), rotation=rotation)


def geometry_check(graph, e, xy, face):
    # Face permutations/Euler are checked by geometry_reference.embedding.
    # Subgraph containment transfers crossing-freedom from the actual Delaunay
    # triangulation, and rows are computed from these same coordinates.
    assert len(e['darts']) == 2 * len(graph['edges'])
    walk = e['walks'][face]
    area = sum(xy[u, 0] * xy[v, 1] - xy[v, 0] * xy[u, 1]
               for u, v in zip(walk, walk[1:] + walk[:1])) / 2
    if len(e['faces']) > 1:
        assert area > 0
    else:
        assert abs(area) < 1e-7
    return area
