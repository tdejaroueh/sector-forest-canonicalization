#!/usr/bin/env python3
"""Sector Forest Canonicalization from ITLF___-2.pdf (Algorithms 1--3).

Python 3.10+, standard library only. Darts and vertices have dense zero-based
integer IDs. ``alpha`` reverses an edge, ``rho`` is CLOCKWISE successor, and
``tail[d]`` is the vertex of dart d. Loops and parallel edges are supported.
The marked vertex and clockwise orientation are preserved by isomorphisms.

Example (one marked endpoint of an edge)::

    graph = MarkedMap.from_edges(2, [(0, 1)], root=0)
    result = canonicalize(graph)
    assert result.certificate == (0, 3, 2, 1, 3, 2)
    assert canonicalize(decode_certificate(result.certificate)) == result

Example (a simple plane graph with an explicitly supplied outer face)::

    # Face successor is rho_inverse[alpha[d]]. Any dart of the desired
    # face selects that SAME face; an arbitrary boundary edge is insufficient.
    result = canonicalize_shape([[1, 2], [2, 0], [0, 1]], outer_edge=(0, 1))

``canonicalize`` returns the exact certificate, a canonical dart order, BFS
depths, and a compact cyclic automorphism group. Its witness order is unique
up to automorphisms. ``find_isomorphism`` returns explicit dart/vertex maps.

Run ``python3 -m unittest -v test_sector_forest`` for verification.
CLI: ``python3 sector_forest.py input.json`` (or ``-`` for stdin). JSON input
is either {"alpha": [...], "rho": [...], "tail": [...], "vertex_count": n,
"root": r}, or {"rotation": [[...], ...], "outer_edge": [u, v]}. An array
map with an ``outer_dart`` field is treated as a plane primal and dualized.
For the edgeless singleton, use a null outer dart/edge.

All core algorithms, including validation and the simple-graph adapter, take
O(n+m) word operations and O(n+m) space. The traversal uses an explicit stack
and does not depend on Python's recursion limit. Decimal JSON output takes
O((n+m) log(n+m)) characters in general. Constructing a rotation system from
coordinates is outside this module: the embedding and outer face are inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Iterable, Sequence


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cycles(permutation: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Validate a permutation and return its cycles using only arrays."""
    size = len(permutation)
    incoming = [False] * size
    for image in permutation:
        if not _is_int(image) or not 0 <= image < size or incoming[image]:
            raise ValueError("rho must be a permutation of the dart IDs")
        incoming[image] = True
    seen = [False] * size
    cycles = []
    for start in range(size):
        if seen[start]:
            continue
        row = []
        dart = start
        while not seen[dart]:
            seen[dart] = True
            row.append(dart)
            dart = permutation[dart]
        cycles.append(tuple(row))
    return tuple(cycles)


@dataclass(frozen=True, slots=True)
class MarkedMap:
    """Validated connected map, including the one-vertex zero-edge case.

    Each vertex must be exactly one rho cycle. ``vertex_count`` is explicit
    so that isolated vertices cannot silently disappear from the input.
    Input sequences are copied to tuples. Construction takes O(n+m).
    """

    alpha: tuple[int, ...]
    rho: tuple[int, ...]
    tail: tuple[int, ...]
    vertex_count: int
    root: int = 0
    _rows: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("alpha", "rho", "tail"):
            try:
                object.__setattr__(self, name, tuple(getattr(self, name)))
            except TypeError as error:
                raise ValueError(f"{name} must be a sequence of integers") from error
        n, size = self.vertex_count, self.dart_count
        if not _is_int(n) or n < 1:
            raise ValueError("vertex_count must be a positive integer")
        if not _is_int(self.root) or not 0 <= self.root < n:
            raise ValueError("root must be a valid vertex ID")
        if size % 2 or len(self.rho) != size or len(self.tail) != size:
            raise ValueError("dart arrays must have the same even length")
        if not size:
            if n != 1:
                raise ValueError("only a singleton can be connected with no darts")
            object.__setattr__(self, "_rows", ((),))
            return
        if n > size:
            raise ValueError("a connected nonempty map cannot have isolated vertices")
        for dart, reverse in enumerate(self.alpha):
            if not _is_int(reverse) or not 0 <= reverse < size or reverse == dart:
                raise ValueError("alpha must be a fixed-point-free involution")
        for dart, reverse in enumerate(self.alpha):
            if self.alpha[reverse] != dart:
                raise ValueError("alpha must be a fixed-point-free involution")
        for vertex in self.tail:
            if not _is_int(vertex) or not 0 <= vertex < n:
                raise ValueError("tail must contain valid vertex IDs")
        rows: list[tuple[int, ...] | None] = [None] * n
        for row in _cycles(self.rho):
            vertex = self.tail[row[0]]
            if rows[vertex] is not None or any(self.tail[d] != vertex for d in row):
                raise ValueError("each vertex must be exactly one rho cycle")
            rows[vertex] = row
        if any(row is None for row in rows):
            raise ValueError("a connected nonempty map cannot have isolated vertices")
        object.__setattr__(self, "_rows", tuple(rows))
        _distances(self)  # Also rejects disconnected maps before any traversal.

    @property
    def dart_count(self) -> int:
        return len(self.alpha)

    @classmethod
    def from_edges(
        cls,
        vertex_count: int,
        edges: Iterable[Sequence[int]],
        *,
        root: int = 0,
        clockwise_darts: Sequence[Sequence[int]] | None = None,
    ) -> MarkedMap:
        """Build a map from edges and optional CLOCKWISE dart rows.

        Edge i=(u,v) has dart 2*i at u and dart 2*i+1 at v. This identifies
        loop incidences and parallel edges unambiguously. Without explicit
        rows, each vertex uses the order its incidences occur in ``edges``;
        that order defines an embedding, which need not be planar.
        """
        if not _is_int(vertex_count) or vertex_count < 1:
            raise ValueError("vertex_count must be a positive integer")
        alpha, tail = [], []
        rows = [[] for _ in range(vertex_count)]
        for edge in edges:
            try:
                u, v = edge
            except (TypeError, ValueError) as error:
                raise ValueError("each edge must contain exactly two endpoints") from error
            if any(not _is_int(x) or not 0 <= x < vertex_count for x in (u, v)):
                raise ValueError("edge endpoints must be valid vertex IDs")
            dart = len(alpha)
            alpha.extend((dart + 1, dart))
            tail.extend((u, v))
            rows[u].append(dart)
            rows[v].append(dart + 1)
        if clockwise_darts is not None:
            if len(clockwise_darts) != vertex_count:
                raise ValueError("one clockwise dart row per vertex is required")
            rows = [tuple(row) for row in clockwise_darts]
            seen = [False] * len(alpha)
            for vertex, row in enumerate(rows):
                for dart in row:
                    if (not _is_int(dart) or not 0 <= dart < len(alpha)
                            or seen[dart] or tail[dart] != vertex):
                        raise ValueError("clockwise rows must contain each outgoing dart once")
                    seen[dart] = True
            if not all(seen):
                raise ValueError("clockwise rows must contain each outgoing dart once")
        rho = [0] * len(alpha)
        for row in rows:
            for i, dart in enumerate(row):
                rho[dart] = row[(i + 1) % len(row)]
        return cls(tuple(alpha), tuple(rho), tuple(tail), vertex_count, root)

    @classmethod
    def from_neighbors(
        cls, clockwise_neighbors: Sequence[Sequence[int]], *, root: int = 0
    ) -> MarkedMap:
        """Build a SIMPLE map from dense clockwise neighbor rows in O(n+m).

        Darts are numbered by flattening the rows in vertex order. Symmetry
        and duplicate incidences are checked by two stable counting passes,
        avoiding hashing, comparison sorting, and repeated row.index calls.
        For primal loops or parallel edges, use ``from_edges`` instead.
        """
        rows = tuple(tuple(row) for row in clockwise_neighbors)
        n = len(rows)
        if not n:
            raise ValueError("at least one vertex is required")
        tail, head, rho = [], [], []
        for vertex, row in enumerate(rows):
            start = len(tail)
            for i, neighbor in enumerate(row):
                if not _is_int(neighbor) or not 0 <= neighbor < n or neighbor == vertex:
                    raise ValueError("simple neighbor rows require valid distinct endpoints")
                tail.append(vertex)
                head.append(neighbor)
                rho.append(start + (i + 1) % len(row))
        size = len(tail)
        if size % 2:
            raise ValueError("neighbor rows must contain both darts of each edge")
        low = [min(u, v) for u, v in zip(tail, head)]
        high = [max(u, v) for u, v in zip(tail, head)]
        ordered = _counting_pass(_counting_pass(range(size), high, n), low, n)
        alpha = [0] * size
        previous = None
        for i in range(0, size, 2):
            d, e = ordered[i], ordered[i + 1]
            key = (low[d], high[d])
            if (key == previous or key != (low[e], high[e])
                    or tail[d] != head[e] or head[d] != tail[e]):
                raise ValueError("neighbor rows must be symmetric and contain no duplicates")
            alpha[d], alpha[e] = e, d
            previous = key
        return cls(tuple(alpha), tuple(rho), tuple(tail), n, root)


def _counting_pass(items: Sequence[int], keys: Sequence[int], size: int) -> list[int]:
    offsets = [0] * size
    for item in items:
        offsets[keys[item]] += 1
    total = 0
    for key in range(size):
        count = offsets[key]
        offsets[key] = total
        total += count
    ordered = [0] * len(items)
    for item in items:
        key = keys[item]
        ordered[offsets[key]] = item
        offsets[key] += 1
    return ordered


def _distances(graph: MarkedMap) -> tuple[int, ...]:
    depths = [-1] * graph.vertex_count
    depths[graph.root] = 0
    queue = [graph.root]
    for vertex in queue:
        for dart in graph._rows[vertex]:
            neighbor = graph.tail[graph.alpha[dart]]
            if depths[neighbor] < 0:
                depths[neighbor] = depths[vertex] + 1
                queue.append(neighbor)
    if len(queue) != graph.vertex_count:
        raise ValueError("map must be connected")
    return tuple(depths)


def _root_tour(graph: MarkedMap, depths: Sequence[int], start: int) -> tuple[int, ...]:
    """Algorithm 1, with suspended Scan continuations on an explicit stack."""
    lower = [depths[graph.tail[graph.alpha[d]]] == depths[graph.tail[d]] - 1
             for d in range(graph.dart_count)]
    order = []
    root_dart = start
    while True:
        stack = [root_dart]
        while stack:
            dart = stack.pop()
            order.append(dart)
            following = graph.rho[dart]
            # Resume this sector after its child, stopping before the next
            # lower dart. At the marked vertex every sector is a singleton.
            if graph.tail[dart] != graph.root and not lower[following]:
                stack.append(following)
            # The reverse of an upward dart starts exactly its child sector.
            if lower[graph.alpha[dart]]:
                stack.append(graph.alpha[dart])
        root_dart = graph.rho[root_dart]
        if root_dart == start:
            break
    if len(order) != graph.dart_count:
        raise AssertionError("sector traversal did not cover all darts")
    return tuple(order)


def _start_dart(graph: MarkedMap, start_dart: int | None) -> int:
    if start_dart is None:
        return graph._rows[graph.root][0]
    if (not _is_int(start_dart) or not 0 <= start_dart < graph.dart_count
            or graph.tail[start_dart] != graph.root):
        raise ValueError("start_dart must belong to the marked vertex")
    return start_dart


def root_tour(graph: MarkedMap, start_dart: int | None = None) -> tuple[int, ...]:
    """Return S_a, emitting every dart once (Algorithm 1 of the PDF)."""
    if not graph.dart_count:
        if start_dart is not None:
            raise ValueError("the singleton has no starting dart")
        return ()
    return _root_tour(graph, _distances(graph), _start_dart(graph, start_dart))


def least_rotation(word: Sequence[int]) -> int:
    """Index of a lexicographically least cyclic rotation, in linear time.

    The two-candidate elimination form of Booth's algorithm. Equal minima
    are interchangeable; no list of all rotations is constructed.
    """
    size = len(word)
    if not size:
        return 0
    left, right, matched = 0, 1, 0
    while left < size and right < size and matched < size:
        a, b = word[(left + matched) % size], word[(right + matched) % size]
        if a == b:
            matched += 1
            continue
        if a > b:
            left += matched + 1
            if left <= right:
                left = right + 1
        else:
            right += matched + 1
            if right <= left:
                right = left + 1
        matched = 0
    return min(left, right)


def _period(word: Sequence[int]) -> int:
    """Smallest positive cyclic token period, using a KMP prefix table."""
    size = len(word)
    if not size:
        return 0
    prefix = [0] * size
    for i in range(1, size):
        j = prefix[i - 1]
        while j and word[i] != word[j]:
            j = prefix[j - 1]
        if word[i] == word[j]:
            j += 1
        prefix[i] = j
    candidate = size - prefix[-1]
    return candidate if size % candidate == 0 else size


@dataclass(frozen=True, slots=True)
class CanonicalResult:
    certificate: tuple[int, ...]
    dart_order: tuple[int, ...]
    depths: tuple[int, ...]
    token_period: int
    symmetry_order: int

    def automorphism_generator(self) -> tuple[int, ...]:
        """Permutation mapping input dart d to output[d] (PDF Prop. 7.1)."""
        size = len(self.dart_order)
        if not size:
            return ()
        shift = self.token_period // 3
        image = [0] * size
        for i, dart in enumerate(self.dart_order):
            image[dart] = self.dart_order[(i + shift) % size]
        return tuple(image)


def canonicalize(graph: MarkedMap, *, start_dart: int | None = None) -> CanonicalResult:
    """Algorithm 2 and Prop. 7.1; compare ``.certificate`` for isomorphism.

    ``start_dart`` can be any marked-vertex dart. It affects only the witness
    in symmetric maps, never the certificate. Entire result objects contain
    input-specific witnesses and depths and are NOT isomorphism keys.
    """
    size = graph.dart_count
    if not size:
        if start_dart is not None:
            raise ValueError("the singleton has no starting dart")
        return CanonicalResult((), (), (0,), 0, 1)
    depths = _distances(graph)
    order = _root_tour(graph, depths, _start_dart(graph, start_dart))
    positions = [0] * size
    for i, dart in enumerate(order):
        positions[dart] = i
    word = []
    for i, dart in enumerate(order):
        word.extend((int(graph.tail[dart] != graph.root),
                     2 + (positions[graph.alpha[dart]] - i) % size,
                     2 + (positions[graph.rho[dart]] - i) % size))
    offset = least_rotation(word)
    if offset % 3 or word[offset] != 0:
        raise AssertionError("minimum must start at a marked dart record")
    certificate = tuple(word[offset:] + word[:offset])
    shift = offset // 3
    canonical_order = order[shift:] + order[:shift]
    period = _period(certificate)
    return CanonicalResult(certificate, canonical_order, depths, period, 3 * size // period)


def canonical_certificate(graph: MarkedMap) -> tuple[int, ...]:
    """Return just the exact isomorphism key C(M)."""
    return canonicalize(graph).certificate


def decode_certificate(certificate: Sequence[int]) -> MarkedMap:
    """Reconstruct a marked map from its records, without a sector traversal.

    Checks the reconstructed map and root flags. Accepts any valid aligned
    record encoding; it does not require that the supplied word is minimal.
    """
    word = tuple(certificate)
    if not word:
        return MarkedMap((), (), (), 1)
    if len(word) % 3 or any(not _is_int(x) for x in word):
        raise ValueError("certificate must contain three integer fields per dart")
    size = len(word) // 3
    alpha, rho, flags = [], [], []
    for i in range(size):
        flag, reverse, following = word[3 * i:3 * i + 3]
        if flag not in (0, 1) or not 2 <= reverse < size + 2 or not 2 <= following < size + 2:
            raise ValueError("invalid marker or relative dart offset")
        flags.append(flag)
        alpha.append((i + reverse - 2) % size)
        rho.append((i + following - 2) % size)
    rows = _cycles(rho)
    tail = [0] * size
    root = None
    for vertex, row in enumerate(rows):
        if any(flags[d] == 0 for d in row):
            if root is not None or any(flags[d] != 0 for d in row):
                raise ValueError("zero flags must mark exactly one entire vertex")
            root = vertex
        for dart in row:
            tail[dart] = vertex
    if root is None:
        raise ValueError("missing marked vertex")
    return MarkedMap(tuple(alpha), tuple(rho), tuple(tail), len(rows), root)


@dataclass(frozen=True, slots=True)
class Isomorphism:
    """Explicit image arrays: darts[d] and vertices[v] in the target map."""

    darts: tuple[int, ...]
    vertices: tuple[int, ...]


def find_isomorphism(left: MarkedMap, right: MarkedMap) -> Isomorphism | None:
    """Return a clockwise, marked isomorphism, or None, in O(n+m)."""
    if left.dart_count != right.dart_count or left.vertex_count != right.vertex_count:
        return None
    a, b = canonicalize(left), canonicalize(right)
    if a.certificate != b.certificate:
        return None
    if not left.dart_count:
        return Isomorphism((), (0,))
    darts = [0] * left.dart_count
    vertices = [0] * left.vertex_count
    for d, e in zip(a.dart_order, b.dart_order):
        darts[d] = e
        vertices[left.tail[d]] = right.tail[e]
    return Isomorphism(tuple(darts), tuple(vertices))


def marked_dual(primal: MarkedMap, outer_dart: int | None) -> MarkedMap:
    """Construct the marked embedded dual in O(n+m) (PDF Section 1.1).

    ``primal.root`` is ignored. ``outer_dart`` selects the outer face as its
    cycle of phi = rho_inverse o alpha. The same dart IDs identify primal
    and dual edge incidences. The supplied primal must be a plane/spherical
    embedding; its Euler characteristic is checked. Loops, bridges, repeated
    boundary vertices and parallel edges are supported.
    """
    size = primal.dart_count
    if not size:
        if outer_dart is not None:
            raise ValueError("the singleton outer face must use outer_dart=None")
        return MarkedMap((), (), (), 1)
    if not _is_int(outer_dart) or not 0 <= outer_dart < size:
        raise ValueError("an explicit outer-face dart is required")
    inverse = [0] * size
    for dart, successor in enumerate(primal.rho):
        inverse[successor] = dart
    phi = tuple(inverse[reverse] for reverse in primal.alpha)
    faces = _cycles(phi)
    if primal.vertex_count - size // 2 + len(faces) != 2:
        raise ValueError("primal rotation system is not a plane embedding (Euler characteristic != 2)")
    face_of = [0] * size
    for face, row in enumerate(faces):
        for dart in row:
            face_of[dart] = face
    return MarkedMap(primal.alpha, phi, tuple(face_of), len(faces), face_of[outer_dart])


def canonicalize_shape(
    clockwise_neighbors: Sequence[Sequence[int]], *, outer_edge: Sequence[int] | None
) -> CanonicalResult:
    """Algorithm 3 for a simple plane shape graph.

    ``outer_edge=(u,v)`` selects the face containing outgoing dart u->v in
    phi = rho_inverse o alpha, not both faces incident to the undirected
    edge. Supply it explicitly; rotations alone cannot identify the exterior.
    For multigraphs use ``canonicalize(marked_dual(primal, outer_dart))``.
    The result's dart IDs follow the flattened primal neighbor rows; depths
    are distances between dual vertices (primal faces).
    """
    primal = MarkedMap.from_neighbors(clockwise_neighbors)
    if not primal.dart_count:
        if outer_edge is not None:
            raise ValueError("the singleton outer face must use outer_edge=None")
        return canonicalize(marked_dual(primal, None))
    try:
        u, v = outer_edge
    except (TypeError, ValueError) as error:
        raise ValueError("outer_edge must be an explicitly supplied directed edge (u,v)") from error
    if any(not _is_int(x) or not 0 <= x < primal.vertex_count for x in (u, v)):
        raise ValueError("outer_edge endpoints must be valid vertex IDs")
    dart = next((d for d in primal._rows[u] if primal.tail[primal.alpha[d]] == v), None)
    if dart is None:
        raise ValueError("outer_edge is not an edge of the graph")
    return canonicalize(marked_dual(primal, dart))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="JSON file, or - for stdin")
    args = parser.parse_args()
    try:
        data = json.load(sys.stdin) if args.input == "-" else json.loads(Path(args.input).read_text())
        if not isinstance(data, dict):
            raise ValueError("input must be a JSON object")
        if "rotation" in data:
            result = canonicalize_shape(data["rotation"], outer_edge=data.get("outer_edge"))
        else:
            graph = MarkedMap(data["alpha"], data["rho"], data["tail"], data["vertex_count"], data.get("root", 0))
            if "outer_dart" in data:
                graph = marked_dual(graph, data["outer_dart"])
            result = canonicalize(graph)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    json.dump({"certificate": result.certificate, "dart_order": result.dart_order,
               "depths": result.depths, "token_period": result.token_period,
               "symmetry_order": result.symmetry_order,
               "automorphism_generator": result.automorphism_generator()}, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    _main()
