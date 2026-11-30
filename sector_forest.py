#!/usr/bin/env python3
"""Linear-time canonicalization of connected marked combinatorial maps.

Python 3.10+, standard library only. Optional C acceleration is built with
``python build_sector_forest_native.py``. Set SECTOR_FOREST_PYTHON_ONLY=1
to force Python execution. Darts and vertices use dense zero-based IDs;
rho is clockwise successor, alpha reverses darts, and tail identifies vertices.

Use canonical_certificate for certificates, canonicalize for certificates and
automorphisms, and canonicalize_shape for simple plane graphs with an explicit
directed outer edge. The JSON CLI accepts a file path or - for stdin.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Iterable, Sequence


_native = None
if os.environ.get("SECTOR_FOREST_PYTHON_ONLY") != "1":
    try:
        import _sector_forest_native as _native
    except ImportError:
        pass
    if _native is not None:
        # Do not silently execute a binary built from older kernel sources.
        import hashlib
        try:
            _source_bytes = (Path(__file__).with_name("_sector_forest_native.c").read_bytes()
                             + Path(__file__).with_name("sector_forest_native_abi.h").read_bytes())
            if getattr(_native, "SOURCE_SHA256", None) != hashlib.sha256(_source_bytes).hexdigest():
                _native = None
            del _source_bytes
        except OSError:
            _native = None


def _is_int(value: object) -> bool:
    # Preserve support for int subclasses and rejection of bool, with one
    # fast check for the ordinary dense integer arrays used by the algorithm.
    return type(value) is int or (isinstance(value, int) and not isinstance(value, bool))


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


class _NativeMapStorage:
    # Derived native adjacency is excluded from dataclass serialization.
    __slots__ = ("_native_data",)


@dataclass(frozen=True, slots=True)
class MarkedMap(_NativeMapStorage):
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
    _rows_data: tuple[tuple[int, ...], ...] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_native_data", None)
        for name in ("alpha", "rho", "tail"):
            try:
                object.__setattr__(self, name, tuple(getattr(self, name)))
            except TypeError as error:
                raise ValueError(f"{name} must be a sequence of integers") from error
        alpha, rho, tail = self.alpha, self.rho, self.tail
        n, size = self.vertex_count, len(alpha)
        if not _is_int(n) or n < 1:
            raise ValueError("vertex_count must be a positive integer")
        if not _is_int(self.root) or not 0 <= self.root < n:
            raise ValueError("root must be a valid vertex ID")
        if size % 2 or len(self.rho) != size or len(self.tail) != size:
            raise ValueError("dart arrays must have the same even length")
        if not size:
            if n != 1:
                raise ValueError("only a singleton can be connected with no darts")
            object.__setattr__(self, "_rows_data", ((),))
            return
        if n > size:
            raise ValueError("a connected nonempty map cannot have isolated vertices")
        for dart, reverse in enumerate(alpha):
            if (not _is_int(reverse) or not 0 <= reverse < size or reverse == dart
                    or alpha[reverse] != dart):
                raise ValueError("alpha must be a fixed-point-free involution")
        for vertex in tail:
            if not _is_int(vertex) or not 0 <= vertex < n:
                raise ValueError("tail must contain valid vertex IDs")
        rows: list[tuple[int, ...] | None] = [None] * n
        for row in _cycles(rho):
            vertex = tail[row[0]]
            if rows[vertex] is not None or any(tail[d] != vertex for d in row):
                raise ValueError("each vertex must be exactly one rho cycle")
            rows[vertex] = row
        if any(row is None for row in rows):
            raise ValueError("a connected nonempty map cannot have isolated vertices")
        object.__setattr__(self, "_rows_data", tuple(rows))
        _distances(self)  # Also rejects disconnected maps before any traversal.

    @classmethod
    def _from_validated_arrays(cls, alpha, rho, tail, rows, root) -> MarkedMap:
        """Reuse arrays whose structural axioms follow from their builder.

        marked_dual inherits connectedness from its validated primal.
        from_neighbors checks input values, incidences, root and isolated
        vertices before this call, and checks connectedness immediately after.
        External array inputs continue through the full public constructor.
        """
        graph = object.__new__(cls)
        assign = object.__setattr__
        assign(graph, "alpha", alpha)
        assign(graph, "rho", rho)
        assign(graph, "tail", tail)
        assign(graph, "vertex_count", len(rows))
        assign(graph, "root", root)
        assign(graph, "_rows_data", rows)
        assign(graph, "_native_data", None)
        return graph

    def __getstate__(self):
        # Native adjacency is derived storage and need not be serialized.
        return [self.alpha, self.rho, self.tail, self.vertex_count, self.root, self._rows]

    def __setstate__(self, state):
        for name, value in zip(("alpha", "rho", "tail", "vertex_count", "root", "_rows_data"), state):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_native_data", None)

    @property
    def _rows(self):
        rows = self._rows_data
        if rows is None:
            # MarkedDual has already enumerated these cycles in C. Box them
            # only when a caller needs Python rows; canonicalization consumes
            # the same native cycles directly and never needs this copy.
            rows = (_native.rows_prepared(self._native_data) if _native is not None
                    else _cycles(self.rho))
            object.__setattr__(self, "_rows_data", rows)
        return rows

    _from_derived_dual = _from_validated_arrays  # Previous private spelling.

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

        Darts are numbered by flattening the rows in vertex order. Up to 16
        vertices, a bounded dense incidence table pairs reverse darts; larger
        inputs use two stable counting passes. Both paths check symmetry and
        duplicate incidences without hashing or repeated row.index calls.
        The fixed dense cutoff preserves O(n+m) bounds. For primal loops or
        parallel edges, use ``from_edges`` instead.
        """
        rows = tuple(tuple(row) for row in clockwise_neighbors)
        n = len(rows)
        if not n:
            raise ValueError("at least one vertex is required")
        if not _is_int(root) or not 0 <= root < n:
            raise ValueError("root must be a valid vertex ID")
        tail, head, rho = [], [], []
        dart_rows = []
        # A simple graph on <=16 vertices has at most 240 darts. Thus 255
        # is an unambiguous missing-incidence sentinel in the bounded table.
        incidence = bytearray(b"\xff" * (n * n)) if n <= 16 else None
        for vertex, row in enumerate(rows):
            start = len(tail)
            degree = len(row)
            incidence_base = vertex * n if incidence is not None else 0
            if not degree and n > 1:
                raise ValueError("a connected nonempty map cannot have isolated vertices")
            for i, neighbor in enumerate(row):
                if ((type(neighbor) is not int and not _is_int(neighbor))
                        or not 0 <= neighbor < n or neighbor == vertex):
                    raise ValueError("simple neighbor rows require valid distinct endpoints")
                if incidence is not None:
                    index = incidence_base + neighbor
                    if incidence[index] != 255:
                        raise ValueError("neighbor rows must contain no duplicates")
                    incidence[index] = start + i
            tail.extend([vertex] * degree)
            head.extend(row)
            dart_rows.append(tuple(range(start, start + degree)))
            if degree:
                rho.extend(range(start + 1, start + degree))
                rho.append(start)
        size = len(tail)
        if size % 2:
            raise ValueError("neighbor rows must contain both darts of each edge")
        if incidence is not None:
            # Each reverse lookup key is head[d]*n+tail[d] <=255. Packed
            # byte multiplication/addition cannot carry between lanes, so
            # this batches the same lookup without a Python loop per dart.
            keys = (int.from_bytes(bytes(head), "little") * n
                    + int.from_bytes(bytes(tail), "little")).to_bytes(size, "little")
            paired = keys.translate(bytes(incidence) + b"\xff" * (256 - n * n))
            if 255 in paired:
                raise ValueError("neighbor rows must be symmetric")
            alpha = tuple(paired)
        else:
            low = [u if u < v else v for u, v in zip(tail, head)]
            high = [v if u < v else u for u, v in zip(tail, head)]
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
            alpha = tuple(alpha)
        if cls is not MarkedMap:
            # Preserve subclass initialization/validation behavior.
            return cls(alpha, tuple(rho), tuple(tail), n, root)
        graph = cls._from_validated_arrays(alpha, tuple(rho), tuple(tail), tuple(dart_rows), root)
        _distances(graph)
        return graph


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
    alpha, tail, rows = graph.alpha, graph.tail, graph._rows
    n, root = graph.vertex_count, graph.root
    depths = [-1] * n
    depths[root] = 0
    queue = [root]
    for vertex in queue:
        next_depth = depths[vertex] + 1
        for dart in rows[vertex]:
            neighbor = tail[alpha[dart]]
            if depths[neighbor] < 0:
                depths[neighbor] = next_depth
                queue.append(neighbor)
    if len(queue) != n:
        raise ValueError("map must be connected")
    return tuple(depths)


def _distances_and_lower(graph: MarkedMap):
    """Algorithms 2.4--2.5 in one adjacency scan, with identical BFS depths.

    When scanning v, an undiscovered neighbor has depth delta(v)+1; every
    already discovered neighbor has its final BFS depth. Thus lower darts
    can be marked immediately, without rescanning all dart endpoints.
    """
    alpha, tail, rows = graph.alpha, graph.tail, graph._rows
    n, root = graph.vertex_count, graph.root
    depths = [-1] * n
    depths[root] = 0
    lower = [False] * len(alpha)
    queue = [root]
    for vertex in queue:
        previous = depths[vertex] - 1
        following = previous + 2
        for dart in rows[vertex]:
            neighbor = tail[alpha[dart]]
            level = depths[neighbor]
            if level < 0:
                depths[neighbor] = following
                queue.append(neighbor)
            elif level == previous:
                lower[dart] = True
    if len(queue) != n:
        raise ValueError("map must be connected")
    return tuple(depths), lower


def _root_tour(graph: MarkedMap, depths: Sequence[int], start: int, lower=None) -> tuple[int, ...]:
    """Algorithm 1, with suspended Scan continuations on an explicit stack."""
    alpha, rho, tail, root = graph.alpha, graph.rho, graph.tail, graph.root
    size = len(alpha)
    if lower is None:
        lower = [depths[tail[alpha[d]]] == depths[tail[d]] - 1 for d in range(size)]
    order = []
    stack = []
    root_dart = start
    while True:
        # Scan(root_dart) is a singleton sector. Descendants have positive
        # depth, so their Scan loops need no repeated marked-vertex check.
        order.append(root_dart)
        dart = alpha[root_dart]
        if lower[dart]:
            while True:
                order.append(dart)
                following = rho[dart]
                reverse = alpha[dart]
                if lower[reverse]:
                    if not lower[following]:
                        stack.append(following)
                    dart = reverse
                elif not lower[following]:
                    dart = following
                elif stack:
                    dart = stack.pop()
                else:
                    break
        root_dart = rho[root_dart]
        if root_dart == start:
            break
    if len(order) != size:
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
    if not graph.alpha:
        if start_dart is not None:
            raise ValueError("the singleton has no starting dart")
        return ()
    depths, lower = _distances_and_lower(graph)
    return _root_tour(graph, depths, _start_dart(graph, start_dart), lower)


def least_rotation(word: Sequence[int]) -> int:
    """Index of a lexicographically least cyclic rotation, in linear time.

    The two-candidate elimination form of Booth's algorithm. Equal minima
    are interchangeable; no list of all rotations is constructed.
    """
    size = len(word)
    if not size:
        return 0
    # The same candidate eliminations and tie choices as the original Booth
    # loop. Doubling the input removes two modulo operations per comparison.
    doubled = tuple(word) * 2
    left, right, matched = 0, 1, 0
    while left < size and right < size and matched < size:
        a, b = doubled[left + matched], doubled[right + matched]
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


def _least_byte_rotation(word: bytearray) -> int:
    """Return the first minimum's index; keep the complete-word API below."""
    return _minimum_byte_word(word)[0]


def _minimum_byte_word(word: bytearray):
    """The same full-word minimum, with single-byte integer storage.

    Only used for the exact tokens of (4.1), when they fit in a byte. A fixed
    <=128-token specialization compares complete rotations in native byte
    comparisons. Its work is <=128*length, hence still O(length); longer
    words use Booth's linear candidate elimination. bytes.find batches only
    eliminations of first tokens greater than the minimum, as in Lemma 4.1.
    Equal minima retain the first index. No sector summaries replace tokens.
    """
    size = len(word)
    doubled = bytes(word) * 2
    marker = b"\x00"  # Formula (4.1): the full word always has a root marker.
    left = doubled.find(marker, 0, size)
    right = doubled.find(marker, left + 1, size)
    if right < 0:
        return left, doubled[left:left + size]
    if size <= 128:
        # The cutoff is an absolute constant, independent of graph size.
        # Full byte comparisons replace Python-level token comparisons.
        best = doubled[left:left + size]
        while right >= 0:
            candidate = doubled[right:right + size]
            if candidate < best:
                left, best = right, candidate
            right = doubled.find(marker, right + 1, size)
        return left, best
    matched = 1  # Both candidate first tokens already equal the minimum.
    while left < size and right < size and matched < size:
        a, b = doubled[left + matched], doubled[right + matched]
        if a == b:
            matched += 1
            continue
        if a > b:
            left += matched + 1
            if left <= right:
                left = right + 1
            left = doubled.find(marker, left, size)
            if left < 0:
                left = size
        else:
            right += matched + 1
            if right <= left:
                right = left + 1
            right = doubled.find(marker, right, size)
            if right < 0:
                right = size
        matched = 1
    offset = min(left, right)
    return offset, doubled[offset:offset + size]


def _byte_encoding_constants(size: int):
    """Fixed-alphabet constants, never graph data or computed certificates."""
    # One batch for BOTH permutation fields, with the same position indices
    # repeated for the second field. Arithmetic remains independent per lane.
    ones = int.from_bytes(b"\x01\x00" * (2 * size), "little")
    indices = bytearray(4 * size)
    indices[::2] = bytes(range(size)) * 2
    return (bytes(256 - size), size * ones - int.from_bytes(indices, "little"),
            (32768 - size) * ones, ones << 15, ones * 2)


# Bounded, immutable arithmetic tables, analogous to an integer token alphabet.
# Each map is still traversed and encoded anew. Larger maps use ordinary ints.
_BYTE_ENCODING = tuple(_byte_encoding_constants(n) if 16 <= n < 255 and n % 2 == 0 else None
                       for n in range(255))


def _byte_word(alpha, rho, tail, root, order, positions, size):
    """Batch formula (4.1) using native byte gathers and 16-bit integer lanes.

    For lane i, x=pos(image(d_i))-i+size lies in [1,2*size-1]. Its result
    is x-size if x>=size, otherwise x, then +2: precisely the PDF's modulo.
    Biasing each 16-bit lane prevents inter-lane borrow. Bit 15 detects
    x>=size; multiplying these independent 0/1 flags by size subtracts size
    exactly where required. size<=254 prevents carry between lanes. These
    are bounded-width operations, preserving the O(n+m) word-operation bound.
    """
    padding, bias, threshold, high_bits, twos = _BYTE_ENCODING[size]
    ordering = bytes(order)
    ranks = bytes(positions) + padding
    flags = bytearray(b"\x01" * 256)
    flags[root] = 0
    word = bytearray(3 * size)
    word[::3] = ordering.translate(bytes(tail) + padding).translate(flags)
    lanes = bytearray(4 * size)
    lanes[::2] = (ordering.translate(bytes(alpha) + padding).translate(ranks)
                  + ordering.translate(bytes(rho) + padding).translate(ranks))
    values = int.from_bytes(lanes, "little") + bias
    values -= (((values + threshold) & high_bits) >> 15) * size
    relative = (values + twos).to_bytes(4 * size, "little")[::2]
    word[1::3] = relative[:size]
    word[2::3] = relative[size:]
    return word


def _period(word: Sequence[int]) -> int:
    """Smallest positive cyclic token period, using a KMP prefix table."""
    size = len(word)
    if not size:
        return 0
    prefix = [0] * size
    for i in range(1, size):
        token = word[i]
        j = prefix[i - 1]
        while j and token != word[j]:
            j = prefix[j - 1]
        if token == word[j]:
            j += 1
        prefix[i] = j
    candidate = size - prefix[-1]
    return candidate if size % candidate == 0 else size


def _byte_period(word: Sequence[int]) -> int:
    """Exact positive cyclic token period for the bounded byte-word path.

    A shift p preserves the whole word exactly when it occurs at offset p
    in word+word. The first occurrence after zero is therefore the smallest
    cyclic period, including len(word) for a primitive word. This uses the
    same full tokens as Proposition 7.1. Callers bound length by 3*254, so
    even a quadratic native search costs at most 762*length operations;
    unbounded inputs retain the linear prefix-table algorithm above.
    """
    if not word:
        return 0
    data = bytes(word)
    return (data + data).find(data, 1)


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
    size = len(graph.alpha)
    if not size:
        if start_dart is not None:
            raise ValueError("the singleton has no starting dart")
        return CanonicalResult((), (), (0,), 0, 1)
    return _canonical_data(graph, start_dart, full_result=True)


def _canonical_data(graph: MarkedMap, start_dart: int | None, *, full_result=False, with_order=False):
    """Algorithm 2, optionally returning the Proposition 7.1 metadata too.

    Keep the exact minimum byte word already compared by the rotation routine
    instead of rebuilding it from slices or from the boxed tuple certificate.
    All callers execute the same BFS, Scan, encoding and full-word minimum.
    Isomorphism witnesses need the aligned order but no period computation.
    """
    size = len(graph.alpha)
    if _native is not None:
        mode = 1 if full_result else 2 if with_order else 0
        if graph._native_data is not None:
            start = -1 if start_dart is None else _start_dart(graph, start_dart)
            result = _native.canonical_prepared(graph._native_data, start, mode)
        else:
            result = _native.canonical(graph.alpha, graph.rho, graph.tail, graph.vertex_count,
                                       graph.root, _start_dart(graph, start_dart), mode)
        return CanonicalResult(*result) if full_result else result
    depths, lower = _distances_and_lower(graph)
    order = _root_tour(graph, depths, _start_dart(graph, start_dart), lower)
    alpha, rho, tail, root = graph.alpha, graph.rho, graph.tail, graph.root
    positions = [0] * size
    for i, dart in enumerate(order):
        positions[dart] = i
    # This stores precisely the integer tokens of (4.1); bytearray indexing
    # still returns integers. Larger maps keep the unrestricted integer path.
    if 16 <= size < 255:
        word = _byte_word(alpha, rho, tail, root, order, positions, size)
    else:
        word = bytearray() if size < 255 else []
        for i, dart in enumerate(order):
            # Exactly formula (4.1), without temporary record tuples.
            word.append(0 if tail[dart] == root else 1)
            word.append(2 + (positions[alpha[dart]] - i) % size)
            word.append(2 + (positions[rho[dart]] - i) % size)
    if size < 255:
        offset, minimum = _minimum_byte_word(word)
        certificate = tuple(minimum)
    else:
        offset = least_rotation(word)
        minimum = None
        certificate = tuple(word[offset:] + word[:offset]) if offset else tuple(word)
    if offset % 3 or word[offset] != 0:
        raise AssertionError("minimum must start at a marked dart record")
    if not full_result and not with_order:
        return certificate
    shift = offset // 3
    canonical_order = order[shift:] + order[:shift] if shift else order
    if not full_result:
        return certificate, canonical_order
    period = _byte_period(minimum) if minimum is not None else _period(certificate)
    return CanonicalResult(certificate, canonical_order, depths, period, 3 * size // period)


def canonical_certificate(graph: MarkedMap) -> tuple[int, ...]:
    """Return C(M), stopping at Algorithm 2's return statement.

    The same BFS/tour/encoding/minimum is shared with canonicalize. The
    optional Proposition 7.1 period and witness rotation are not requested.
    """
    if _native is not None:
        handle = graph._native_data
        if handle is not None:
            return _native.canonical_prepared(handle, -1, 0)
    if not graph.alpha:
        return ()
    return _canonical_data(graph, None)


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
    size = len(left.alpha)
    if size != len(right.alpha) or left.vertex_count != right.vertex_count:
        return None
    if not size:
        return Isomorphism((), (0,))
    left_code, left_order = _canonical_data(left, None, with_order=True)
    right_code, right_order = _canonical_data(right, None, with_order=True)
    if left_code != right_code:
        return None
    darts = [0] * size
    vertices = [0] * left.vertex_count
    for d, e in zip(left_order, right_order):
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
    alpha = primal.alpha
    size = len(alpha)
    if not size:
        if outer_dart is not None:
            raise ValueError("the singleton outer face must use outer_dart=None")
        return MarkedMap((), (), (), 1)
    if not _is_int(outer_dart) or not 0 <= outer_dart < size:
        raise ValueError("an explicit outer-face dart is required")
    if _native is not None:
        return _native.dual_map(MarkedMap, alpha, primal.rho, primal.vertex_count, outer_dart)
    # phi = rho_inverse o alpha. Since alpha is its own inverse,
    # phi[alpha[rho[d]]] = d; fill this identical permutation in one pass.
    phi = [0] * size
    for dart, successor in enumerate(primal.rho):
        phi[alpha[successor]] = dart
    phi = tuple(phi)
    # alpha and rho are already validated permutations. Their composition is
    # necessarily a permutation too; enumerate its cycles and assign their
    # vertex IDs together, avoiding a redundant type/permutation scan.
    face_of = [-1] * size
    faces = []
    for start in range(size):
        if face_of[start] >= 0:
            continue
        face = len(faces)
        row = []
        dart = start
        while True:
            face_of[dart] = face
            row.append(dart)
            dart = phi[dart]
            if dart == start:
                break
        faces.append(tuple(row))
    faces = tuple(faces)
    if primal.vertex_count - size // 2 + len(faces) != 2:
        raise ValueError("primal rotation system is not a plane embedding (Euler characteristic != 2)")
    # Reuse the face cycles just computed instead of discovering/validating
    # them again. The dual construction itself establishes all map axioms.
    return MarkedMap._from_validated_arrays(alpha, phi, tuple(face_of), faces, face_of[outer_dart])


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
    if not primal.alpha:
        if outer_edge is not None:
            raise ValueError("the singleton outer face must use outer_edge=None")
        return canonicalize(marked_dual(primal, None))
    try:
        u, v = outer_edge
    except (TypeError, ValueError) as error:
        raise ValueError("outer_edge must be an explicitly supplied directed edge (u,v)") from error
    n = primal.vertex_count
    if not _is_int(u) or not _is_int(v) or not 0 <= u < n or not 0 <= v < n:
        raise ValueError("outer_edge endpoints must be valid vertex IDs")
    alpha, tail = primal.alpha, primal.tail
    for dart in primal._rows[u]:
        if tail[alpha[dart]] == v:
            return canonicalize(marked_dual(primal, dart))
    raise ValueError("outer_edge is not an edge of the graph")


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
