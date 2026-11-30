"""Independent canonicalization, validation and native/Python regression tests."""
from dataclasses import replace
from itertools import permutations, product
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest
import sector_forest as sector_module

from sector_forest import (
    MarkedMap, canonical_certificate, canonicalize, canonicalize_shape,
    decode_certificate, find_isomorphism, least_rotation, marked_dual, root_tour,
)
from tests.reference import REFERENCE_SHA256, reference as frozen
from sector_forest import _byte_word, _distances_and_lower, _least_byte_rotation, _byte_period


HERE = Path(__file__).resolve().parents[1]


def exact_result(result):
    return (result.certificate, result.dart_order, result.depths,
            result.token_period, result.symmetry_order, result.automorphism_generator())


def reference_map(graph):
    return frozen.MarkedMap(graph.alpha, graph.rho, graph.tail, graph.vertex_count, graph.root)


def permutation_cycles(permutation):
    remaining = set(range(len(permutation)))
    rows = []
    while remaining:
        start = min(remaining)
        row, dart = [], start
        while dart in remaining:
            remaining.remove(dart)
            row.append(dart)
            dart = permutation[dart]
        rows.append(tuple(row))
    return rows


def literal_root_tour(graph, start):
    """Literal recursive Algorithm 1; used only on small inputs.

    Depths use independent Floyd--Warshall, rather than the production BFS.
    """
    n = graph.vertex_count
    distances = [[0 if u == v else n + 1 for v in range(n)] for u in range(n)]
    for d, a in enumerate(graph.alpha):
        u, v = graph.tail[d], graph.tail[a]
        distances[u][v] = min(distances[u][v], 1)
    for k in range(n):
        for u in range(n):
            for v in range(n):
                distances[u][v] = min(distances[u][v], distances[u][k] + distances[k][v])
    depth = distances[graph.root]
    lower = {d for d in range(graph.dart_count)
             if depth[graph.tail[graph.alpha[d]]] == depth[graph.tail[d]] - 1}
    order = []

    def scan(p):
        dart = p
        while True:
            order.append(dart)
            if depth[graph.tail[graph.alpha[dart]]] == depth[graph.tail[dart]] + 1:
                scan(graph.alpha[dart])
            dart = graph.rho[dart]
            if graph.tail[p] == graph.root or dart in lower:
                return

    dart = start
    while True:
        scan(dart)
        dart = graph.rho[dart]
        if dart == start:
            return tuple(order), tuple(depth)


def relation_code(graph, start, marked=None):
    """Independent rooted BFS of the two dart relations, with absolute IDs.

    This oracle uses neither sector traversal nor relative-position tokens.
    A root dart determines an isomorphism of a connected relational map.
    """
    if marked is None:
        marked = {d for d, v in enumerate(graph.tail) if v == graph.root}
    order, rank = [start], {start: 0}
    for dart in order:
        for image in (graph.alpha[dart], graph.rho[dart]):
            if image not in rank:
                rank[image] = len(order)
                order.append(image)
    return tuple((rank[graph.alpha[d]], rank[graph.rho[d]], d in marked) for d in order)


def oracle_key_and_group_order(graph):
    if not graph.dart_count:
        return (), 1
    codes = [relation_code(graph, d) for d, v in enumerate(graph.tail) if v == graph.root]
    best = min(codes)
    return best, codes.count(best)


def propagation_isomorphisms(left, right):
    """Exhaust all forced alpha/rho-commuting bijections; no certificates."""
    if (left.dart_count, left.vertex_count) != (right.dart_count, right.vertex_count):
        return []
    if not left.dart_count:
        return [()]
    source = next(d for d, v in enumerate(left.tail) if v == left.root)
    results = []
    for target, vertex in enumerate(right.tail):
        if vertex != right.root:
            continue
        image, inverse, queue = {source: target}, {target: source}, [source]
        valid = True
        for dart in queue:
            mapped = image[dart]
            if (left.tail[dart] == left.root) != (right.tail[mapped] == right.root):
                valid = False
                break
            for a, b in ((left.alpha[dart], right.alpha[mapped]),
                         (left.rho[dart], right.rho[mapped])):
                if a in image:
                    if image[a] != b:
                        valid = False
                        break
                elif b in inverse:
                    valid = False
                    break
                else:
                    image[a], inverse[b] = b, a
                    queue.append(a)
            if not valid:
                break
        if valid and len(image) == left.dart_count:
            results.append(tuple(image[d] for d in range(left.dart_count)))
    return results


def renamed(graph, rng):
    darts, vertices = list(range(graph.dart_count)), list(range(graph.vertex_count))
    rng.shuffle(darts)
    rng.shuffle(vertices)
    alpha, rho, tail = ([0] * graph.dart_count for _ in range(3))
    for d, e in enumerate(darts):
        alpha[e], rho[e], tail[e] = darts[graph.alpha[d]], darts[graph.rho[d]], vertices[graph.tail[d]]
    return MarkedMap(alpha, rho, tail, graph.vertex_count, vertices[graph.root]), tuple(darts)


def pairings(items):
    if not items:
        yield ()
        return
    first = items[0]
    for i in range(1, len(items)):
        for rest in pairings(items[1:i] + items[i + 1:]):
            yield ((first, items[i]),) + rest


def connected(alpha, rho):
    seen, queue = {0}, [0]
    for d in queue:
        for e in (alpha[d], rho[d]):
            if e not in seen:
                seen.add(e)
                queue.append(e)
    return len(seen) == len(alpha)


class MapAssertions:
    def assert_witness(self, left, right, image):
        self.assertEqual(sorted(image), list(range(right.dart_count)))
        for d, e in enumerate(image):
            self.assertEqual(image[left.alpha[d]], right.alpha[e])
            self.assertEqual(image[left.rho[d]], right.rho[e])
            self.assertEqual(left.tail[d] == left.root, right.tail[e] == right.root)

    def assert_result(self, graph):
        result = canonicalize(graph)
        self.assertEqual(exact_result(result), exact_result(frozen.canonicalize(reference_map(graph))))
        self.assertEqual(sorted(result.dart_order), list(range(graph.dart_count)))
        self.assertEqual(len(result.certificate), 3 * graph.dart_count)
        key, group_order = oracle_key_and_group_order(graph)
        self.assertEqual(result.symmetry_order, group_order)
        generator = result.automorphism_generator()
        self.assert_witness(graph, graph, generator)
        if graph.dart_count:
            self.assertEqual(result.token_period % 3, 0)
            self.assertEqual(graph.dart_count % group_order, 0)
            self.assertEqual(sum(v == graph.root for v in graph.tail) % group_order, 0)
            # Check the generator's order and all generated group elements.
            power = tuple(range(graph.dart_count))
            generated = set()
            for _ in range(group_order):
                generated.add(power)
                power = tuple(generator[d] for d in power)
            self.assertEqual(power, tuple(range(graph.dart_count)))
            self.assertEqual(len(generated), group_order)
            self.assertEqual(generated, set(propagation_isomorphisms(graph, graph)))
        restored = decode_certificate(result.certificate)
        self.assertEqual(canonical_certificate(restored), result.certificate)
        witness = find_isomorphism(graph, restored)
        self.assertIsNotNone(witness)
        self.assert_witness(graph, restored, witness.darts)
        self.assertEqual(witness.vertices[graph.root], restored.root)
        self.assertEqual(sorted(witness.vertices), list(range(restored.vertex_count)))
        for d, e in enumerate(witness.darts):
            self.assertEqual(witness.vertices[graph.tail[d]], restored.tail[e])
        return result


class SectorForestTests(MapAssertions, unittest.TestCase):
    def test_native_byte_period_is_the_exact_cyclic_token_period(self):
        self.assertEqual(_byte_period(()), 0)
        for size in range(1, 10):
            for word in product(range(3), repeat=size):
                self.assertEqual(_byte_period(word), frozen._period(word))
        rng = random.Random(762)
        for size in (126, 128, 132, 252, 254, 255, 256, 510, 756, 762):
            for width in (1, 2, 3, 6, size):
                period = bytes(rng.randrange(256) for _ in range(width))
                word = (period * (size // width + 1))[:size]
                self.assertEqual(_byte_period(word), frozen._period(word))

    def test_byte_rotation_keeps_exact_minimum_and_tie_at_cutoff(self):
        rng = random.Random(128129)
        for size in (1, 2, 3, 6, 126, 127, 128, 129, 132, 254, 255, 256, 762):
            for period in (b"\x00", b"\x00\x02\x03", b"\x00\x03\x03\x01\x03\x03"):
                word = bytearray((period * (size // len(period) + 1))[:size])
                self.assertEqual(_least_byte_rotation(word), frozen.least_rotation(word))
            for _ in range(40):
                word = bytearray(rng.randrange(256) for _ in range(size))
                word[rng.randrange(size)] = 0
                self.assertEqual(_least_byte_rotation(word), frozen.least_rotation(word))

    def test_batched_encoding_is_exactly_formula_4_1(self):
        rng = random.Random(4421)
        # Exercise every supported byte-lane width, wraparound on both sides,
        # and every relative offset at the important representation limits.
        for size in range(16, 255, 2):
            order = list(range(size))
            rng.shuffle(order)
            positions = [0] * size
            for i, dart in enumerate(order):
                positions[dart] = i
            tail = tuple(rng.randrange(7) for _ in range(size))
            root = rng.randrange(7)
            shifts = range(size) if size in (16, 32, 42, 44, 128, 254) else (0, 1, size // 2, size - 1)
            for shift in shifts:
                alpha = tuple((d + shift) % size for d in range(size))
                rho = tuple(reversed(alpha))
                expected = tuple(x for i, d in enumerate(order) for x in
                                 (int(tail[d] != root), 2 + (positions[alpha[d]] - i) % size,
                                  2 + (positions[rho[d]] - i) % size))
                self.assertEqual(tuple(_byte_word(alpha, rho, tail, root, order, positions, size)), expected)

    def test_optimized_representation_boundaries_keep_all_exact_outputs(self):
        rng = random.Random(254256)
        for size in (2, 14, 16, 18, 30, 32, 42, 44, 128, 254, 256, 258):
            n = min(7, size // 2 + 1)
            edges = [(v, v + 1) for v in range(n - 1)]
            edges += [(rng.randrange(n), rng.randrange(n)) for _ in range(size // 2 - len(edges))]
            rows = [[] for _ in range(n)]
            for i, (u, v) in enumerate(edges):
                rows[u].append(2 * i)
                rows[v].append(2 * i + 1)
            for row in rows:
                rng.shuffle(row)
            graph = MarkedMap.from_edges(n, edges, clockwise_darts=rows)
            original = reference_map(graph)
            depths, lower = _distances_and_lower(graph)
            self.assertEqual(depths, frozen._distances(original))
            self.assertEqual(lower, [depths[graph.tail[graph.alpha[d]]] == depths[graph.tail[d]] - 1
                                     for d in range(size)])
            for start, vertex in enumerate(graph.tail):
                if vertex != graph.root:
                    continue
                result = canonicalize(graph, start_dart=start)
                expected = frozen.canonicalize(original, start_dart=start)
                self.assertEqual(exact_result(result), exact_result(expected))
            self.assertEqual(canonical_certificate(graph), frozen.canonical_certificate(original))

    def test_singleton_edge_and_loop_exact_examples(self):
        singleton = MarkedMap([], [], [], 1)
        result = self.assert_result(singleton)
        self.assertEqual((result.certificate, result.token_period, result.symmetry_order), ((), 0, 1))
        self.assertEqual(root_tour(singleton), ())
        edge = self.assert_result(MarkedMap.from_edges(2, [(0, 1)]))
        self.assertEqual(edge.certificate, (0, 3, 2, 1, 3, 2))
        loop = self.assert_result(MarkedMap.from_edges(1, [(0, 0)]))
        self.assertEqual(loop.certificate, (0, 3, 3, 0, 3, 3))
        self.assertEqual(loop.symmetry_order, 2)

    def test_multi_parent_same_layer_and_loop_darts(self):
        fixtures = [
            MarkedMap.from_edges(8, [(0, v) for v in range(1, 7)] + [(v, 7) for v in range(1, 7)]),
            MarkedMap.from_edges(3, [(0, 1), (1, 2), (1, 2), (1, 2), (2, 2)]),
            MarkedMap.from_edges(4, [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 1)]),
            MarkedMap.from_edges(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 4)]),
            MarkedMap.from_edges(1, [(0, 0), (0, 0)], clockwise_darts=[[0, 2, 1, 3]]),
        ]
        for graph in fixtures:
            with self.subTest(graph=graph):
                result = self.assert_result(graph)
                base = root_tour(graph)
                for start, vertex in enumerate(graph.tail):
                    if vertex != graph.root:
                        continue
                    actual = root_tour(graph, start)
                    expected, depths = literal_root_tour(graph, start)
                    self.assertEqual(actual, expected)
                    self.assertEqual(result.depths, depths)
                    offset = base.index(start)
                    self.assertEqual(actual, base[offset:] + base[:offset])
                    self.assertEqual(canonicalize(graph, start_dart=start).certificate, result.certificate)

    def test_parallel_edges_and_remote_symmetry_break(self):
        k = 12
        parallel = MarkedMap.from_edges(2, [(0, 1)] * k,
                                        clockwise_darts=[list(range(0, 2 * k, 2)), list(range(2 * k - 1, 0, -2))])
        self.assertEqual(self.assert_result(parallel).symmetry_order, k)
        star = MarkedMap.from_edges(k + 1, [(0, i) for i in range(1, k + 1)])
        self.assertEqual(self.assert_result(star).symmetry_order, k)
        defect = MarkedMap.from_edges(k + 2, [(0, i) for i in range(1, k + 1)] + [(1, k + 1)])
        self.assertEqual(self.assert_result(defect).symmetry_order, 1)

    def test_marked_vertex_and_clockwise_orientation_are_preserved(self):
        star = MarkedMap.from_edges(4, [(0, 1), (0, 2), (0, 3)])
        self.assertIsNone(find_isomorphism(star, replace(star, root=1)))
        chiral = MarkedMap.from_edges(7, [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (5, 6)])
        inverse = [0] * chiral.dart_count
        for d, e in enumerate(chiral.rho):
            inverse[e] = d
        reflected = replace(chiral, rho=inverse)
        self.assertFalse(propagation_isomorphisms(chiral, reflected))
        self.assertNotEqual(canonical_certificate(chiral), canonical_certificate(reflected))
        self.assertIsNone(find_isomorphism(chiral, reflected))

    def test_random_maps_relabelings_and_witnesses(self):
        rng = random.Random(20261124)
        graphs = []
        for _ in range(200):
            n = rng.randrange(1, 10)
            edges = [(v, rng.randrange(v)) for v in range(1, n)]
            edges += [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(1, 15))]
            rows = [[] for _ in range(n)]
            for i, (u, v) in enumerate(edges):
                rows[u].append(2 * i)
                rows[v].append(2 * i + 1)
            for row in rows:
                rng.shuffle(row)
            graph = MarkedMap.from_edges(n, edges, root=rng.randrange(n), clockwise_darts=rows)
            result = self.assert_result(graph)
            graphs.append(graph)
            for _ in range(3):
                other, known_image = renamed(graph, rng)
                self.assert_witness(graph, other, known_image)
                self.assertEqual(canonical_certificate(other), result.certificate)
                witness = find_isomorphism(graph, other)
                self.assertIsNotNone(witness)
                self.assert_witness(graph, other, witness.darts)
                self.assertEqual(witness.vertices[graph.root], other.root)
                for d, e in enumerate(witness.darts):
                    self.assertEqual(witness.vertices[graph.tail[d]], other.tail[e])
        for left, right in zip(graphs, graphs[1:]):
            expected = bool(propagation_isomorphisms(left, right))
            self.assertEqual(canonical_certificate(left) == canonical_certificate(right), expected)
            self.assertEqual(find_isomorphism(left, right) is not None, expected)

    def test_all_maps_through_three_edges_and_all_class_pairs(self):
        """8,942 presentations, all genera; then all 1,936 class pairs."""
        representatives = {(): MarkedMap((), (), (), 1)}
        observed_counts = []
        for edges in range(1, 4):
            size = 2 * edges
            reference_to_sector, sector_to_reference = {}, {}
            cases = 0
            for pairs in pairings(tuple(range(size))):
                alpha = [0] * size
                for d, e in pairs:
                    alpha[d], alpha[e] = e, d
                for rho in permutations(range(size)):
                    if not connected(alpha, rho):
                        continue
                    rows = permutation_cycles(rho)
                    tail = [0] * size
                    for vertex, row in enumerate(rows):
                        for dart in row:
                            tail[dart] = vertex
                    graph = MarkedMap(alpha, rho, tail, len(rows), tail[0])
                    result = canonicalize(graph)
                    original = reference_map(graph)
                    self.assertEqual(exact_result(result), exact_result(frozen.canonicalize(original)))
                    reference, group_order = oracle_key_and_group_order(graph)
                    self.assertEqual(reference_to_sector.setdefault(reference, result.certificate), result.certificate)
                    self.assertEqual(sector_to_reference.setdefault(result.certificate, reference), reference)
                    self.assertEqual(result.symmetry_order, group_order)
                    self.assert_witness(graph, graph, result.automorphism_generator())
                    expected, depth = literal_root_tour(graph, 0)
                    self.assertEqual(root_tour(graph, 0), expected)
                    self.assertEqual(result.depths, depth)
                    # Each marked starting dart must preserve the PDF's
                    # literal Scan order AND all original witness tie choices.
                    for start, vertex in enumerate(tail):
                        if vertex != graph.root:
                            continue
                        self.assertEqual(root_tour(graph, start), literal_root_tour(graph, start)[0])
                        self.assertEqual(exact_result(canonicalize(graph, start_dart=start)),
                                         exact_result(frozen.canonicalize(original, start_dart=start)))
                    # Literal formula (4.1), independently minimizing ALL rotations.
                    position = {d: i for i, d in enumerate(expected)}
                    word = tuple(x for i, d in enumerate(expected) for x in
                                 (int(tail[d] != graph.root), 2 + (position[alpha[d]] - i) % size,
                                  2 + (position[rho[d]] - i) % size))
                    minimum = min(word[j:] + word[:j] for j in range(len(word)))
                    self.assertEqual(result.certificate, minimum)
                    self.assertEqual(canonical_certificate(decode_certificate(result.certificate)), minimum)
                    representatives.setdefault(reference, graph)
                    cases += 1
            observed_counts.append((cases, len(reference_to_sector)))
        self.assertEqual(observed_counts, [(2, 2), (60, 7), (8880, 34)])
        self.assertEqual(len(representatives), 44)
        maps = list(representatives.values())
        for i, left in enumerate(maps):
            for j, right in enumerate(maps):
                expected = bool(propagation_isomorphisms(left, right))
                self.assertEqual(expected, i == j)
                self.assertEqual(canonical_certificate(left) == canonical_certificate(right), expected)
                witness = find_isomorphism(left, right)
                self.assertEqual(witness is not None, expected)
                if witness is not None:
                    self.assert_witness(left, right, witness.darts)

    def test_least_rotation_against_exhaustive_minimum(self):
        for size in range(9):
            for word in product(range(3), repeat=size):
                offset = least_rotation(word)
                actual = word[offset:] + word[:offset]
                expected = min((word[j:] + word[:j] for j in range(size)), default=())
                self.assertEqual(actual, expected)
                self.assertEqual(offset, frozen.least_rotation(word))
        for word in ["alfa", "0010"] + ["a" * k + "ba" for k in range(2, 100)]:
            offset = least_rotation(word)
            self.assertEqual(word[offset:] + word[:offset], min(word[j:] + word[:j] for j in range(len(word))))

    def test_deep_path_exceeds_recursion_limit(self):
        n = 10001
        graph = MarkedMap.from_edges(n, ((v, v + 1) for v in range(n - 1)))
        result = canonicalize(graph)
        self.assertEqual(len(result.dart_order), 2 * (n - 1))
        self.assertEqual(max(result.depths), n - 1)
        self.assertEqual(result.symmetry_order, 1)
        self.assertEqual(canonical_certificate(decode_certificate(result.certificate)), result.certificate)

    def test_input_sequences_are_copied(self):
        alpha, rho, tail = [1, 0], [0, 1], [0, 1]
        graph = MarkedMap(alpha, rho, tail, 2)
        alpha[0], rho[0], tail[0] = 0, 1, 1
        self.assertEqual(canonical_certificate(graph), (0, 3, 2, 1, 3, 2))


class DualAndShapeTests(MapAssertions, unittest.TestCase):
    def test_singleton_tree_cycle_and_bridge(self):
        self.assertEqual(canonicalize_shape([[]], outer_edge=None).certificate, ())
        fixtures = [
            ([[1], [0]], (0, 1), 1),
            ([[1, 2], [0], [0]], (0, 1), 1),
            ([[1, 2], [2, 0], [0, 1]], (0, 1), 2),
            ([[1, 3, 2], [2, 0], [0, 1], [0]], (0, 1), 2),
        ]
        for rows, exterior, face_count in fixtures:
            primal = MarkedMap.from_neighbors(rows)
            outer = next(d for d, v in enumerate(primal.tail)
                         if (v, primal.tail[primal.alpha[d]]) == exterior)
            dual = marked_dual(primal, outer)
            validated = MarkedMap(dual.alpha, dual.rho, dual.tail, dual.vertex_count, dual.root)
            self.assertEqual(dual, validated)
            self.assertEqual(dual._rows, validated._rows)
            result = self.assert_result(dual)
            self.assertEqual(dual.vertex_count, face_count)
            self.assertEqual(dual.dart_count, primal.dart_count)
            self.assertEqual(canonicalize_shape(rows, outer_edge=exterior).certificate, result.certificate)
            self.assertEqual(canonical_certificate(marked_dual(replace(primal, root=1), outer)), result.certificate)

    def test_face_marking_and_repeated_boundary_vertices(self):
        rows = [[1, 3, 2], [2, 0], [0, 1], [0]]
        primal = MarkedMap.from_neighbors(rows)
        inverse = {e: d for d, e in enumerate(primal.rho)}
        phi = tuple(inverse[a] for a in primal.alpha)
        face_keys = []
        for face in permutation_cycles(phi):
            expected = canonical_certificate(marked_dual(primal, face[0]))
            for dart in face:
                self.assertEqual(canonical_certificate(marked_dual(primal, dart)), expected)
                edge = (primal.tail[dart], primal.tail[primal.alpha[dart]])
                self.assertEqual(canonicalize_shape(rows, outer_edge=edge).certificate, expected)
            face_keys.append(expected)
        # The triangular inner boundary and five-dart outer boundary differ.
        self.assertNotEqual(face_keys[0], face_keys[1])

    def test_multigraph_primals_and_nonplanar_embedding_rejection(self):
        plane = [MarkedMap.from_edges(1, [(0, 0)]),
                 MarkedMap.from_edges(2, [(0, 1)] * 3,
                                      clockwise_darts=[[0, 2, 4], [5, 3, 1]])]
        for primal in plane:
            dual = marked_dual(primal, 0)
            self.assert_result(dual)
            self.assertEqual(primal.vertex_count - primal.dart_count // 2 + dual.vertex_count, 2)
        torus = MarkedMap.from_edges(1, [(0, 0), (0, 0)], clockwise_darts=[[0, 2, 1, 3]])
        self.assert_result(torus)  # Algorithm 2 itself supports every genus.
        with self.assertRaisesRegex(ValueError, "not a plane embedding"):
            marked_dual(torus, 0)

    def test_large_degree_neighbor_rows(self):
        n = 5001
        rows = [list(range(1, n))] + [[0] for _ in range(1, n)]
        result = canonicalize_shape(rows, outer_edge=(0, 1))
        self.assertEqual(len(result.certificate), 6 * (n - 1))
        self.assertEqual(result.symmetry_order, n - 1)

    def test_neighbor_rows_relabel_and_cyclic_row_shifts(self):
        rng = random.Random(62)
        rows = [[1, 3, 2], [2, 0], [0, 1], [0]]
        expected = canonicalize_shape(rows, outer_edge=(0, 1)).certificate
        for _ in range(100):
            labels = list(range(len(rows)))
            rng.shuffle(labels)
            other = [None] * len(rows)
            for v, row in enumerate(rows):
                shift = rng.randrange(len(row))
                other[labels[v]] = [labels[u] for u in row[shift:] + row[:shift]]
            self.assertEqual(canonicalize_shape(other, outer_edge=(labels[0], labels[1])).certificate, expected)


class ValidationTests(unittest.TestCase):
    def test_all_small_neighbor_rows_keep_acceptance_and_exact_arrays(self):
        # Exhaust every ordered simple-neighborhood subset through four
        # vertices, including asymmetric and disconnected presentations.
        for n in range(1, 5):
            choices = [tuple(row for degree in range(n)
                             for row in permutations([u for u in range(n) if u != v], degree))
                       for v in range(n)]
            for rows in product(*choices):
                try:
                    expected = frozen.MarkedMap.from_neighbors(rows, root=n - 1)
                except ValueError:
                    with self.assertRaises(ValueError):
                        MarkedMap.from_neighbors(rows, root=n - 1)
                else:
                    actual = MarkedMap.from_neighbors(rows, root=n - 1)
                    self.assertEqual((actual.alpha, actual.rho, actual.tail, actual.root, actual._rows),
                                     (expected.alpha, expected.rho, expected.tail, expected.root, expected._rows))

    def test_neighbor_builder_cutoff_connectivity_and_subclass_validation(self):
        for n in (16, 17, 32):
            cycle = [[(v - 1) % n, (v + 1) % n] for v in range(n)]
            complete = [[u for u in range(n) if u != v] for v in range(n)]
            # At n=16 this reaches all 240 valid byte-sized dart IDs;
            # n=17/32 exercise the unrestricted counting-sort fallback.
            for rows in (cycle, complete, [list(range(1, n))] + [[0] for _ in range(1, n)]):
                actual = MarkedMap.from_neighbors(rows, root=n - 1)
                expected = frozen.MarkedMap.from_neighbors(rows, root=n - 1)
                self.assertEqual((actual.alpha, actual.rho, actual.tail, actual.root, actual._rows),
                                 (expected.alpha, expected.rho, expected.tail, expected.root, expected._rows))
            disconnected = [[(v - 1) % (n - 2), (v + 1) % (n - 2)] for v in range(n - 2)] + [[n - 1], [n - 2]]
            duplicate = [row[:] for row in cycle]
            duplicate[0].append(1)
            duplicate[1].append(0)
            asymmetric = [row[:] for row in cycle]
            asymmetric[0].pop()
            asymmetric[1].pop()
            for rows in (disconnected, duplicate, asymmetric):
                with self.assertRaises(ValueError):
                    MarkedMap.from_neighbors(rows)
            for root in (False, -1, n, 0.0):
                with self.assertRaises(ValueError):
                    MarkedMap.from_neighbors(cycle, root=root)

        class CheckedMap(MarkedMap):
            checks = 0

            def __post_init__(self):
                type(self).checks += 1
                super().__post_init__()

        result = CheckedMap.from_neighbors([[1], [0]])
        self.assertIsInstance(result, CheckedMap)
        self.assertEqual(CheckedMap.checks, 1)

    def test_frozen_pre_optimization_implementation_is_unchanged(self):
        self.assertEqual(hashlib.sha256((HERE / "tests/reference/reference.py").read_bytes()).hexdigest(),
                         REFERENCE_SHA256)


    def test_integer_subclasses_keep_validation_semantics(self):
        class Integer(int):
            pass

        graph = MarkedMap((Integer(1), Integer(0)), (Integer(0), Integer(1)),
                          (Integer(0), Integer(1)), Integer(2), Integer(0))
        self.assertEqual(exact_result(canonicalize(graph)), exact_result(frozen.canonicalize(reference_map(graph))))

    def test_malformed_maps_are_rejected(self):
        cases = [
            ((), (), (), 0, 0), ((), (), (), 2, 0), ((), (), (), 1, 1),
            ((), (), (), True, 0), ((), (), (), 1, False),
            ((1,), (0,), (0,), 1, 0), ((1, 0), (0,), (0, 1), 2, 0),
            ((0, 1), (0, 1), (0, 1), 2, 0),
            ((2, 0), (0, 1), (0, 1), 2, 0),
            ((True, 0), (0, 1), (0, 1), 2, 0),
            ((1, 2, 3, 0), (0, 1, 2, 3), (0, 1, 2, 3), 4, 0),
            ((1, 0), (0, 0), (0, 1), 2, 0),
            ((1, 0), (0, 2), (0, 1), 2, 0),
            ((1, 0), (0, True), (0, 1), 2, 0),
            ((1, 0), (1, 0), (0, 1), 2, 0),
            ((1, 0), (0, 1), (0, 0), 1, 0),
            ((1, 0), (0, 1), (0, 2), 2, 0),
            ((1, 0), (0, 1), (0, 1), 3, 0),
            ((1, 0, 3, 2), (1, 0, 3, 2), (0, 0, 1, 1), 2, 0),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                MarkedMap(*args)

    def test_bad_edges_and_neighbor_rows(self):
        for edges in [[(0,)], [(0, 1, 2)], [(0, 2)], [(False, 1)], [None]]:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                MarkedMap.from_edges(2, edges)
        for rows in [[[0, 0], [1]], [[], [1]], [[1], [0]], [[0], [1], []]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                MarkedMap.from_edges(2, [(0, 1)], clockwise_darts=rows)
        for rows in [[], [[], []], [[0]], [[1], []], [[1, 1], [0, 0]], [[2], [0]],
                     [[1, 2], [0, 2], [0, 0]], [[True], [0]]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                MarkedMap.from_neighbors(rows)

    def test_invalid_start_and_missing_or_invalid_exterior(self):
        graph = MarkedMap.from_edges(2, [(0, 1)])
        for start in [1, -1, 2, 0.0, False]:
            for function in (root_tour, canonicalize):
                with self.subTest(start=start, function=function), self.assertRaises(ValueError):
                    function(graph, start_dart=start)
        singleton = MarkedMap([], [], [], 1)
        for function in (root_tour, canonicalize):
            with self.assertRaises(ValueError):
                function(singleton, start_dart=0)
        for dart in [None, -1, 2, False]:
            with self.assertRaises(ValueError):
                marked_dual(graph, dart)
        for edge in [None, (0,), (0, 0), (0, 2), (False, 1)]:
            with self.assertRaises(ValueError):
                canonicalize_shape([[1], [0]], outer_edge=edge)
        with self.assertRaises(ValueError):
            canonicalize_shape([[]], outer_edge=(0, 0))
        with self.assertRaises(ValueError):
            marked_dual(singleton, 0)

    def test_invalid_certificate_records(self):
        cases = [(0,), (0, 3, 2, 1, 3), (0, 3.0, 2, 1, 3, 2),
                 (0, True, 2, 1, 3, 2), (2, 3, 2, 1, 3, 2),
                 (0, 4, 2, 1, 3, 2), (0, 2, 2, 1, 3, 2),
                 (1, 3, 2, 1, 3, 2), (0, 3, 2, 0, 3, 2),
                 (0, 3, 3, 1, 3, 3), (0, 3, 3, 1, 3, 2)]
        for word in cases:
            with self.subTest(word=word), self.assertRaises(ValueError):
                decode_certificate(word)

    def test_json_cli(self):
        inputs = [
            {"alpha": [1, 0], "rho": [0, 1], "tail": [0, 1], "vertex_count": 2},
            {"rotation": [[1], [0]], "outer_edge": [0, 1]},
            {"alpha": [1, 0], "rho": [0, 1], "tail": [0, 1], "vertex_count": 2, "outer_dart": 0},
            {"rotation": [[]], "outer_edge": None},
        ]
        for data in inputs:
            process = subprocess.run([sys.executable, str(HERE / "sector_forest.py"), "-"],
                                     input=json.dumps(data), text=True, capture_output=True, check=True)
            result = json.loads(process.stdout)
            self.assertIn("certificate", result)
            self.assertEqual(canonical_certificate(decode_certificate(result["certificate"])), tuple(result["certificate"]))
        for raw in ["not JSON", "[]", '{"rotation": [[1], [0]]}']:
            process = subprocess.run([sys.executable, str(HERE / "sector_forest.py"), "-"],
                                     input=raw, text=True, capture_output=True)
            self.assertEqual(process.returncode, 2)
            self.assertNotIn("Traceback", process.stderr)


@unittest.skipUnless(sector_module._native is not None, "optional native kernel unavailable or disabled")
class NativeKernelTests(unittest.TestCase):
    def test_retained_duals_preserve_cycles_all_modes_and_start_darts(self):
        native = sector_module._native
        primals = [
            MarkedMap.from_edges(6, [(v, v + 1) for v in range(5)]),
            MarkedMap.from_edges(1, [(0, 0)] * 4),
            MarkedMap.from_edges(2, [(0, 1)] * 4,
                                 clockwise_darts=[list(range(0, 8, 2)), list(range(7, 0, -2))]),
            MarkedMap.from_neighbors(((1, 3), (2, 0), (3, 1), (0, 2))),
        ]
        for primal in primals:
            for outer in range(primal.dart_count):
                graph = marked_dual(primal, outer)
                expected_graph = frozen.marked_dual(reference_map(primal), outer)
                self.assertIsNone(graph._rows_data)
                handle = graph._native_data
                for start in (None, *expected_graph._rows[expected_graph.root]):
                    expected = frozen.canonicalize(expected_graph, start_dart=start)
                    args = (handle, -1 if start is None else start)
                    self.assertEqual(native.canonical_prepared(*args, 0), expected.certificate)
                    self.assertEqual(native.canonical_prepared(*args, 1),
                                     (expected.certificate, expected.dart_order, expected.depths,
                                      expected.token_period, expected.symmetry_order))
                    self.assertEqual(native.canonical_prepared(*args, 2),
                                     (expected.certificate, expected.dart_order))
                    self.assertEqual(exact_result(canonicalize(graph, start_dart=start)), exact_result(expected))
                self.assertIsNone(graph._rows_data)
                self.assertEqual(graph._rows, expected_graph._rows)
                self.assertIs(graph._rows, graph._rows_data)
                expected = frozen.canonical_certificate(expected_graph)
                del graph
                # The handle owns its native arrays independently of the map.
                self.assertEqual(native.canonical_prepared(handle, -1, 0), expected)

    def test_retained_duals_copy_pickle_and_root_replacement(self):
        from copy import copy, deepcopy
        from dataclasses import asdict
        import pickle

        graph = marked_dual(MarkedMap.from_neighbors(((1, 3), (2, 0), (3, 1), (0, 2))), 0)
        expected = exact_result(canonicalize(graph))
        self.assertEqual(asdict(graph)["alpha"], graph.alpha)
        for other in (copy(graph), deepcopy(graph), pickle.loads(pickle.dumps(graph))):
            self.assertEqual(other, graph)
            self.assertIsNone(other._native_data)
            self.assertEqual(exact_result(canonicalize(other)), expected)
            self.assertEqual(other._rows, graph._rows)
        for root in range(graph.vertex_count):
            other = replace(graph, root=root)
            self.assertIsNone(other._native_data)
            self.assertEqual(exact_result(canonicalize(other)),
                             exact_result(frozen.canonicalize(reference_map(other))))

    def test_retained_native_entry_points_reject_invalid_calls(self):
        native = sector_module._native
        graph = marked_dual(MarkedMap.from_neighbors(((1, 2), (2, 0), (0, 1))), 0)
        handle = graph._native_data
        for args in ((), (None, -1, 0), ((), -1, 0), (handle, -2, 0),
                     (handle, graph.dart_count, 0), (handle, -1, 3), (handle, -1, 1.5)):
            with self.assertRaises((TypeError, ValueError)):
                native.canonical_prepared(*args)
        for start, tail in enumerate(graph.tail):
            if tail != graph.root:
                with self.assertRaises(ValueError):
                    native.canonical_prepared(handle, start, 0)
        for args in ((), (None,), ((),)):
            with self.assertRaises((TypeError, ValueError)):
                native.rows_prepared(*args)
        for cls in (None, object, int):
            with self.assertRaises((TypeError, AttributeError)):
                native.dual_map(cls, (1, 0), (0, 1), 2, 0)

    def test_native_modes_and_singleton_match_the_frozen_algorithm(self):
        native = sector_module._native
        graph = MarkedMap.from_edges(4, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 3), (1, 3)])
        original = reference_map(graph)
        for start, vertex in enumerate(graph.tail):
            if vertex != graph.root:
                continue
            expected = frozen.canonicalize(original, start_dart=start)
            args = (graph.alpha, graph.rho, graph.tail, graph.vertex_count, graph.root, start)
            self.assertEqual(native.canonical(*args, 0), expected.certificate)
            self.assertEqual(native.canonical(*args, 1),
                             (expected.certificate, expected.dart_order, expected.depths,
                              expected.token_period, expected.symmetry_order))
            self.assertEqual(native.canonical(*args, 2), (expected.certificate, expected.dart_order))
        self.assertEqual(native.canonical((), (), (), 1, 0, -1, 0), ())
        self.assertEqual(native.canonical((), (), (), 1, 0, -1, 1), ((), (), (0,), 0, 1))
        self.assertEqual(native.canonical((), (), (), 1, 0, -1, 2), ((), ()))
        self.assertEqual(native.dual((), (), 1, -1), ((), (), ((),), 0))

    def test_native_invalid_arrays_raise_exceptions(self):
        native = sector_module._native
        cases = [
            ((0, 1), (0, 1), (0, 1), 2, 0, 0, 0),
            ((2, 0), (0, 1), (0, 1), 2, 0, 0, 0),
            ((1, 0), (0, 0), (0, 1), 2, 0, 0, 0),
            ((1, 0), (0, 1), (0, 0), 1, 0, 0, 0),
            ((1, 0), (1, 0), (0, 1), 2, 0, 0, 0),
            ((1, 0), (0, 1), (0, 1), 2, 0, 1, 0),
            ((1, 0), (0, 1), (0, 1), 3, 0, 0, 0),
            ((1, 0), (0, 1), (0, 1), 2, 0, 0, 3),
            ((1, 0, 3, 2), (1, 0, 3, 2), (0, 0, 1, 1), 2, 0, 0, 0),
            ((), (), (), 1, 0, 0, 0),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                native.canonical(*args)
        for args in [(), ([1, 0], (0, 1), (0, 1), 2, 0, 0, 0),
                     ((1.0, 0), (0, 1), (0, 1), 2, 0, 0, 0)]:
            with self.assertRaises(TypeError):
                native.canonical(*args)
        with self.assertRaises(OverflowError):
            native.canonical((1 << 1000, 0), (0, 1), (0, 1), 2, 0, 0, 0)
        for args in [((1, 0), (0, 0), 2, 0), ((1, 0), (0, 1), 2, 2),
                     ((1, 0, 3, 2), (2, 3, 1, 0), 1, 0)]:
            with self.assertRaises(ValueError):
                native.dual(*args)
        with self.assertRaises(TypeError):
            native.dual()

    def test_native_repeated_calls_release_allocations(self):
        import gc
        import tracemalloc

        native = sector_module._native
        graph = MarkedMap.from_edges(202, [(v, v + 1) for v in range(201)])
        args = (graph.alpha, graph.rho, graph.tail, graph.vertex_count, graph.root, 0)

        def calls():
            for mode in (0, 1, 2):
                native.canonical(*args, mode)
            native.dual(graph.alpha, graph.rho, graph.vertex_count, 0)
            dual = marked_dual(graph, 0)
            for mode in (0, 1, 2):
                native.canonical_prepared(dual._native_data, -1, mode)
            dual._rows  # Also release the lazily boxed cycle tuples.
            try:
                native.canonical(graph.alpha, graph.rho, graph.tail, graph.vertex_count, graph.root, 1, 1)
            except ValueError:
                pass

        tracemalloc.start()
        try:
            for _ in range(20):
                calls()
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            for _ in range(250):
                calls()
            gc.collect()
            self.assertLess(tracemalloc.get_traced_memory()[0] - before, 32768)
        finally:
            tracemalloc.stop()




if __name__ == "__main__":
    unittest.main()
