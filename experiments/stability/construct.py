"""Full paired replay, with independently checkpointed team-match-halves."""
import concurrent.futures
import math
import sqlite3
import time
from .support import *
from .kernel import CapturingConstructor, graph_from_edges, geometry_check


def worker(s):
    start = time.perf_counter()
    sid = int(s['stratum'])
    stem = OUT / 'strata' / f'{sid:02d}'
    design = {str(p.relative_to(ROOT)): sha(p) for p in
              [Path(__file__), HERE / 'kernel.py', HERE / 'support.py',
               INPUT / 'assignments.npz', INPUT / 'graphs.sqlite',
               INPUT / 'coordinates' / f'{sid:02d}.npz', REFERENCE/'sector_forest.py', REFERENCE/'sector_forest_labels.py', REFERENCE/'shapegraph.py', HERE.parent/'geometry.py']}
    marker = stem.with_suffix('.json')
    if marker.exists():
        old = read(marker)
        assert old['design'] == design, f'Stale checkpoint {sid}; remove its three result files to rerun'
        assert all(sha(ROOT / p) == h for p, h in old['artifacts'].items())
        print('Verified checkpoint', sid, old['observations'], flush=True)
        return old
    core, geo = implementations()
    a = loadnp(INPUT / 'assignments.npz')
    ix = np.flatnonzero(a['stratum'] == sid)
    z = loadnp(INPUT / 'coordinates' / f'{sid:02d}.npz')
    xyrows = z['coordinates'][a['indices'][ix]]
    wanted = set(a['graph_ids'][ix].tolist())
    with readonly(INPUT / 'graphs.sqlite') as db:
        shapes = {int(i): json.loads(g) for i, g in db.execute('SELECT id,graph FROM graphs')
                  if int(i) in wanted}
    # Complete source rotation systems and geometric support lookup.
    shape_rows = {gid: normalize_rows(g['rotation']) for gid, g in shapes.items()}
    shape_edges = {gid: {tuple(e) for e in g['edges']} for gid, g in shapes.items()}
    shape_embeddings = {gid: geo.embedding(g) for gid, g in shapes.items()}
    ctor = CapturingConstructor()
    certificates = {}
    graph_cache = {}
    records = []
    gids = np.zeros(len(ix), np.int32)
    faces = np.zeros(len(ix), np.uint8)
    edge_counts = np.zeros((len(ix), 2), np.uint8)
    exact_checks = 0
    sample = set(np.unique(np.linspace(0, len(ix) - 1, min(5, len(ix)), dtype=int)).tolist())
    for j, (row, xy) in enumerate(zip(ix, xyrows)):
        gid = int(a['graph_ids'][row])
        initial, retained = ctor(xy, compare_original=j in sample)
        assert retained == shape_edges[gid], ('Shape replay discrepancy', sid, int(row))
        dg = graph_from_edges(initial, xy)
        sg = graph_from_edges(retained, xy)
        assert sg['rotation'] == shape_rows[gid], ('Rotation discrepancy', sid, int(row))
        se = shape_embeddings[gid]
        sf, sd, sv = geo.exterior(se, xy)
        assert sf == int(a['outer_face'][row])
        assert sv == int(a['outer_support_vertex'][row])
        assert se['darts'][sd][1] == int(a['outer_support_neighbor'][row])
        geometry_check(shapes[gid], se, xy, sf)
        # The support corner is sufficient to choose the actual exterior among
        # all faces of this supplied embedding, including bridge repetitions.
        v = sv
        u = min(dg['rotation'][v], key=lambda w: math.atan2(xy[w, 1] - xy[v, 1], xy[w, 0] - xy[v, 0]))
        key = (dg['rotation'], v, u)
        cached = graph_cache.get(key)
        if cached is None:
            de = geo.embedding(dg)
            df = de['owner'][de['lookup'][v, u]]
            assert geo.exterior(de, xy)[0] == df
            p = core.Prepared(dg, df)
            word = p.result.certificate
            oracle = core.oracle(p.primal, p.outer_dart)
            # Complete-key equality decides classes; the oracle must induce
            # exactly the same partition over every distinct observed input.
            assert certificates.setdefault(word, oracle) == oracle
            cached = (len(records) + 1, df, de)
            graph_cache[key] = cached
            records.append((cached[0], json.dumps(dg, separators=(',', ':')), df,
                            word_blob(word), word_blob(oracle), int(row)))
        did, df, de = cached
        geometry_check(dg, de, xy, df)
        if j in sample:
            assert geo.exact_geometry(dg, xy, de)['support_face'] == df
            assert geo.exact_geometry(shapes[gid], xy, se)['support_face'] == sf
            exact_checks += 2
        gids[j] = did
        faces[j] = df
        edge_counts[j] = len(initial), len(retained)
        if (j + 1) % 10000 == 0:
            print('Replay', sid, j + 1, '/', len(ix), round(time.perf_counter() - start, 1), 's', flush=True)
    assert ctor.calls == len(ix)
    reverse = {}
    for word, oracle in certificates.items():
        assert reverse.setdefault(oracle, word) == word
    dbpath = stem.with_suffix('.sqlite')
    if dbpath.exists():
        dbpath.unlink()
    with sqlite3.connect(dbpath) as db:
        db.execute('CREATE TABLE graphs(id INTEGER PRIMARY KEY, graph TEXT, outer_face INTEGER, word_u32le BLOB, oracle_u32le BLOB, representative_row INTEGER)')
        db.executemany('INSERT INTO graphs VALUES(?,?,?,?,?,?)', records)
    nppath = stem.with_suffix('.npz')
    npwrite(nppath, rows=ix, DT_graph_id=gids, DT_outer_face=faces,
            DT_edges=edge_counts[:, 0], SG_edges=edge_counts[:, 1])
    result = dict(status='complete', stratum=sid, match_id=s['match_id'], observations=len(ix),
                  actual_initial_captures=ctor.calls, shape_replay_discrepancies=0,
                  coordinate_changes=0, subgraph_checks=len(ix), rotation_and_outer_face_checks=2 * len(ix),
                  exact_rational_drawing_checks=exact_checks, unmodified_constructor_comparisons=len(sample),
                  distinct_Delaunay_inputs=len(records), oracle_false_merges=0, oracle_false_splits=0,
                  wall_seconds=time.perf_counter() - start, design=design,
                  artifacts={str(p.relative_to(ROOT)): sha(p) for p in [dbpath, nppath]})
    save(marker, result)
    print('Completed stratum', sid, len(ix), 'observations;', round(result['wall_seconds'], 1), 's', flush=True)
    return result


def main(workers=4):
    (OUT/'strata').mkdir(parents=True, exist_ok=True)
    ss = read(INPUT / 'strata.json')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(worker, ss))
    assert sum(r['observations'] for r in results) == 1018382
    save(OUT / 'construction_validation.json', dict(passed=True, workers=workers,
         observations=sum(r['observations'] for r in results),
         initial_triangulation_captures=sum(r['actual_initial_captures'] for r in results),
         exact_rational_drawing_checks=sum(r['exact_rational_drawing_checks'] for r in results),
         unmodified_constructor_comparisons=sum(r['unmodified_constructor_comparisons'] for r in results),
         shape_replay_discrepancies=0, new_exclusions=0, strata=results))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    main(workers=parser.parse_args().workers)
