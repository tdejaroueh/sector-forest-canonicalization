"""Only the requested paired temporal summaries and full reproducibility joins."""
from collections import Counter
import sqlite3
import time
from .support import *

REPRESENTATIONS = ('DT', 'SG')
CATEGORIES = ('neither_changes', 'only_Delaunay_changes', 'only_shape_graph_changes', 'both_change')


def run_arrays(labels,frames,times,state,selected=None):
    n=len(labels)
    if not n:return np.array([],int),np.array([],int)
    breaks=(np.diff(frames)!=1)|(np.diff(times)!=40)|(labels[1:]!=labels[:-1])
    if selected is not None:breaks|=state[1:]!=state[:-1]
    starts=np.r_[0,np.flatnonzero(breaks)+1];ends=np.r_[starts[1:],n]
    if selected is not None:
        keep=state[starts]==selected;starts=starts[keep];ends=ends[keep]
    return starts,ends

def write_stream(path, rows):
    with gzip.open(path, 'wt', newline='') as f:
        iterator = iter(rows)
        first = next(iterator)
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def run_details(a, labels):
    previous = run_arrays
    starts, ends = [], []
    for sid in np.unique(a['stratum']):
        rows = np.flatnonzero(a['stratum'] == sid)
        assert np.array_equal(rows, np.arange(rows[0], rows[-1] + 1))
        lo, hi = previous(labels[rows], a['frames'][rows], a['timestamps_ms'][rows], None)
        starts.extend((lo + rows[0]).tolist())
        ends.extend((hi + rows[0]).tolist())
    starts, ends = np.asarray(starts), np.asarray(ends)
    return starts, ends


def summaries(a, pairs, runs):
    ss = read(INPUT / 'strata.json')
    match_lookup = np.array([s['match_id'] for s in ss])
    match = match_lookup[a['stratum']]
    temporal, paired, differences = [], [], []
    for name in ['all', *sorted(set(match))]:
        scope = 'pooled' if name == 'all' else 'match'
        mask = np.ones(len(match), bool) if name == 'all' else match == name
        eligible = pairs & mask[:-1] & mask[1:]
        n = int(mask.sum())
        p = int(eligible.sum())
        sequences = n - p
        by_rep = {}
        for rep in REPRESENTATIONS:
            labels = a[rep + '_class']
            changed = eligible & (labels[:-1] != labels[1:])
            starts, ends = runs[rep]
            keep = mask[starts]
            lengths = (ends - starts)[keep]
            changes = int(changed.sum())
            assert int(lengths.sum()) == n
            assert len(lengths) == changes + sequences
            result = dict(scope=scope, match_id=name, representation=rep, observations=n,
                valid_consecutive_pairs=p, uninterrupted_observation_sequences=sequences,
                changed_pairs=changes, change_probability=changes / p,
                occupancy_intervals=len(lengths), mean_occupancy_seconds=float(lengths.mean() / 25))
            temporal.append(result)
            by_rep[rep] = result
        dc = a['DT_class'][:-1] != a['DT_class'][1:]
        sc = a['SG_class'][:-1] != a['SG_class'][1:]
        category = dc.astype(np.uint8) + 2 * sc.astype(np.uint8)
        counts = np.bincount(category[eligible], minlength=4)
        assert int(counts.sum()) == p
        for code, count in enumerate(counts):
            paired.append(dict(scope=scope, match_id=name, category_code=code,
                category=CATEGORIES[code], count=int(count), frequency=int(count) / p,
                valid_consecutive_pairs=p))
        dt, sg = by_rep['DT'], by_rep['SG']
        assert dt['changed_pairs'] == int(counts[1] + counts[3])
        assert sg['changed_pairs'] == int(counts[2] + counts[3])
        r = dict(scope=scope, match_id=name)
        for field in ['changed_pairs', 'change_probability', 'mean_occupancy_seconds', 'occupancy_intervals']:
            d = sg[field] - dt[field]
            r[field + '_SG_minus_DT'] = d
            r[field + '_relative_difference'] = d / dt[field]
        r['relative_reduction_in_change_probability'] = 1 - sg['change_probability'] / dt['change_probability']
        r['relative_increase_in_mean_occupancy'] = sg['mean_occupancy_seconds'] / dt['mean_occupancy_seconds'] - 1
        r['net_suppressed_changes'] = int(counts[1] - counts[2])
        assert r['net_suppressed_changes'] == dt['changed_pairs'] - sg['changed_pairs']
        differences.append(r)
    return temporal, paired, differences


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    core, geo = implementations()
    original = loadnp(INPUT / 'assignments.npz')
    n = len(original['frames'])
    a = {k: original[k] for k in ['frames', 'timestamps_ms', 'indices', 'graph_ids', 'stratum', 'outer_face']}
    a['SG_class'] = original['classes'][:, 0].copy()
    a['DT_class'] = np.zeros(n, np.int32)
    a['DT_graph_id'] = np.zeros(n, np.int32)
    a['DT_outer_face'] = np.zeros(n, np.uint8)
    seen = np.zeros(n, np.uint8)
    all_words = {}
    for s in read(INPUT / 'strata.json'):
        stem = OUT / 'strata' / f"{s['stratum']:02d}"
        assert read(stem.with_suffix('.json'))['status'] == 'complete'
        with readonly(stem.with_suffix('.sqlite')) as db:
            for i, word, oracle, row in db.execute('SELECT id,word_u32le,oracle_u32le,representative_row FROM graphs'):
                w = blob_word(word)
                if w in all_words:
                    assert all_words[w][0] == oracle
                else:
                    all_words[w] = (oracle, row)
    reverse = {}
    for word, (oracle, _) in all_words.items():
        assert reverse.setdefault(oracle, word) == word
    dt_ids = {word: i + 1 for i, word in enumerate(sorted(all_words))}
    path = OUT / 'certificates.sqlite'
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.executescript('''
        CREATE TABLE classes(representation TEXT,id INTEGER,word_u32le BLOB NOT NULL,oracle_u32le BLOB NOT NULL,representative_row INTEGER,observations INTEGER,PRIMARY KEY(representation,id),UNIQUE(representation,word_u32le),UNIQUE(representation,oracle_u32le));
        CREATE TABLE shape_inputs(graph_id INTEGER,outer_face INTEGER,class_id INTEGER,PRIMARY KEY(graph_id,outer_face));
        CREATE TABLE Delaunay_inputs(stratum INTEGER,graph_id INTEGER,class_id INTEGER,PRIMARY KEY(stratum,graph_id));
    ''')
    for s in read(INPUT / 'strata.json'):
        sid = int(s['stratum'])
        stem = OUT / 'strata' / f'{sid:02d}'
        z = loadnp(stem.with_suffix('.npz'))
        rows = z['rows']
        assert np.array_equal(rows, np.flatnonzero(a['stratum'] == sid))
        seen[rows] += 1
        with readonly(stem.with_suffix('.sqlite')) as sub:
            inputs = [(sid, int(i), dt_ids[blob_word(w)]) for i, w in sub.execute('SELECT id,word_u32le FROM graphs')]
        db.executemany('INSERT INTO Delaunay_inputs VALUES(?,?,?)', inputs)
        lookup = np.zeros(len(inputs) + 1, np.int32)
        for _, i, cid in inputs:
            lookup[i] = cid
        a['DT_class'][rows] = lookup[z['DT_graph_id']]
        a['DT_graph_id'][rows] = z['DT_graph_id']
        a['DT_outer_face'][rows] = z['DT_outer_face']
    assert np.all(seen == 1) and np.all(a['DT_class'] > 0)
    counts = Counter(a['DT_class'].tolist())
    db.executemany('INSERT INTO classes VALUES(?,?,?,?,?,?)',
        [('DT', dt_ids[w], word_blob(w), oracle, int(row), counts[dt_ids[w]])
         for w, (oracle, row) in all_words.items()])
    # Recompute criterion A with the exact current Sector Forest kernel on every
    # distinct saved shape embedding/face input, comparing complete old words.
    previous = {int(k): tuple(v) for k, v in read_gzip(INPUT / 'reference/A_words.json.gz').items()}
    with readonly(INPUT / 'graphs.sqlite') as gd:
        shapes = {int(i): json.loads(g) for i, g in gd.execute('SELECT id,graph FROM graphs')}
    combinations, first = np.unique(np.column_stack((a['graph_ids'], a['outer_face'])), axis=0, return_index=True)
    sg_words, sg_oracles, sg_rows = {}, {}, {}
    reverse_words, reverse_oracles = {}, {}
    for j, ((gid, face), row) in enumerate(zip(combinations, first)):
        p = core.Prepared(shapes[int(gid)], int(face))
        word = p.result.certificate
        oracle = core.oracle(p.primal, p.outer_dart)
        cid = int(a['SG_class'][row])
        assert word == previous[cid], ('Previous full word mismatch', cid)
        assert sg_words.setdefault(cid, word) == word
        assert sg_oracles.setdefault(cid, oracle) == oracle
        assert reverse_words.setdefault(word, cid) == cid
        assert reverse_oracles.setdefault(oracle, cid) == cid
        sg_rows.setdefault(cid, int(row))
        db.execute('INSERT INTO shape_inputs VALUES(?,?,?)', (int(gid), int(face), cid))
        if (j + 1) % 20000 == 0:
            print('Shape full-word and oracle regression', j + 1, '/', len(combinations), flush=True)
    assert sg_words == previous
    counts = Counter(a['SG_class'].tolist())
    db.executemany('INSERT INTO classes VALUES(?,?,?,?,?,?)',
        [('SG', cid, word_blob(word), word_blob(sg_oracles[cid]), sg_rows[cid], counts[cid])
         for cid, word in sg_words.items()])
    db.commit()
    db.close()
    pairs = valid_pairs(a)
    assert np.array_equal(pairs, valid_pairs(original))
    runs = {rep: run_details(a, a[rep + '_class']) for rep in REPRESENTATIONS}
    temporal, paired, differences = summaries(a, pairs, runs)
    csvwrite(OUT / 'temporal_summary.csv', temporal)
    csvwrite(OUT / 'paired_transitions.csv', paired)
    csvwrite(OUT / 'differences.csv', differences)
    npwrite(OUT / 'assignments.npz', **a)
    rows = np.flatnonzero(pairs).astype(np.int32)
    dc = a['DT_class'][rows] != a['DT_class'][rows + 1]
    sc = a['SG_class'][rows] != a['SG_class'][rows + 1]
    npwrite(OUT / 'transitions.npz', start_row=rows, end_row=rows + 1,
            DT_change=dc, SG_change=sc, category=dc.astype(np.uint8) + 2 * sc.astype(np.uint8))
    npwrite(OUT / 'occupancy_intervals.npz', **{
        rep + '_' + key: value for rep in REPRESENTATIONS for key, value in zip(['start_row', 'end_row_exclusive'], runs[rep])})
    # Portable observation joins and raw intervals, without duplicating all coordinates.
    ss = read(INPUT / 'strata.json')
    write_stream(OUT / 'observation_assignments.csv.gz', (
        dict(row=i, stratum=int(a['stratum'][i]), match_id=ss[int(a['stratum'][i])]['match_id'],
             team_id=ss[int(a['stratum'][i])]['team_id'], half=ss[int(a['stratum'][i])]['section'],
             frame=int(a['frames'][i]), timestamp_ms=int(a['timestamps_ms'][i]), input_index=int(a['indices'][i]),
             DT_graph_id=int(a['DT_graph_id'][i]), DT_outer_face=int(a['DT_outer_face'][i]),
             SG_graph_id=int(a['graph_ids'][i]), SG_outer_face=int(a['outer_face'][i]),
             DT_class=int(a['DT_class'][i]), SG_class=int(a['SG_class'][i])) for i in range(n)))
    write_stream(OUT / 'occupancy_intervals.csv.gz', (
        dict(representation=rep, class_id=int(a[rep + '_class'][lo]), start_row=int(lo),
             end_row_inclusive=int(hi - 1), samples=int(hi - lo), occupancy_seconds=int(hi - lo) / 25,
             elapsed_span_seconds=int(hi - lo - 1) / 25,
             left_censored=bool(lo == 0 or not pairs[lo - 1]),
             right_censored=bool(hi == n or not pairs[hi - 1]))
        for rep in REPRESENTATIONS for lo, hi in zip(*runs[rep])))
    save(OUT / 'analysis_completion.json', dict(passed=True, observations=n, valid_pairs=int(pairs.sum()),
         same_pair_mask=True, shape_full_word_regressions=len(combinations),
         shape_partition_false_merges=0, shape_partition_false_splits=0,
         Delaunay_oracle_false_merges=0, Delaunay_oracle_false_splits=0,
         wall_seconds=time.perf_counter() - start))
    print('Paired temporal analysis complete', flush=True)


if __name__ == '__main__':
    main()
