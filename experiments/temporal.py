"""Run-collapsed structural sequences and leave-one-match-out coverage (§4.6)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from experiments.empirical.common import ROOT, DATA, assignments, valid_pairs, match_ids, read, csvwrite

OUT = ROOT / 'results/temporal'


def run_stream(a, labels):
    valid = valid_pairs(a)
    segment = np.cumsum(np.r_[True, ~valid]) - 1
    starts = np.flatnonzero(np.r_[True, ~valid | (labels[1:] != labels[:-1])])
    ends = np.r_[starts[1:], len(labels)]
    return dict(labels=labels[starts], segment=segment[starts], rows=starts,
                duration=ends - starts, stratum=a['stratum'][starts])


def catalogue(stream, length, strata):
    if len(stream['labels']) < length:
        return dict(tokens=np.empty((0, length), np.uint32),
                    by_stratum=np.zeros((0, strata), np.uint32))
    valid = stream['segment'][length - 1:] == stream['segment'][:len(stream['labels']) - length + 1]
    indices = np.flatnonzero(valid)
    windows = sliding_window_view(stream['labels'], length)[indices]
    tokens, inverse = np.unique(windows, axis=0, return_inverse=True)
    by = np.zeros((len(tokens), strata), np.uint32)
    np.add.at(by, (inverse, stream['stratum'][indices]), 1)
    return dict(tokens=tokens, by_stratum=by)


def coverage(test, train):
    used = test > 0
    known = train > 0
    return dict(test_types=int(used.sum()), test_windows=int(test.sum()),
                covered_types=int((used & known).sum()), covered_windows=int(test[known].sum()),
                vocabulary_coverage=float((used & known).sum() / used.sum()),
                occurrence_coverage=float(test[known].sum() / test.sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = assignments()
    names, _ = match_ids(a)
    strata = read(DATA / 'strata.json')
    lookup = np.array([names.index(s['match_id']) for s in strata])
    stream = run_stream(a, a['classes'][:, 0])
    folds, summary = [], []
    for length in range(1, 5):
        cat = catalogue(stream, length, len(strata))
        np.savez_compressed(OUT / f'A_sequences_{length}.npz', **cat)
        current = []
        for j, match in enumerate(names):
            by = cat['by_stratum']
            row = dict(length=length, held_out_match=match,
                       **coverage(by[:, lookup == j].sum(axis=1), by[:, lookup != j].sum(axis=1)))
            folds.append(row)
            current.append(row)
        summary.append(dict(length=length,
            mean_vocabulary_coverage=float(np.mean([r['vocabulary_coverage'] for r in current])),
            mean_occurrence_coverage=float(np.mean([r['occurrence_coverage'] for r in current]))))
    csvwrite(OUT / 'leave_one_match_out.csv', folds)
    csvwrite(OUT / 'sequence_coverage.csv', summary)


if __name__ == '__main__':
    main()
