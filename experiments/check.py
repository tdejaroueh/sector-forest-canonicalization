"""Compare reproduced outputs with the thesis's recorded numerical results."""
import numpy as np
from experiments.empirical.common import ROOT, DATA, OUT, csvread, assignments, values


def equal_table(actual, reference, keys):
    left = {tuple(row[k] for k in keys): row for row in csvread(actual)}
    right = {tuple(row[k] for k in keys): row for row in csvread(reference)}
    assert set(left) == set(right), actual
    for key, expected in right.items():
        for column, value in expected.items():
            observed = left[key][column]
            try:
                np.testing.assert_allclose(float(observed), float(value), rtol=1e-11, atol=1e-11,
                                           err_msg=f'{actual.name}: {key}, {column}')
            except ValueError:
                assert observed == value, (actual, key, column)


def empirical():
    tables = {
        'diversity.csv': ['criterion'],
        'automorphism_distribution.csv': ['criterion', 'order'],
        'structural_properties.csv': ['A'],
        'structural_distributions.csv': ['property', 'value'],
        'structural_summary.csv': ['property'],
        'match_accumulation.csv': ['criterion', 'matches'],
        'match_subsets.csv': ['criterion', 'subset_mask'],
        'leave_one_match_out.csv': ['criterion', 'held_out_match'],
        'coverage_summary.csv': ['criterion'],
        'temporal.csv': ['criterion'],
    }
    for name, keys in tables.items():
        equal_table(OUT / name, DATA / 'reference' / name, keys)
    a = assignments()
    assert len(a['frames']) == 1018382
    assert {c: len(np.unique(v)) for c, v in values(a).items()} == dict(zip('ABCDP', [12741, 44608, 104017, 145798, 91602]))
    row = next(r for r in csvread(OUT / 'D_refinement.csv') if r['parent'] == 'X=(A,P)')
    assert int(row['split_parent_classes']) == 224 and int(row['split_parent_observations']) == 5504
    assert int(row['parent_classes']) == 145572 and int(row['D_classes']) == 145798
    pairs = np.unique(np.column_stack((a['X'], a['D'])), axis=0)
    children = np.unique(pairs[:, 0], return_counts=True)[1]
    assert int((children == 1).sum()) == 145348
    concentration = {int(r['top_classes']): r for r in csvread(OUT / 'concentration.csv')}
    assert int(concentration[1]['observations']) == 10779
    np.testing.assert_allclose(float(concentration[128]['observation_percent']), 31.085879365503317)


def temporal():
    actual = {int(r['length']): r for r in csvread(ROOT / 'results/temporal/sequence_coverage.csv')}
    for row in csvread(DATA / 'reference/sequence_coverage.csv'):
        column = 'mean_' + row['metric']
        np.testing.assert_allclose(float(actual[int(row['length'])][column]), float(row['macro_mean']), rtol=1e-12)


def stability():
    folder = ROOT / 'results/stability'
    for name, reference, keys in [
        ('temporal_summary.csv', 'stability_temporal.csv', ['scope', 'match_id', 'representation']),
        ('paired_transitions.csv', 'stability_paired.csv', ['scope', 'match_id', 'category_code']),
        ('differences.csv', 'stability_differences.csv', ['scope', 'match_id']),
    ]:
        equal_table(folder / name, DATA / 'reference' / reference, keys)


def main():
    empirical()
    temporal()
    stability()
    print('All thesis numerical results match.')


if __name__ == '__main__':
    main()
