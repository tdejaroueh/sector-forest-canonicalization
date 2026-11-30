"""Shared paths, exact serialization and fixed-population input access."""
from pathlib import Path
import csv
import gzip
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUT = ROOT / 'results/empirical'
CRITERIA = 'ABCDP'
N = 1018382


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def readonly(path):
    return sqlite3.connect(f'file:{path}?mode=ro&immutable=1', uri=True)


def loadnp(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def source():
    return loadnp(DATA / 'assignments.npz')


def assignments():
    return loadnp(OUT / 'assignments.npz')


def graphs():
    with readonly(DATA / 'graphs.sqlite') as db:
        return {i: json.loads(s) for i, s in db.execute('SELECT id,graph FROM graphs ORDER BY id')}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def csvwrite(path, rows, fields=None):
    rows = list(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csvread(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as stream:
        return list(csv.DictReader(stream))


def values(a):
    return {**{c: a['classes'][:, k] for k, c in enumerate('ABC')}, 'D': a['D'], 'P': a['P']}


def entropy(v):
    counts = np.unique(v, return_counts=True)[1].astype(float)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)))


def valid_pairs(a):
    return ((np.diff(a['stratum']) == 0) & (np.diff(a['frames']) == 1)
            & (np.diff(a['timestamps_ms']) == 40))


def match_ids(a):
    strata = read(DATA / 'strata.json')
    names = sorted({s['match_id'] for s in strata})
    lookup = np.array([names.index(s['match_id']) for s in strata])
    return names, lookup[a['stratum']]


def word_blob(word):
    return np.asarray(word, dtype='<u4').tobytes()


def blob_word(blob):
    return tuple(map(int, np.frombuffer(blob, dtype='<u4')))


def environment():
    versions = {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'networkx']}
    return dict(python=sys.version, platform=platform.platform(), machine=platform.machine(), versions=versions)
