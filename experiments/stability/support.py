"""Shared inputs and exact serialization for paired Delaunay/shape replay."""
from pathlib import Path
import csv
import gzip
import hashlib
import importlib.util
import json
import sqlite3
import sys
import numpy as np
from experiments.empirical.common import save, read, readonly, loadnp, csvwrite, csvread, valid_pairs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / 'data'
OUT = ROOT / 'results/stability'
REFERENCE = ROOT


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_gzip(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def npwrite(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def implementations():
    import sector_forest_labels
    from experiments import geometry
    return sector_forest_labels, geometry


def word_blob(word):
    return np.asarray(word, dtype='<u4').tobytes()


def blob_word(blob):
    return tuple(map(int, np.frombuffer(blob, dtype='<u4')))


def normalize_rows(rows):
    result = []
    for row in rows:
        row = list(row)
        i = row.index(min(row))
        result.append(tuple(row[i:] + row[:i]))
    return tuple(result)
