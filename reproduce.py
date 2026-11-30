#!/usr/bin/env python3
"""Reproduce the thesis experiments and check their numerical results."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, '-B', *args], cwd=ROOT, check=True,
                   env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def inputs():
    for name, expected in json.loads((ROOT / 'data/checksums.json').read_text()).items():
        with (ROOT / 'data' / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name


def empirical():
    for stage in ['classify', 'analyze', 'audit']:
        run('-m', 'experiments.empirical.' + stage)


def classified():
    if not (ROOT / 'results/empirical/assignments.npz').exists():
        empirical()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'empirical', 'temporal', 'stability', 'benchmark', 'check', 'test'], default='all')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    inputs()
    if args.stage in ['all', 'test']:
        run('-m', 'unittest', 'discover', '-s', 'tests', '-v')
    if args.stage in ['all', 'empirical']:
        empirical()
    if args.stage in ['all', 'temporal']:
        classified()
        run('-m', 'experiments.temporal')
    if args.stage in ['all', 'stability']:
        run('-m', 'experiments.stability.construct', '--workers', str(args.workers))
        run('-m', 'experiments.stability.analyze')
    if args.stage in ['all', 'benchmark']:
        classified()
        run('-m', 'experiments.empirical.benchmark')
    if args.stage in ['all', 'check']:
        run('-m', 'experiments.check')


if __name__ == '__main__':
    main()
