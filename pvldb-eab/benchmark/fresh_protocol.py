"""Protocol and deterministic width selection, using NumPy only."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dump(filename, data):
    Path(filename).write_text(json.dumps(data, indent=1, allow_nan=False)+'\n',
                              encoding='utf-8', newline='\n')


def read(filename):
    return json.loads(Path(filename).read_text(encoding='utf-8'))


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).view('uint8')).hexdigest()


WIDTHS = (24, 32, 192, 224)
PAIRS = tuple(product((192, 224), (24, 32)))
LAYOUTS = ('fixed', 'prefix', 'packed', 'split')
CONFIGS = [(i, n) for i in range(len(PAIRS)) for n in LAYOUTS
           if n != 'fixed' or PAIRS[i][1] == 24]
EFFORTS = (16, 32)
CAPS = (56_000_000, 70_000_000)
SHARES = (10, 5)
PERCENTILES = (50, 95)
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
CONFIG = dict(M=32, ef_construction=200, threads=6, cpu=8, seed=20261277)
TARGET = 0.95


def selections(candidates, timed):
    jobs = timed['orders']
    elapsed = timed['times']
    result = []
    for cap, share, pct in product(CAPS, SHARES, PERCENTILES):
        tq = np.quantile(elapsed, pct/100, axis=1)
        ranking = []
        for i, c in enumerate(candidates):
            # Fixed is timed at both short widths for order balance. Only the
            # first pairing contributes to tuning its unique wide choice.
            m = (jobs[:, 1] == share) & (jobs[:, 4] == i) & (jobs[:, 2] == c['pair'])
            ranking.append((float(np.median(tq[m])), c['bytes'], tuple(c['widths']), i))
        allowed = [x for x in sorted(ranking) if candidates[x[-1]]['bytes'] <= cap
                   and candidates[x[-1]]['tune_pass']]
        selected = {}
        for layout in (*LAYOUTS, 'one'):
            selected[layout] = next((x[-1] for x in allowed
                                     if (candidates[x[-1]]['layout'] != 'split' if layout == 'one'
                                         else candidates[x[-1]]['layout'] == layout)), None)
        result.append(dict(cap=cap, brand_share=share, percentile=pct,
                           candidate=selected, tune_ns=[x[0] for x in ranking]))
    return result

