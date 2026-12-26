"""Frozen HNSW width settings for the additional Zappos query products."""
import numpy as np
from topology_plan import schedule

WIDTHS = ((192,24),(224,24),(192,32),(224,32))
SEED = 20261275
ROUNDS = 20


def jobs(build):
    rng = np.random.default_rng(SEED+100+build)
    orders = [schedule(SEED+1000+10*i,build) for i in range(4)]
    return [[rep,int(i),orders[i][rep]] for rep in range(ROUNDS) for i in rng.permutation(4)]
