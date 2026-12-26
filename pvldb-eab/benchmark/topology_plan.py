"""Fixed HNSW examples, with graph links crossed with row format."""
import numpy as np

EXAMPLES = {'clip_vitl14__inshop':(224,64),'dinov3_vitl16__instre':(112,64),'zap_clip':(224,32)}
PATHS = ('wide','prefix','packed','links','split')
PREPARED = ('packed','split')
SECOND = ('links','split')


def schedule(seed,build):
    rng = np.random.default_rng(seed+80000+build)
    rows = []
    for _ in range(2):
        names = rng.permutation(len(PATHS))
        forward = [[PATHS[names[(j+i)%5]] for j in (0,1,4,2,3)] for i in range(5)]
        variants = forward+[v[::-1] for v in forward]
        rows.extend(variants[i] for i in rng.permutation(10))
    return rows
