"""Make two nested gallery subsets without dropping positive support for any key."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from protocol import check, dump

SEED = 20261254
SIZES = (11252,22504)


def nested(gallery, labels, sizes, seed):
    order = np.random.default_rng(seed).permutation(len(gallery))
    group_rows = labels[gallery[order]]
    forced = np.unique(np.concatenate([np.unique(col,return_index=True)[1] for col in group_rows.T]))
    keep = np.ones(len(order),bool)
    keep[forced] = False
    rest = np.flatnonzero(keep)
    smaller = set()
    for size in sizes:
        check(len(forced)<=size<=len(gallery),'cannot retain all groups at the requested size')
        chosen = np.r_[forced,rest[:size-len(forced)]]
        ids = gallery[np.sort(order[chosen])]
        check(len(set(ids))==size and smaller<=set(ids),'subsets must be nested')
        smaller = set(ids)
        for j in range(2):
            check(np.array_equal(np.unique(labels[ids,j]),np.unique(labels[gallery,j])),
                  'missing group in subset')
        yield ids,dict(size=int(size),reserved=len(forced),replaced=int((chosen>=size).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path,help='private directory with zap_clip.npz and zap_gist.npz')
    p.add_argument('--out',required=True,type=Path,help='new private directory')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    previous = None
    for feature in ('gist','clip'):
        with np.load(args.work/('zap_'+feature+'.npz'),allow_pickle=False) as z:
            meta = {k:z[k] for k in ('labels','gallery','calibration','tuning','test')}
            matrix = z['x']
        check(meta['labels'].shape==(50025,2) and len(meta['gallery'])==45008 and
              [len(meta[k]) for k in ('calibration','tuning','test')]==[1000,500,1000],
              'not the original gallery and split')
        if previous is not None:
            for key in meta:
                np.testing.assert_array_equal(previous[key],meta[key])
        previous = meta
        info = []
        for subset,row in nested(meta['gallery'],meta['labels'],SIZES,SEED):
            item = dict(meta, gallery=subset)
            info.append(row)
            with (args.out/f"zap_{feature}_{len(subset)}.npz").open('xb') as f:
                np.savez(f,x=matrix,**item)
        del matrix
    dump(args.out/'subsets.json',dict(seed=SEED,indexed=45008,subsets=info))
    print(info)


if __name__=='__main__':
    main()
