"""Small, portable workload interface for scoring one ranked list against two keys."""
from __future__ import annotations

import numpy as np

from protocol import check

PARTS = ('calibration','tuning','test')


def ids(a, n, name):
    check(a.ndim==1 and a.size and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<n and
          np.unique(a).size==a.size, f'invalid, duplicate or missing {name} IDs')
    return a.astype(np.int64,copy=False)


def demo():
    # Two crossed labels. Make the first feature block easier to retain than the second.
    rng = np.random.default_rng(4401)
    first, second, _ = np.indices((24,10,7)).reshape(3,-1)
    labels = np.c_[first, second]
    x = np.hstack([rng.normal(size=(24,12))[first], rng.normal(size=(10,10))[second]*.5,
                   rng.normal(size=(len(labels),26))*.22])
    x += rng.normal(size=x.shape)*.22
    q = rng.permutation(len(x))
    return dict(x=x.astype(np.float32),labels=labels,gallery=q[384:],
                calibration=q[:128],tuning=q[128:256],test=q[256:384])


class Workload:
    """Input arrays refer to global row IDs. A negative result ID denotes a missing neighbor."""
    def __init__(self, data):
        x = data['x']
        check(x.ndim==2 and x.dtype.kind=='f' and np.isfinite(x).all() and x.shape[1]>0,
              'x must contain finite real vectors')
        self.x = np.ascontiguousarray(x,dtype=np.float32)
        check(np.isfinite(self.x).all(),'float32 overflow in input')
        self.n, self.d = x.shape
        self.gallery = ids(data['gallery'],self.n,'gallery')
        check(len(self.gallery)>10, 'at least eleven gallery rows required')
        self.queries = {part:ids(data[part],self.n,part) for part in PARTS}
        allq = np.concatenate(list(self.queries.values()))
        check(len(np.unique(allq)) == len(allq), 'calibration/tuning/test overlap')
        self.mask = np.zeros(self.n,dtype=bool)
        self.mask[self.gallery] = True
        self.k = 10+int(self.mask[allq].any())
        self.labels, self.qrels = None,None
        check(('labels' in data) != ('qrels' in data), 'supply exactly one of labels and qrels')
        self.positive = np.zeros((self.n,2),dtype=np.int64)
        self.meta = dict(rows=self.n,indexed=len(self.gallery),dim=self.d,k=self.k,
                         sizes={k:len(q) for k,q in self.queries.items()},
                         in_gallery={k:int(self.mask[q].sum()) for k,q in self.queries.items()})
        if 'labels' in data:
            y = data['labels']
            check(y.shape==(self.n,2) and y.dtype.kind in 'iuSU','labels must be two complete ID columns')
            if y.dtype.kind in 'SU':
                check((np.char.str_len(np.char.strip(y))>0).all(), 'empty label')
            self.labels = np.column_stack([np.unique(y[:,j],return_inverse=True)[1] for j in range(2)])
            pairs = np.unique(self.labels,axis=0)
            self.meta.update(joint=len(pairs),groups=[],crossed=[],indexed_groups=[],indexed_crossed=[])
            gallery_pairs = np.unique(self.labels[self.gallery],axis=0)
            for j, col in enumerate(self.labels.T):
                self.meta['groups'].append(int(col.max()+1))
                self.meta['crossed'].append(int((np.bincount(pairs[:,j])>1).sum()))
                self.meta['indexed_groups'].append(int(np.count_nonzero(np.bincount(gallery_pairs[:,j]))))
                self.meta['indexed_crossed'].append(int((np.bincount(gallery_pairs[:,j])>1).sum()))
                total = np.bincount(col[self.gallery], minlength=col.max()+1)
                self.positive[:,j] = total[col]-self.mask
        else:
            a = data['qrels']
            check(a.ndim==2 and a.shape[1]==3 and a.dtype.kind in 'iu' and a.size and
                  a.min()>=0 and a[:,0].max()<=1 and a[:,1:].max()<self.n, 'invalid sparse qrels')
            a = a.astype(np.int64)
            check(np.isin(a[:,1],allq).all() and self.mask[a[:,2]].all() and
                  (a[:,1]!=a[:,2]).all() and len(np.unique(a,axis=0))==len(a),
                  'qrels must refer to distinct, eligible query/gallery pairs')
            self.qrels = []
            for j in (0,1):
                q,doc = a[a[:,0]==j,1:].T
                self.positive[:,j] = np.bincount(q,minlength=self.n)
                self.qrels.append(np.sort(q*self.n+doc))
        check((self.positive[allq]>0).all(), 'each query requires at least one gallery positive per key')
        self.meta['positive_medians'] = {
            key:np.median(self.positive[q],axis=0).tolist() for key,q in self.queries.items()}

    def score(self, found, q, order, per_query=False):
        """Map insertion IDs, filter self even in non-leading positions, and pad missing hits."""
        check(found.shape==(len(q),self.k) and found.dtype.kind in 'iu' and
              found.min()>=-1 and found.max()<len(order), 'invalid result list')
        mapped = np.where(found>=0, order[np.maximum(found,0)], -1)
        keep = mapped!=q[:,None]
        chosen = mapped[keep & (keep.cumsum(axis=1)<=10)].reshape(len(q),10)
        # Each real gallery document may count at most once.
        ordered = np.sort(chosen,axis=1)
        check(not np.any((ordered[:,1:]==ordered[:,:-1]) & (ordered[:,1:]>=0)), 'duplicate neighbor')
        present = chosen>=0
        values = []
        for j in (0,1):
            if self.labels is not None:
                hits = present & (self.labels[q,j,None] == self.labels[np.maximum(chosen,0),j])
            else:
                hits = present & np.isin(q[:,None]*self.n+chosen,self.qrels[j],kind='sort')
            ap = (hits * hits.cumsum(axis=1) / np.arange(1,11)).sum(axis=1)
            values.append(ap/np.minimum(10,self.positive[q,j]))
        return np.stack(values) if per_query else [float(v.mean()) for v in values]

    def project(self):
        gallery = self.x[self.gallery]
        mean = gallery.mean(axis=0, dtype=np.float64).astype(np.float32)
        cov = np.zeros((self.d,self.d), dtype=np.float64)
        for start in range(0,len(gallery),8192):
            z = (gallery[start:start+8192]-mean).astype(np.float64)
            cov += z.T @ z
        cov /= len(gallery)
        _, v = np.linalg.eigh((cov+cov.T)*.5)
        self.scores = np.ascontiguousarray((self.x-mean) @ np.ascontiguousarray(v[:,::-1],dtype=np.float32))

    def prefix(self,r):
        z = self.scores[:,:r]
        norms = np.linalg.norm(z,axis=1,keepdims=True)
        check(np.isfinite(norms).all() and (norms>0).all(), 'zero or nonfinite vector after projection')
        return np.ascontiguousarray(z/norms,dtype=np.float32)


def load(source):
    if source is None:
        return Workload(demo())
    with np.load(source,allow_pickle=False) as arrays:
        return Workload(arrays)
