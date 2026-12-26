"""Small, single-thread bridge to the optional shared-index experiment."""
from pathlib import Path
import ctypes as ct
import numpy as np
import faiss

from protocol import check


class View(ct.Structure):
    _fields_ = [('index',ct.c_void_p),('queries',ct.c_void_p),('inverse',ct.c_void_p),
                ('width',ct.c_int),('effort',ct.c_int)]


def native(path):
    check(faiss.__version__=='1.15.1','use Faiss 1.15.1 for this control')
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.prefix_load.argtypes = ct.c_void_p,ct.c_size_t,ct.c_int64,ct.c_int,ct.c_int
    lib.prefix_load.restype = ct.c_void_p
    lib.prefix_free.argtypes = ct.c_void_p,
    lib.prefix_free.restype = None
    lib.prefix_search.argtypes = (ct.POINTER(View),ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,
                                   ct.c_void_p,ct.c_void_p,ct.c_void_p)
    lib.prefix_search.restype = ct.c_int
    return lib


def reciprocals(rows, width):
    check(rows.dtype==np.float32 and 0<width<rows.shape[1], 'invalid prefix')
    norm = np.linalg.norm(rows[:,:width],axis=1)
    check((norm>0).all() and np.isfinite(norm).all(),'invalid prefix norm')
    return np.ascontiguousarray(1/norm,dtype=np.float32)


class Index:
    """Only accept locally constructed indexes. Never take serialized data from disk."""
    def __init__(self, lib, ix):
        check(isinstance(ix,(faiss.IndexHNSWFlat,faiss.IndexIVFFlat)),'unsupported index')
        self.lib = lib
        self.d = int(ix.d)
        self.n = int(ix.ntotal)
        buf = faiss.serialize_index(ix)
        self.pointer = lib.prefix_load(buf.ctypes.data,buf.nbytes,self.n,self.d,
                                       int(isinstance(ix,faiss.IndexHNSWFlat)))
        check(self.pointer,'failed to read index, check the matching Faiss build')

    def close(self):
        if getattr(self,'pointer',None):
            self.lib.prefix_free(self.pointer)
            self.pointer = None

    def __del__(self):
        self.close()

    def view(self, queries, inverse, effort):
        check(self.pointer and queries.ndim==2 and queries.flags.c_contiguous
              and queries.dtype==np.float32 and 0<queries.shape[1]<=self.d, 'invalid query data')
        check((inverse is None and queries.shape[1]==self.d) or
              (inverse is not None and inverse.shape==(self.n,) and inverse.flags.c_contiguous
               and inverse.dtype==np.float32 and queries.shape[1]<self.d), 'invalid scale vector')
        return View(self.pointer,queries.ctypes.data,None if inverse is None else inverse.ctypes.data,
                    queries.shape[1],effort)


def search(arms, k, schedule=None):
    """One view for scoring, two for timing. Retain views and arrays until return."""
    n = len(arms[0][1])
    check(len(arms)==(1 if schedule is None else 2) and all(len(a[1])==n for a in arms)
          and n>0 and k in (10,11), 'invalid request count or k')
    views = (View*len(arms))(*(ix.view(q,inv,e) for ix,q,inv,e in arms))
    values = np.empty((n,k),np.float32)
    ids = np.empty((n,k),np.int64)
    output = np.empty(n,np.int64)
    pointer = None
    if schedule is not None:
        schedule = np.ascontiguousarray(schedule,dtype=np.int32)
        check(schedule.shape==(n,2),'expected a query and key for each request')
        pointer = schedule.ctypes.data
    status = arms[0][0].lib.prefix_search(views,n,k,pointer,0 if pointer is None else min(50,n),
                                          values.ctypes.data,ids.ctypes.data,output.ctypes.data)
    check(status==0,'search failed with status '+str(status))
    check((output>=0).all() and (pointer is None or output.min()>0), 'invalid counts or timings')
    return ids, values, output
