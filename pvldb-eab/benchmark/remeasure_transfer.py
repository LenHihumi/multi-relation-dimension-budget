"""Remeasure five HNSW paths at fixed widths on different shoe products. No tuning."""
from pathlib import Path
from time import perf_counter_ns,thread_time_ns
import argparse
import ctypes as ct
import gc

from run import Pin,build_index,faiss,np,sequence
from workload import load
from protocol import check,dump,fingerprint,read
from prefix_native import Index,View,reciprocals,search
from remeasure_prefix import audit_values,digest
from remeasure_topology import extension,invoke
from topology_plan import PATHS,SECOND,PREPARED
from transfer_plan import WIDTHS,ROUNDS,SEED,jobs


def library(path):
    lib = extension(path)
    lib.prefix_mixed.argtypes = (ct.POINTER(View),ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,
                                 ct.c_void_p,ct.c_void_p,ct.c_void_p)
    lib.prefix_mixed.restype = ct.c_int
    return lib


def mixed(arm0,arm1,edges,seq,k):
    n = len(seq)
    check(seq.dtype==np.int32 and seq.flags.c_contiguous and seq.shape==(n,2)
          and all(len(a[1])==n for a in (arm0,arm1)),'invalid sequence')
    views = (View*2)(*(h.view(q,scale,16) for h,q,scale in [arm0,arm1]))
    ids = np.empty((n,k),np.int64)
    values = np.empty((n,k),np.float32)
    times = np.empty(n,dtype='<i8')
    code = edges.lib.prefix_mixed(views,edges.pointer,n,k,seq.ctypes.data,
                                 values.ctypes.data,ids.ctypes.data,times.ctypes.data)
    check(code==0 and (times>0).all(),'mixed search failed')
    return ids,times


def reference(work):
    exact = {}
    q = work.queries['test']
    for w in sorted({r for pair in WIDTHS for r in pair}|{work.d}):
        z = work.prefix(w)
        ix = faiss.IndexFlatL2(w)
        ix.add(z[work.gallery])
        exact[str(w)] = work.score(ix.search(z[q],work.k)[1],q,work.gallery)
        del ix,z
    return exact


def compare(work,conf,lib,b):
    order = np.random.default_rng(SEED+b).permutation(work.gallery)
    qt = work.queries['test']
    query,bank,profiles,scales = {},{},{},{}
    for width in sorted({w for p in WIDTHS for w in p}):
        z = work.prefix(width)
        rows = np.ascontiguousarray(z[order])
        query[width] = z[qt]
        ix,record = build_index('hnsw',conf,rows,b)
        bank[width] = Index(lib,ix)
        if width in (24,32):
            record['links'] = int(faiss.serialize_index(ix,faiss.IO_FLAG_SKIP_STORAGE).nbytes)
            record['flat'] = int(faiss.serialize_index(faiss.downcast_index(ix.storage)).nbytes)
            check(record['bytes']==record['links']+record['flat']-4,'serialization mismatch')
        else:
            for r in (24,32):
                scales[width,r] = reciprocals(rows,r)
        profiles[str(width)] = record
        del ix,z,rows
    scores,answers,arms = [],{},{}
    for i,(big,r) in enumerate(WIDTHS):
        by_path = {}
        for name in PATHS:
            w = big if name=='wide' else r
            edges = bank[r if name in SECOND else big]
            vec = bank[r if name in PREPARED else big]
            inv = scales[big,r] if name in ('prefix','links') else None
            q = query[w]
            arms[i,name] = ((vec,q,inv),edges)
            ids,values,counts = invoke(edges,vec,q,inv,16,work.k)
            if edges is vec:
                orig,_,costs = search([(vec,q,inv,16)],work.k)
                check(np.array_equal(ids,orig) and np.array_equal(counts,costs),'rank or work mismatch')
            answers[i,name] = ids
            by_path[name] = dict(map10=work.score(ids,qt,order),distances=int(counts.sum()),
                                 max_error=audit_values(work,order,w,q,ids,values))
        scores.append(by_path)
    runs = jobs(b)
    ns = np.empty((len(runs)*5,len(qt)),dtype='<i8')
    with Pin(conf['cpu']):
        wall,thread = perf_counter_ns(),thread_time_ns()
        for pos,(rep,i,names) in enumerate(runs):
            seq = np.array(sequence(len(qt),SEED+2000+100*b+rep,10),dtype=np.int32)
            brand = seq[:,1]==0
            check(brand.sum()==100,'unexpected key share')
            for j,name in enumerate(names):
                arm1,edges = arms[i,name]
                ids,times = mixed(arms[i,'wide'][0],arm1,edges,seq,work.k)
                for key,path in enumerate(('wide',name)):
                    mask = seq[:,1]==key
                    check(np.array_equal(ids[mask],answers[i,path][seq[mask,0]]),
                          'timing changed ranks')
                ns[5*pos+j] = np.concatenate((np.sort(times[brand]),np.sort(times[~brand])))
        phases = [perf_counter_ns()-wall,thread_time_ns()-thread]
    for handle in bank.values():
        handle.close()
    return dict(build=b,profiles=profiles,scores=scores,order=runs,
                phase_ns=phases,sha256=fingerprint(ns)),ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True,help='output of shoe_holdout.py')
    p.add_argument('--reference',type=Path,required=True,help='original data/design')
    p.add_argument('--lib',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    lib = library(a.lib)
    faiss.omp_set_num_threads(1)
    conf = read(a.reference/'zap_clip/plan.json')['conf']
    check([conf[k] for k in ('M','ef_construction','cpu','threads')]==[32,200,8,6],
          'wrong reference settings')
    source = a.inputs/'shoe_transfer.npz'
    sample = read(a.inputs/'sample.json')
    work = load(source)
    check(work.k==10 and work.d==512 and len(work.queries['test'])==sample['queries']==1000
          and len(work.gallery)==sample['indexed'] and sample['product_overlap']==0,'split mismatch')
    work.project()
    stats = dict(sample=sample,exact=reference(work))
    meta = dict(origin=digest(source),stats=stats,native=digest(a.lib),conf=conf,seed=SEED,
                numpy=np.__version__,faiss=faiss.__version__)
    if a.out.exists():
        check(a.resume and read(a.out/'.private-run')==meta and read(a.out/'sample.json')==stats,
              'different or existing run')
    else:
        a.out.mkdir(parents=True)
        dump(a.out/'.private-run',meta)
        dump(a.out/'sample.json',stats)
    for b in range(3):
        stem = a.out/f'block_{b}'
        if a.resume and stem.with_suffix('.json').is_file():
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as f:
                check(fingerprint(f['ns'])==read(stem.with_suffix('.json'))['sha256'],'invalid timing')
            continue
        print('Starting shoe transfer build',b,flush=True)
        rec,ns = compare(work,conf,lib,b)
        check(ns.size==ROUNDS*len(WIDTHS)*5*1000,'incomplete timing')
        np.savez_compressed(stem.with_suffix('.npz'),ns=ns)
        dump(stem.with_suffix('.pending'),rec)
        stem.with_suffix('.pending').replace(stem.with_suffix('.json'))
        print('Checked',ns.size,'timed calls',flush=True)
        gc.collect()


if __name__=='__main__':
    main()
