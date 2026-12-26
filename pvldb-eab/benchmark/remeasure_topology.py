"""Separate the effects of changing HNSW links and materializing short vectors."""
import argparse
import ctypes as ct
import gc
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from run import Pin, build_index, faiss, np
from protocol import check, dump, fingerprint, read
from workload import load
from prefix_native import Index, View, native, reciprocals, search
from remeasure_prefix import audit_values, digest
from topology_plan import EXAMPLES, PATHS, PREPARED, SECOND, schedule


def extension(path):
    lib = native(path)
    lib.prefix_topology.argtypes = (ct.POINTER(View),ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,
                                    ct.c_void_p,ct.c_void_p,ct.c_void_p)
    lib.prefix_topology.restype = ct.c_int
    return lib


def invoke(edges, rows, q, scales, effort, k, timed=False):
    check(edges.n==rows.n and edges.pointer,'invalid graph')
    view = rows.view(q,scales,effort)
    n = len(q)
    ids = np.empty((n,k),np.int64)
    distances = np.empty((n,k),np.float32)
    counts = np.empty(n,np.int64)
    status = rows.lib.prefix_topology(ct.byref(view),edges.pointer,n,k,int(timed),
                                      distances.ctypes.data,ids.ctypes.data,counts.ctypes.data)
    check(status==0 and (counts>0).all(),'invalid graph search or timing')
    return ids,distances,counts


def compare(work, plan, pair, lib, build):
    cfg = plan['conf']
    big,r = pair
    order = np.random.default_rng(cfg['seed']+build).permutation(work.gallery)
    qt = work.queries['test']
    query,store,profile = {},{},{}
    for width in pair:
        z = work.prefix(width)
        query[width] = z[qt]
        rows = np.ascontiguousarray(z[order])
        ix,record = build_index('hnsw',cfg,rows,build)
        store[width] = Index(lib,ix)
        if width==big:
            start = perf_counter_ns()
            inv = reciprocals(rows,r)
            scale_ns = perf_counter_ns()-start
        else:
            record['links'] = int(faiss.serialize_index(ix,faiss.IO_FLAG_SKIP_STORAGE).nbytes)
            record['flat'] = int(faiss.serialize_index(faiss.downcast_index(ix.storage)).nbytes)
            check(record['bytes']==record['links']+record['flat']-4,'serialization mismatch')
        profile[str(width)] = record
        del ix,z,rows
    def path(variant,queries,effort=16,timed=False):
        edges = store[r if variant in SECOND else big]
        data = store[r if variant in PREPARED else big]
        scale = inv if variant in ('prefix','links') else None
        ids,values,times = invoke(edges,data,queries,scale,effort,work.k,timed)
        if not timed and edges is data:
            same,_,counts = search([(data,queries,scale,effort)],work.k)
            check(np.array_equal(same,ids) and np.array_equal(counts,times),
                  'topology control differs from prefix implementation')
        return ids,values,times

    scores,expected = {},{}
    for name in ('key0',*PATHS):
        width = big if name in ('key0','wide') else r
        ids,values,counts = path('wide' if name=='key0' else name,query[width],32 if name=='key0' else 16)
        expected[name] = ids
        scores[name] = dict(map10=work.score(ids,qt,order),distances=int(counts.sum()),
                            max_error=audit_values(work,order,width,query[width],ids,values))
    changes = [int(np.count_nonzero(expected[a]!=expected[b]))
               for a,b in [('prefix','packed'),('links','split')]]
    jobs = schedule(cfg['seed'],build)
    ns = np.empty((len(jobs)*5,len(qt)),dtype='<i8')
    with Pin(cfg['cpu']):
        wall,thread = perf_counter_ns(),thread_time_ns()
        for rep,variants in enumerate(jobs):
            which = np.random.default_rng(cfg['seed']+90000+build*100+rep).permutation(len(qt))
            q = {w:query[w][which] for w in pair}
            for i,name in enumerate(variants):
                ids,_,ticks = path(name,q[big if name=='wide' else r],timed=True)
                check(np.array_equal(ids,expected[name][which]),'rankings changed while timing')
                ns[rep*5+i] = np.sort(ticks)
        phase = [perf_counter_ns()-wall,thread_time_ns()-thread]
    for index in store.values():
        index.close()
    return dict(build=build,widths=list(pair),profiles=profile,scale_ns=scale_ns,
                scores=scores,changed=changes,order=jobs,sha256=fingerprint(ns),phase_ns=phase),ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,help='directory of study input arrays')
    p.add_argument('--reference',type=Path,help='data/design inside a replay bundle')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--demo',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--lib',type=Path,required=True,help='build with --topology')
    args = p.parse_args()
    check((args.demo and args.inputs is None and args.reference is None) or
          (not args.demo and args.inputs and args.reference),'supply --inputs and --reference or --demo')
    lib = extension(args.lib)
    faiss.omp_set_num_threads(1)
    for cell,widths in ({'demo':(48,16)} if args.demo else EXAMPLES).items():
        print(cell,widths,flush=True)
        source = None if args.demo else args.inputs/(cell+'.npz')
        work = load(source)
        work.project()
        if args.demo:
            from protocol import settings
            plan = dict(conf=settings(work.d,len(work.gallery),threads=2))
        else:
            plan = read(args.reference/cell/'plan.json')
            check(work.meta==plan['sample'] and set(widths)<=set(plan['bank']),'different study workload')
            # Check the exact scores on the rows actually used in this diagnostic.
            qt = work.queries['test']
            refs = read(args.reference/cell/'exact_test.json')
            for r in (*widths,work.d):
                z = work.prefix(r)
                idx = faiss.IndexFlatL2(r)
                idx.add(z[work.gallery])
                scores = work.score(idx.search(z[qt],work.k)[1],qt,work.gallery)
                check(scores==refs[plan['conf']['grid'].index(r)],'different exact reference')
                del idx,z
        meta = dict(plan=plan,widths=list(widths),native=digest(args.lib),numpy=np.__version__,
                    faiss=faiss.__version__,origin='demo' if not source else digest(source))
        dest = args.out/cell
        if dest.exists():
            check(args.resume and read(dest/'.private-run')==meta,'different or existing run')
        else:
            dest.mkdir(parents=True)
            dump(dest/'.private-run',meta)
        for b in range(3):
            stem = dest/f'block_{b}'
            if args.resume and stem.with_suffix('.json').is_file():
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as f:
                    check(fingerprint(f['ns'])==read(stem.with_suffix('.json'))['sha256'],'invalid timing')
                continue
            rec,ns = compare(work,plan,widths,lib,b)
            np.savez_compressed(stem.with_suffix('.npz'),ns=ns)
            dump(stem.with_suffix('.pending'),rec)
            stem.with_suffix('.pending').replace(stem.with_suffix('.json'))
            gc.collect()
            print(cell,b,'checked',ns.size,'timed queries',flush=True)


if __name__=='__main__':
    main()
