"""Fresh matched and independently tuned prefix comparisons. Requires the C++ search library."""
import argparse
import gc
import hashlib
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from run import Pin, build_index, curve, faiss, np, params, prepare, sequence
from workload import load
from protocol import FAMILIES, PAPER_CELLS, check, dump, fingerprint, read, settings
from prefix_native import Index, native, reciprocals, search
from prefix_protocol import (CLASSES, catalog, freeze, mode, modes, sufficient, tune_jobs, used)


def audit_values(work, order, r, q, ids, values):
    """Compare to explicitly normalized short rows, with self still present."""
    take = min(len(q),32)
    loc = ids[:take]
    valid = loc>=0
    x = work.scores[order[np.maximum(loc,0)],:r]
    x = x/np.linalg.norm(x,axis=2,keepdims=True)
    expected = np.einsum('ij,ikj->ik',q[:take],x)
    error = float(np.max(np.abs(values[:take][valid]+expected[valid]),initial=0))
    check(error<2e-5,'candidate score mismatch')
    return error


def build_bank(work, plan, family, build, lib):
    conf = plan['conf']
    order = np.random.default_rng(conf['seed']+build).permutation(work.gallery)
    tune = work.queries['tuning']
    steps = conf['efforts'][family]
    active = list(modes(plan))
    profiles, traces, indexes, scales = {}, {}, {}, {}
    queries = {}
    for w in plan['bank']:
        z = work.prefix(w)
        rows = np.ascontiguousarray(z[order])
        queries[w] = (z[tune],z[work.queries['test']])
        ix,record = build_index(family,conf,rows,build)
        store = indexes[w] = Index(lib,ix)
        profiles[str(w)] = record
        # Check the unshortened search against one-query calls to the stock implementation.
        sample = queries[w][0][:32]
        p = params(family,steps[0])
        orig = np.vstack([ix.search(x[None,:],work.k,params=p)[1] for x in sample])
        found = search([(store,sample,None,steps[0])],work.k)[0]
        record['control_slots'] = int(orig.size)
        record['control_changed'] = int((orig!=found).sum())
        del ix,z
        for big,r,keys in active:
            if big!=w:
                continue
            scale,elapsed = None,0
            if big!=r:
                start = perf_counter_ns()
                scale = reciprocals(rows,r)
                elapsed = perf_counter_ns()-start
                check(scale.nbytes==len(order)*4,'incorrect scale vector size')
            scales[big,r] = scale
            scores = []
            q = queries[r][0]
            entry = dict(scale_ns=elapsed,tune=scores,max_error=0.)
            for step in steps:
                found,values,_ = search([(store,q,scale,step)],work.k)
                entry['max_error'] = max(entry['max_error'],audit_values(work,order,r,q,found,values))
                scores.append(work.score(found,tune,order))
                if sufficient(scores,plan['tuning'][-1],conf['targets'],keys):
                    break
            traces[f'{big}/{r}'] = entry
        del rows
    return order,profiles,traces,indexes,scales,queries


def measure(work, plan, build, jobs, view, groups=None, expected=None):
    conf = plan['conf']
    test = groups is not None
    n = len(work.queries['test' if test else 'tuning'])
    out = np.empty((len(jobs),n),dtype='<i8')
    permutations = {}
    with Pin(conf['cpu']):
        wall,thread = perf_counter_ns(),thread_time_ns()
        for i,job in enumerate(jobs):
            rep,pct = job[:2]
            if (rep,pct) not in permutations:
                seed = conf['seed']+(60000 if test else 30000)+1000*build+rep
                permutations[rep,pct] = np.array(sequence(n,seed,pct),dtype=np.int32)
            seq = permutations[rep,pct]
            a = groups[job[2]][1+job[3]] if test else job[2]
            modes_ = [mode(a,j) for j in (0,1)]
            arms = [view(*m,int(test)) for m in modes_]
            ids,_,ticks = search(arms,work.k,seq)
            if test:
                for j,m in enumerate(modes_):
                    mask = seq[:,1]==j
                    check(np.array_equal(ids[mask],expected[m][seq[mask,0]]),
                          'timed and scored rankings differ')
            out[i] = np.sort(ticks)
        phase_ns = [perf_counter_ns()-wall,thread_time_ns()-thread]
    return out,phase_ns


def one(cell, work, plan, family, build, lib, dest, ref):
    name = f'{family}_{build}'
    conf = plan['conf']
    print(cell,name,'building',len(plan['bank']),'widths',flush=True)
    order,profiles,traces,indexes,scales,queries = build_bank(work,plan,family,build,lib)

    def view(w,r,e,phase):
        return indexes[w],queries[r][phase],scales[w,r],e

    _,budget,items = catalog(plan,family,profiles,traces)
    jobs = tune_jobs(conf,build,items)
    print(cell,name,'budget',budget,'classes',[sum(a[0]==k for a in items) for k in CLASSES],
          'tuning rounds',len(jobs),flush=True)
    tune,tune_phase = measure(work,plan,build,jobs,view)
    record = dict(family=family,build=build,profiles=profiles,traces=traces,tune_sha256=fingerprint(tune),
                  **freeze(cell,plan,family,build,profiles,traces,tune))
    pending = dest/(name+'.pending')
    dump(pending,record)
    # Selection has closed. Reuse exact references only after checking this new projection.
    if not (dest/'.exact-checked').exists():
        exact = curve(work,conf,'test')
        if ref:
            check(exact==read(ref/'exact_test.json'),'different exact test scores')
        else:
            dump(dest/'exact_test.json',exact)
        dump(dest/'.exact-checked',True)
    print(cell,name,'test rounds',len(record['test_schedule']),flush=True)
    ann,expected = {},{}
    for w,r,e in used(record['groups']):
        found,values,counts = search([view(w,r,e,1)],work.k)
        expected[w,r,e] = found
        ann[f'{w}/{r}/{e}'] = dict(map10=work.score(found,work.queries['test'],order),
                                    distances=int(counts.sum()),
                                    max_error=audit_values(work,order,r,queries[r][1],found,values))
    test,test_phase = measure(work,plan,build,record['test_schedule'],view,record['groups'],expected)
    for store in indexes.values():
        store.close()
    record.update(test_sha256=fingerprint(test),ann=ann,phase_ns=[tune_phase,test_phase])
    with (dest/(name+'.npz')).open('wb') as f:
        np.savez_compressed(f,tune=tune,test=test)
    dump(pending,record)
    pending.replace(dest/(name+'.json'))
    print(cell,name,'done',tune.size+test.size,'timed',flush=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(cell, source, ref, dest, args, lib):
    faiss.omp_set_num_threads(1)
    work = load(source)
    if source:
        plan = read(ref/'plan.json')
        conf = plan['conf']
        actual = prepare(work,conf,FAMILIES)
        check(all(plan[k]==actual[k] for k in ('sample','calibration','tuning','bank','first','conf')),
              'different input, split or projection')
    else:
        conf = settings(work.d,len(work.gallery),threads=2)
        plan = prepare(work,conf,FAMILIES)
    meta = dict(cell=cell,origin=digest(source) if source else 'demo',plan=plan,faiss=faiss.__version__,
                numpy=np.__version__,native=digest(args.lib),flags=faiss.get_compile_options().strip())
    if dest.exists():
        check(args.resume and read(dest/'.private-run')==meta,'different run or existing output')
    else:
        dest.mkdir(parents=True)
        dump(dest/'.private-run',meta)
        if not source:
            dump(dest/'plan.json',plan)
    for build in range(conf['builds']):
        for family in FAMILIES[::(-1 if build%2 else 1)]:
            base = dest/f'{family}_{build}'
            if args.resume and base.with_suffix('.json').is_file():
                rec = read(base.with_suffix('.json'))
                with np.load(base.with_suffix('.npz'),allow_pickle=False) as z:
                    check(all(fingerprint(z[k])==rec[k+'_sha256'] for k in ('test','tune'))
                          and (dest/'.exact-checked').is_file(),'incomplete block')
                continue
            one(cell,work,plan,family,build,lib,dest,ref)
            gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--inputs',type=Path,help='directory with workload NPZ files named by cell')
    g.add_argument('--demo',action='store_true')
    p.add_argument('--cells',nargs='+',choices=PAPER_CELLS,default=list(PAPER_CELLS))
    p.add_argument('--reference',type=Path,help='directory containing the data/design workloads')
    p.add_argument('--lib',type=Path,required=True,help='locally built prefix.dll or prefix.so')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    check(args.demo==(args.reference is None),'supply --reference for study inputs only')
    lib = native(args.lib)
    if args.demo:
        run('demo',None,None,args.out,args,lib)
    else:
        for cell in args.cells:
            run(cell,args.inputs/(cell+'.npz'),args.reference/cell,args.out/cell,args,lib)


if __name__=='__main__':
    main()
