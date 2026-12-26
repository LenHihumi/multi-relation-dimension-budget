"""Run exact, HNSW and IVF comparisons on one workload or a self-contained example."""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import faiss

from protocol import (FAMILIES, GRID, candidates, check, decisions, depths, dump, fingerprint, read,
                      select, settings, test_schedule, tune_schedule)
from workload import load


class Pin:
    """Optionally pin the calling thread during the timing loop, restoring previous affinity."""
    def __init__(self, cpu):
        self.cpu = cpu

    def __enter__(self):
        if self.cpu is None:
            return
        if os.name == 'nt':
            import ctypes as ct
            lib = ct.WinDLL('kernel32', use_last_error=True)
            lib.GetCurrentThread.restype = ct.c_void_p
            self.thread = lib.GetCurrentThread()
            self.set_mask = lib.SetThreadAffinityMask
            self.set_mask.argtypes = (ct.c_void_p,ct.c_size_t)
            self.set_mask.restype = ct.c_size_t
            self.saved = self.set_mask(self.thread,1<<self.cpu)
            check(self.saved,'cannot pin timing thread')
        else:
            self.saved = os.sched_getaffinity(0)
            os.sched_setaffinity(0,{self.cpu})

    def __exit__(self,*args):
        if self.cpu is not None:
            if os.name=='nt':
                check(self.set_mask(self.thread,self.saved),'cannot restore affinity')
            else:
                os.sched_setaffinity(0,self.saved)


def curve(work, conf, part, save_ap=None):
    q = work.queries[part]
    scores = []
    for r in conf['grid']:
        z = work.prefix(r)
        ix = faiss.IndexFlatL2(r)
        ix.add(z[work.gallery])
        scores.append(work.score(ix.search(z[q],work.k)[1],q,work.gallery,per_query=True))
        del ix,z
    ap = np.stack(scores)
    if save_ap is not None:
        permutation = np.random.default_rng(conf['seed']+60001).permutation(len(q))
        np.savez_compressed(save_ap,ap=ap[:,:,permutation])
    scores = ap.mean(axis=2).tolist()
    check(min(scores[-1])>0, 'zero full-dimensional mAP on '+part)
    return scores


def params(family, effort):
    if family=='hnsw':
        p = faiss.SearchParametersHNSW()
        p.efSearch = effort
    else:
        p = faiss.SearchParametersIVF()
        p.nprobe = effort
    return p


def build_index(family, conf, rows, build):
    d = rows.shape[1]
    if family=='hnsw':
        ix = faiss.IndexHNSWFlat(d,conf['M'])
        ix.hnsw.efConstruction = conf['ef_construction']
    else:
        ix = faiss.IndexIVFFlat(faiss.IndexFlatL2(d),d,conf['nlist'],faiss.METRIC_L2)
        ix.cp.seed = conf['seed']+build
        ix.cp.niter = conf['niter']
        ix.cp.max_points_per_centroid = len(rows)
    faiss.omp_set_num_threads(conf['threads'])
    train = 0
    try:
        if not ix.is_trained:
            start = perf_counter_ns()
            ix.train(rows)
            train = perf_counter_ns()-start
        start = perf_counter_ns()
        ix.add(rows)
        insert = perf_counter_ns()-start
    finally:
        faiss.omp_set_num_threads(1)
    check(ix.ntotal==len(rows),'incomplete index')
    return ix,dict(train_ns=train,insert_ns=insert,bytes=int(faiss.serialize_index(ix).nbytes))


def make_profiles(work, plan, family, build):
    conf = plan['conf']
    order = np.random.default_rng(conf['seed']+build).permutation(work.gallery)
    indexes, profiles = {}, {}
    tune = work.queries['tuning']
    test = work.queries['test']
    ref = plan['tuning'][-1]
    for r in plan['bank']:
        z = work.prefix(r)
        ix, detail = build_index(family,conf,np.ascontiguousarray(z[order]),build)
        detail['tune'] = []
        for effort in conf['efforts'][family]:
            found = ix.search(z[tune], work.k, params=params(family,effort))[1]
            detail['tune'].append(work.score(found,tune,order))
            if (np.asarray(detail['tune'])/ref >= conf['targets']).any(axis=0).all():
                break
        choice = depths(conf,family,detail['tune'],ref)
        detail['choice'] = choice
        profiles[str(r)] = detail
        indexes[r] = (ix,z[tune],z[test],[params(family,e) for e in choice['effort']])
        print(f"  {family} build {build+1} width {r} "
              f"effort {choice['effort']} tune_pass {choice['passed']}",flush=True)
        del z
    return profiles,indexes,order


def sequence(n, seed, pct):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(n)
    types = rng.permutation(n)>=round(n*pct/100)
    return [(int(i),int(types[i])) for i in ids]


def measurement(indexes, ranks, schedule, phase, k):
    arms = [(indexes[r][0],indexes[r][phase],indexes[r][3][j]) for j,r in enumerate(ranks)]
    ready = [(arms[j][0],arms[j][1][i:i+1],arms[j][2]) for i,j in schedule]
    for ix,q,p in ready[:50]:
        ix.search(q,k,params=p)
    ns = []
    for ix,q,p in ready:
        start = perf_counter_ns()
        ix.search(q,k,params=p)
        ns.append(perf_counter_ns()-start)
    check(min(ns)>0, 'insufficient timer resolution')
    return np.sort(ns)


def time_jobs(conf, schedules, build, indexes, n, k, phase):
    seq = {}
    matrix = np.empty((len(schedules),n),dtype='<i8')
    with Pin(conf['cpu']):
        for i,task in enumerate(schedules):
            rep,pct = task[:2]
            ranks = task[2] if phase==1 or task[4]=='single' else task[3]
            if (rep,pct) not in seq:
                seed = conf['seed']+30000*phase+1000*build+rep
                seq[rep,pct] = sequence(n,seed,pct)
            matrix[i] = measurement(indexes,ranks,seq[rep,pct],phase,k)
    return matrix


def run_build(work, plan, dest, family, build, exact_test):
    conf = plan['conf']
    name = f'{family}_{build}'
    profiles,indexes,order = make_profiles(work,plan,family,build)
    options = candidates(conf,plan['calibration'],plan['tuning'],profiles)
    tune_schedule_ = list(tune_schedule(conf,build,options['layouts']))
    print(name,'tuning layouts:',len(options['layouts']),flush=True)
    tune_times = time_jobs(conf,tune_schedule_,build,indexes,len(work.queries['tuning']),work.k,1)
    finalists = select(conf,profiles,tune_schedule_,tune_times)
    test_schedule_ = list(test_schedule(conf,build,finalists))
    # No evaluation statistics are used to generate finalists or the schedule.
    frozen = dict(family=family,build=build,profiles=profiles,options=options,
                  tune_schedule=tune_schedule_,choices=finalists,test_schedule=test_schedule_)
    dump(dest/(name+'.pending'),frozen)
    if exact_test is None:
        exact_test = curve(work,conf,'test',dest/'test_ap.npz')
        dump(dest/'exact_test.json',exact_test)
    q = work.queries['test']
    for r,(ix,_,vectors,settings_) in indexes.items():
        stats = profiles[str(r)]
        by_effort = {}
        for j,e in enumerate(stats['choice']['effort']):
            if e not in by_effort:
                found = ix.search(vectors,work.k,params=settings_[j])[1]
                by_effort[e] = work.score(found,q,order)
        stats['test_map10'] = [by_effort[e][j] for j,e in enumerate(stats['choice']['effort'])]
    print(name,'paired evaluation rounds:',len(test_schedule_)//2,flush=True)
    test_times = time_jobs(conf,test_schedule_,build,indexes,len(q),work.k,2)
    frozen.update(tune_sha256=fingerprint(tune_times),test_sha256=fingerprint(test_times))
    with (dest/(name+'.npz')).open('wb') as f:
        np.savez_compressed(f,tune=tune_times,test=test_times)
    dump(dest/(name+'.pending'),frozen)
    (dest/(name+'.pending')).replace(dest/(name+'.json'))
    return exact_test


def prepare(work, conf, families):
    print('Exact calibration and tuning sweeps:',len(conf['grid']),'widths',flush=True)
    work.project()
    cal = curve(work,conf,'calibration')
    tune = curve(work,conf,'tuning')
    bank = decisions(conf,cal)
    return dict(protocol=1,conf=conf,families=list(families),sample=work.meta,calibration=cal,
                tuning=tune,**bank,python=platform.python_version(),os=platform.system(),
                numpy=np.__version__,faiss=faiss.__version__,faiss_flags=faiss.get_compile_options().strip())


def run(args):
    source = args.input
    work = load(source)
    fixed = ()
    if source is not None:
        with np.load(source,allow_pickle=False) as data:
            if 'fixed' in data:
                fixed = data['fixed'].tolist()
    conf = settings(work.d,len(work.gallery),grid=args.widths or GRID,target=args.targets,
                    shares=args.shares,builds=args.builds,rounds=args.rounds,tune_rounds=args.tune_rounds,
                    cap=args.cap,seed=args.seed,lists=args.lists,threads=args.threads,cpu=args.cpu,fixed=fixed)
    faiss.omp_set_num_threads(1)
    dest = args.out
    resumed = dest.exists()
    check(not resumed or args.resume,'choose an unused output path or use --resume with the same inputs')
    check(len(set(args.families))==len(args.families),'duplicate index family')
    plan = prepare(work,conf,args.families)
    # A separate local digest prevents mixing query/label inputs if resuming after a restart.
    origin = 'demo_v2'
    if source is not None:
        with source.open('rb') as f:
            origin = hashlib.file_digest(f,'sha256').hexdigest()
    if resumed:
        check((dest/'.private-origin').read_text('ascii')==origin and read(dest/'plan.json')==plan,
              'different data, plan or environment, start a fresh run')
    else:
        dest.mkdir(parents=True)
        (dest/'.private-origin').write_text(origin,'ascii')
        dump(dest/'plan.json',plan)
    print('Candidate bank',plan['bank'],'calibration first widths',plan['first'],flush=True)
    if args.plan_only:
        return
    exact_test = read(dest/'exact_test.json') if (dest/'exact_test.json').exists() else None
    for build in range(conf['builds']):
        for family in args.families[::(-1 if build%2 else 1)]:
            if resumed and (dest/f'{family}_{build}.json').is_file():
                check((dest/f'{family}_{build}.npz').exists() and exact_test is not None,
                      'incomplete saved build')
                continue
            exact_test = run_build(work,plan,dest,family,build,exact_test)
            gc.collect()
    from results import summarize, export
    tables = summarize(dest)
    export(dest/'tables',tables)
    print('Test decisions:',dest/'tables/outcomes.csv',flush=True)
    for item in tables['outcomes']:
        print(item['family'],f"{item['share']}% key 0",'p'+str(item['percentile']),item['direction'])


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input',type=Path,help='NPZ with x, split IDs, labels or qrels')
    source.add_argument('--demo',action='store_true',help='generate a small crossed-label workload')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--families',nargs='+',choices=FAMILIES,default=list(FAMILIES))
    parser.add_argument('--widths',nargs='+',type=int,help='PCA widths, full width always added')
    parser.add_argument('--shares',nargs='+',type=int,default=[10,50,90],help='percentage of requests for the first key (key 0)')
    parser.add_argument('--targets',nargs=2,type=float,default=[.95,.95],help='per-key retention goals')
    parser.add_argument('--cap',type=float,default=2.,help='multiple of smallest eligible shared bytes')
    parser.add_argument('--lists',type=int,default=256,help='upper bound for IVF nlist')
    parser.add_argument('--seed',type=int,default=20261253)
    parser.add_argument('--threads',type=int,default=6,help='build threads, search always uses one')
    parser.add_argument('--cpu',type=int,help='optional logical CPU for single-query timings')
    parser.add_argument('--builds',type=int,default=3)
    parser.add_argument('--rounds',type=int,default=6,help='even number of paired test rounds')
    parser.add_argument('--tune-rounds',type=int,default=3)
    parser.add_argument('--plan-only',action='store_true',help='exact calibration and tuning only')
    parser.add_argument('--resume',action='store_true',help='verify plan and reuse completed builds')
    return parser.parse_args()


if __name__=='__main__':
    try:
        run(cli())
    except (ValueError,OSError) as err:
        sys.exit(str(err))
