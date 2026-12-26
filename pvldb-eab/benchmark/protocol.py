"""Pure NumPy decisions. No access to test scores when choosing a width or depth."""
from __future__ import annotations

from itertools import product
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

GRID = (8,12,16,24,32,40,48,56,64,80,96,112,128,160,192,224,258,320,
        384,448,512,640,768,896,1075,1280,1536,1792,2048,3072,4096)
QUANTILES = (50, 95)
PAPER_CELLS = ('clip_vitl14__inshop', 'clip_vitl14__instre', 'dinov3_vitl16__instre',
               'siglip2_so400m__instre', 'zap_clip', 'zap_gist')
FAMILIES = ('hnsw', 'ivf')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dump(filename, data):
    Path(filename).write_text(json.dumps(data, indent=1, allow_nan=False)+'\n', 'utf8', newline='\n')


def read(filename):
    return json.loads(Path(filename).read_text('utf8'))


def fingerprint(arr):
    return sha256(np.ascontiguousarray(arr).view('uint8')).hexdigest()


def settings(dim, n, *, grid=GRID, target=(.95,.95), shares=(10,50,90), builds=3, rounds=6,
             tune_rounds=3, cap=2., seed=20261253, lists=256, threads=6, cpu=None, fixed=()):
    check(len(target)==2 and all(0 < v <= 1 for v in target), 'two retention targets in (0,1] required')
    check(len(shares)>0 and len(set(shares))==len(shares) and all(0<=v<=100 for v in shares),
          'supply distinct integer shares from 0 to 100')
    check(threads>=1 and lists>=1 and dim>0 and n>10 and builds>0 and rounds>=2 and
          rounds%2==0 and tune_rounds>0 and 1<=cap<1e10 and 0<=seed<2**30, 'invalid study settings')
    ranks = sorted(set([int(r) for r in grid if r<=dim]+[dim]))
    check(ranks[0]>0 and all(len(v)==2 and all(r in ranks for r in v) for v in fixed),
          'invalid width or proposal')
    nlist = max(1, min(lists, n//40))
    probes = sorted({2**i for i in range(nlist.bit_length())} | {nlist})
    return dict(grid=ranks, targets=list(target), shares=list(shares), builds=builds, rounds=rounds,
                tune_rounds=tune_rounds, cap=cap, seed=seed, threads=threads, cpu=cpu,
                fixed=[list(v) for v in sorted(set(map(tuple,fixed)))],
                nlist=nlist, niter=15, M=32, ef_construction=200,
                efforts=dict(hnsw=[16,32,64,128,256],ivf=probes))


def ratio(scores, full):
    denom = np.asarray(full, dtype=float)
    x = np.asarray(scores, dtype=float)
    check(denom.shape==(2,) and (denom>0).all() and (denom<=1).all(),
          'undefined retention for a nonpositive or invalid full-width reference')
    check(x.shape[-1]==2 and (x>=0).all() and (x<=1).all(), 'invalid mAP')
    return x / denom


def decisions(conf, calibration):
    """Build a small candidate bank from the calibration curve. Always include a full reference."""
    grid = conf['grid']
    rel = ratio(calibration, calibration[-1])
    check(rel.shape == (len(grid), 2), 'inconsistent calibration grid')
    chosen = {int(r) for pair in conf['fixed'] for r in pair}
    first = []
    # Tightening applies to the tolerated loss. The 95% default gives 95, 97 and 99%.
    for mult in (1., .6, .2):
        goal = 1 - mult*(1-np.array(conf['targets']))
        good = rel >= goal
        row = []
        for passes in (good[:,0], good[:,1], good.all(axis=1)):
            j = int(np.flatnonzero(passes)[0])
            row.append(grid[j])
            chosen.add(grid[j])
            if mult==1.:
                chosen.add(grid[min(j+1,len(grid)-1)])
        first.append(dict(goal=goal.tolist(), widths=row))
    return dict(bank=sorted(chosen), first=first)


def depths(conf, family, tune, full):
    """Choose each key's smallest passing effort. Use the largest for failed diagnostics."""
    effort = conf['efforts'][family]
    check(0<len(tune)<=len(effort),'invalid tuning trace')
    allowed = ratio(tune, full) >= np.array(conf['targets'])
    outcome = allowed.any(axis=0)
    check(outcome.all() or len(tune)==len(effort), 'premature tuning stop')
    check(len(tune)==1 or not allowed[:-1].any(axis=0).all(), 'extra tuning after both pass')
    chosen = [int(np.argmax(allowed[:,j])) if ok else len(effort)-1 for j,ok in enumerate(outcome)]
    return dict(effort=[effort[i] for i in chosen], passed=outcome.tolist(),
                map10=[tune[i][j] for j,i in enumerate(chosen)])


def size(pair, profiles):
    return sum(profiles[str(r)]['bytes'] for r in set(pair))


def candidates(conf, cal, tune, profiles):
    """Only calibration and tuning inputs. Keep ineligible widths in the cost accounting."""
    by_role = [[], []]
    cm = ratio(cal, cal[-1])
    tm = ratio(tune, tune[-1])
    for r in decisions(conf, cal)['bank']:
        i = conf['grid'].index(r)
        for j,t in enumerate(conf['targets']):
            if min(cm[i,j],tm[i,j])>=t and profiles[str(r)]['choice']['passed'][j]:
                by_role[j].append(r)
    shared = sorted(set(by_role[0]) & set(by_role[1]))
    if not shared:
        return dict(eligible=by_role, budget=0, layouts=[])
    budget = int(conf['cap']*min(size((r,r),profiles) for r in shared))
    layouts = [list(p) for p in product(*by_role) if size(p,profiles)<=budget]
    return dict(eligible=by_role, budget=budget, layouts=layouts)


def tune_schedule(conf, build, layouts):
    rng = np.random.default_rng(conf['seed']+10000+build)
    jobs = [(pct, pair) for pct in conf['shares'] for pair in layouts]
    for rep in range(conf['tune_rounds']):
        for i in rng.permutation(len(jobs)):
            yield [rep, *jobs[i]]


def select(conf, profiles, schedule, timing):
    """Timing is a row-sorted matrix in ns. Each row represents one mixed round."""
    by_job = {}
    for (rep,pct,pair), value in zip(schedule, timing, strict=True):
        by_job.setdefault((pct,tuple(pair)),[]).append(np.percentile(value, QUANTILES)*.001)
    estimates = {}
    for job, observations in by_job.items():
        check(len(observations)==conf['tune_rounds'], 'incomplete tuning rounds')
        estimates[job] = np.median(observations,axis=0)
    result = []
    for pct in conf['shares']:
        for i,q in enumerate(QUANTILES):
            entry = dict(share=pct, percentile=q)
            def cost(pair):
                return float(estimates[pct,pair][i]), size(pair,profiles), pair
            for name, shared in [('single', True), ('split', False)]:
                possible = [pair for p,pair in estimates if p==pct and (pair[0]==pair[1])==shared]
                if not possible:
                    entry[name], entry[name+'_us'], entry['small_'+name] = None,None,None
                    continue
                fastest = min(possible, key=cost)
                entry[name] = list(fastest)
                entry[name+'_us'] = cost(fastest)[0]
                entry['small_'+name] = list(min(possible, key=lambda x:(size(x,profiles),x)))
            entry['prefer'] = ('none' if entry['single'] is None else 'split' if entry['split'] and
                               entry['split_us']<entry['single_us'] else 'single')
            result.append(entry)
    return result


def test_schedule(conf, build, choices):
    jobs = sorted({(r['share'],tuple(r['single']),tuple(r['split'])) for r in choices if r['split']})
    rng = np.random.default_rng(conf['seed']+20000+build)
    start = rng.integers(0,2,size=len(jobs))
    for rep in range(conf['rounds']):
        for i in rng.permutation(len(jobs)):
            pct,single,split = jobs[i]
            names = ['single','split']
            if (start[i]+rep)%2:
                names.reverse()
            for name in names:
                yield [rep,pct,list(single),list(split),name]


def validate_layout(conf, widths, test, profiles):
    """Exact and ANN evaluation use the same sample's full exact reference."""
    if widths is None:
        return 'absent'
    reasons = []
    for j, (rank, threshold) in enumerate(zip(widths,conf['targets'])):
        rec = profiles[str(rank)]
        if not rec['choice']['passed'][j]:
            reasons.append('tune'+str(j))
        if test[conf['grid'].index(rank)][j]/test[-1][j]<threshold:
            reasons.append('exact'+str(j))
        if rec['test_map10'][j]/test[-1][j]<threshold:
            reasons.append('ann'+str(j))
    return ','.join(reasons) or 'pass'
