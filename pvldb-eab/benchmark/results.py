"""Recompute eligibility, tuning and paired finalist comparisons from saved observations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from protocol import (QUANTILES, candidates, check, decisions, depths, fingerprint, ratio, read,
                      select, size, test_schedule, tune_schedule, validate_layout)

FILES = ('curves','crossings','profiles','screening','fixed','tuning','paired','finalists','outcomes')


def label(p):
    return '/'.join(map(str,p)) if p else ''


def bootstrap(ap, seed, repeats=2000):
    """Resample positions together. Undefined ratios are reported explicitly."""
    rng = np.random.default_rng(seed)
    n = ap.shape[-1]
    counts = np.empty((repeats,n),np.float64)
    for i in range(repeats):
        counts[i] = np.bincount(rng.integers(n,size=n),minlength=n)
    sums = ap.reshape(-1,n) @ counts.T
    sums = sums.reshape(*ap.shape[:2],repeats)
    out = {}
    for j in range(2):
        finite = sums[-1,j]>0
        keep = sums[:,j,finite]/sums[-1,j,finite]
        out[j] = (int(finite.sum()),np.percentile(keep,[2.5,97.5],axis=1) if finite.any() else None)
    return out


def add_curves(tables, path, plan, test):
    conf, sample = plan['conf'],plan['sample']
    grid = conf['grid']
    check(grid[-1]==sample['dim'] and grid==sorted(set(grid)), 'invalid grid')
    info = decisions(conf,plan['calibration'])
    check(info['bank']==plan['bank'] and info['first']==plan['first'], 'candidate set changed')
    with np.load(path/'test_ap.npz',allow_pickle=False) as z:
        ap = z['ap']
    check(ap.shape==(len(grid),2,sample['sizes']['test']) and np.isfinite(ap).all()
          and (ap>=0).all() and (ap<=1).all(),'test AP shape or bounds')
    np.testing.assert_allclose(test,ap.mean(axis=-1),rtol=0,atol=1e-12)
    intervals = bootstrap(ap,conf['seed']+70001)
    for part, curve in (('calibration',plan['calibration']),('tuning',plan['tuning']),('test',test)):
        scores = ratio(curve,curve[-1])
        check(scores.shape==(len(grid),2),'incomplete exact curve')
        for k,r in enumerate(grid):
            for j in range(2):
                ok, lim = intervals[j]
                limits = part=='test' and lim is not None
                tables['curves'].append(dict(part=part,key=j,width=r,map10=curve[k][j],
                     full=curve[-1][j],retention=scores[k,j],passed=int(scores[k,j]>=conf['targets'][j]),
                     in_bank=int(r in plan['bank']),resamples=ok if part=='test' else '',
                     lower=lim[0,k] if limits else '',upper=lim[1,k] if limits else ''))
        thresholds = np.array(conf['targets'])
        for tier in plan['first']:
            eligible = scores>=tier['goal']
            first = [grid[int(np.argmax(g))] for g in
                     (eligible[:,0],eligible[:,1],eligible.all(axis=1))]
            proposal = tier['widths']
            own = [scores[grid.index(r),j] for j,r in enumerate(proposal[:2])]
            shared = scores[grid.index(proposal[-1])]
            tables['crossings'].append(dict(part=part,target0=tier['goal'][0],target1=tier['goal'][1],
                first0=first[0],first1=first[1],joint=first[2],proposal0=proposal[0],
                proposal1=proposal[1],shared=proposal[2],own0=own[0],own1=own[1],shared0=shared[0],
                shared1=shared[1],own_pass=int(np.all(own>=thresholds)),
                shared_pass=int(np.all(shared>=thresholds))))


def verify_timing(times, schedule, n, sha):
    check(times.dtype==np.dtype('<i8') and times.shape==(len(schedule),n)
          and (times>0).all() and (np.diff(times,axis=1)>=0).all()
          and fingerprint(times)==sha,'sorted timing data or digest mismatch')


def add_profiles(tables,plan,test,block,head):
    conf, profiles = plan['conf'],block['profiles']
    family = block['family']
    check(sorted(map(int,profiles))==plan['bank'],'unexpected index widths')
    for r in plan['bank']:
        p = profiles[str(r)]
        check(p['bytes']>0 and p['insert_ns']>0 and (p['train_ns']>0 if family=='ivf' else
             p['train_ns']==0),'invalid index costs')
        choice = depths(conf,family,p['tune'],plan['tuning'][-1])
        check(choice==p['choice'],'wrong tuning choice')
        for j in range(2):
            k = conf['grid'].index(r)
            tables['profiles'].append(dict(**head,width=r,key=j,bytes=p['bytes'],
                train_s=p['train_ns']*1e-9,insert_s=p['insert_ns']*1e-9,effort=choice['effort'][j],
                tune_ann=choice['map10'][j]/plan['tuning'][-1][j],tune_pass=int(choice['passed'][j]),
                tune_exact=plan['tuning'][k][j]/plan['tuning'][-1][j],
                test_exact=test[k][j]/test[-1][j],test_map10=p['test_map10'][j],
                test_ann=ratio(p['test_map10'],test[-1])[j]))
    for pair in conf['fixed']:
        single = [max(pair)]*2
        tables['fixed'].append(dict(**head,widths=label(pair),
            single=validate_layout(conf,single,test,profiles),split=validate_layout(conf,pair,test,profiles),
            single_bytes=size(single,profiles),split_bytes=size(pair,profiles)))
    bank = candidates(conf,plan['calibration'],plan['tuning'],profiles)
    check(bank==block['options'],'tuning bank mismatch')
    return bank


def paired_quantiles(ordered, q):
    """Exact interpolation on two sorted rows. One unit is 1/100 ns.

    Subtraction after floating-point conversion to microseconds can assign a
    sign to an exact tie when a build has an even number of rounds.
    """
    i,w = divmod(q*(ordered.shape[1]-1),100)
    a,b = [(100-w)*int(row[i])+w*int(row[min(i+1,len(row)-1)]) for row in ordered]
    return dict(single_us=a/100000,split_us=b/100000,saved_us=(a-b)/100000,
                saved_pct=100*(a-b)/a)


def add_build(tables,path,plan,test,family,b):
    conf = plan['conf']
    stem = family+'_'+str(b)
    block = read(path/(stem+'.json'))
    check((block['family'],block['build'])==(family,b),'build ID mismatch')
    profiles = block['profiles']
    head = dict(family=family,build=b)
    bank = add_profiles(tables,plan,test,block,head)
    tune_jobs = list(tune_schedule(conf,b,bank['layouts']))
    check(tune_jobs==block['tune_schedule'],'incorrect tuning order')
    with np.load(path/(stem+'.npz'),allow_pickle=False) as z:
        tu, ev = z['tune'], z['test']
    verify_timing(tu,tune_jobs,plan['sample']['sizes']['tuning'],block['tune_sha256'])
    choices = select(conf,profiles,tune_jobs,tu)
    check(choices==block['choices'],'finalist choice inconsistent with tuning')
    jobs = list(test_schedule(conf,b,choices))
    check(jobs==block['test_schedule'],'evaluation schedule mismatch')
    verify_timing(ev,jobs,plan['sample']['sizes']['test'],block['test_sha256'])
    single = sum(a==c for a,c in bank['layouts'])
    tables['screening'].append(dict(**head,built=len(profiles),
        build_s=sum(p['train_ns']+p['insert_ns'] for p in profiles.values())*1e-9,
        bank_bytes=sum(p['bytes'] for p in profiles.values()),budget=bank['budget'],
        single=single,split=len(bank['layouts'])-single,tuning_calls=tu.size,test_calls=ev.size))
    for job, values in zip(tune_jobs,tu):
        rep,share,pair = job
        row = dict(**head,share=share,rep=rep,layout=label(pair),bytes=size(pair,profiles))
        row.update({'p'+str(q)+'_us':v for q,v in zip(QUANTILES,np.percentile(values,QUANTILES)*.001)})
        tables['tuning'].append(row)
    paired = defaultdict(list)
    for i in range(0,len(jobs),2):
        rep,pct,sh,sp,first = jobs[i]
        check(jobs[i+1][:-1]==jobs[i][:-1] and jobs[i+1][-1]!=first,'nonadjacent pair')
        ordered = ev[i:i+2] if first=='single' else ev[i:i+2][::-1]
        for q in QUANTILES:
            row = dict(**head,share=pct,percentile=q,single=label(sh),split=label(sp),rep=rep,first=first,
                       **paired_quantiles(ordered,q))
            tables['paired'].append(row)
            paired[pct,q,label(sh),label(sp)].append(row)
    for pick in choices:
        q, pct = pick['percentile'],pick['share']
        row = dict(**head,share=pct,percentile=q,budget=bank['budget'],prefer=pick['prefer'])
        for name in ('single','split','small_single','small_split'):
            pair = pick[name]
            row[name] = label(pair)
            row[name+'_gate'] = validate_layout(conf,pair,test,profiles)
            row[name+'_bytes'] = size(pair,profiles) if pair else ''
            if pair:
                check(size(pair,profiles)<=bank['budget'] and pair in bank['layouts'],'outside cap')
        row['single_tune_us'], row['split_tune_us'] = pick['single_us'],pick['split_us']
        row.update(single_us='',split_us='',saved_us='',saved_pct='',extra_bytes_pct='',direction='absent')
        # Diagnostics on the same frozen comparison. These never enter the choice or gate.
        row.update(map_delta0='',map_delta1='',single_first_us='',split_first_us='',split_round_wins='')
        if pick['split'] is not None:
            for j in (0,1):
                def score(arm):
                    return profiles[str(pick[arm][j])]['test_map10'][j]
                row['map_delta'+str(j)] = score('split')-score('single')
            records = paired[pct,q,row['single'],row['split']]
            check(len(records)==conf['rounds'] and
                  sum(v['first']=='single' for v in records)==conf['rounds']//2, 'order imbalance')
            for name in ('single_us','split_us','saved_us','saved_pct'):
                row[name] = np.median([v[name] for v in records])
            for arm in ('single','split'):
                row[arm+'_first_us'] = np.median([v['saved_us'] for v in records if v['first']==arm])
            row['split_round_wins'] = sum(v['saved_us']>0 for v in records)
            row['extra_bytes_pct'] = 100*(row['split_bytes']/row['single_bytes']-1)
            row['direction'] = ('failed' if row['single_gate']!='pass' or row['split_gate']!='pass'
                                else 'split' if row['saved_us']>0 else 'single' if row['saved_us']<0 else 'tie')
        tables['finalists'].append(row)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'],row['share'],row['percentile']].append(row)
    for (fam,share,q), series in sorted(groups.items()):
        directions = {r['direction'] for r in series}
        both = [r for r in series if r['direction'] in ('single','split','tie')]
        decisive = [r for r in both if r['direction']!='tie']
        direction = ('absent' if 'absent' in directions else 'failed' if 'failed' in directions else
                     next(iter(directions)) if len(directions)==1 and 'tie' not in directions else 'mixed')
        out = dict(family=fam,share=share,percentile=q,builds=len(series),both=len(both),direction=direction,
                   choose_two=sum(r['prefer']=='split' for r in series),decisive=len(decisive),
                   correct=sum(r['prefer']==r['direction'] for r in decisive),
                   absent=sum(r['direction']=='absent' for r in series),
                   failed=sum(r['direction']=='failed' for r in series))
        for prefix in ('single','split','small_single','small_split'):
            out[prefix+'_passes'] = sum(r[prefix+'_gate']=='pass' for r in series)
        for field in ('saved_pct','extra_bytes_pct'):
            v = [r[field] for r in both]
            for fun in (min,max):
                out[field+'_'+fun.__name__] = fun(v) if len(v)==len(series) else ''
        yield out


def summarize(path):
    path = Path(path)
    plan, test = read(path/'plan.json'),read(path/'exact_test.json')
    tables = {k:[] for k in FILES}
    add_curves(tables,path,plan,test)
    for family in plan['families']:
        for b in range(plan['conf']['builds']):
            add_build(tables,path,plan,test,family,b)
    tables['outcomes'] = list(aggregate(tables['finalists']))
    return tables


def export(dest,tables):
    dest.mkdir(parents=True,exist_ok=True)
    for name, rows in tables.items():
        # Explicit empty files are useful for workloads without admissible layouts or fixed pairs.
        with (dest/(name+'.csv')).open('w',encoding='utf8',newline='') as out:
            writer = csv.DictWriter(out,fieldnames=list(rows[0]) if rows else ['no_records'],lineterminator='\n')
            writer.writeheader()
            for row in rows:
                writer.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v
                                 for k,v in row.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    export(args.out,summarize(args.source))
