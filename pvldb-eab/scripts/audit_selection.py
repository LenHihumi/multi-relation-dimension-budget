"""Cross-check decisions independently of benchmark/protocol.py and benchmark/results.py.

Only read archived times, scores and costs. Compute a linearly interpolated
percentile in integer hundredths of a nanosecond to expose near-ties.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def pct(row, quantile):
    k, fraction = divmod((len(row)-1)*quantile,100)
    return (100-fraction)*int(row[k])+fraction*int(row[min(k+1,len(row)-1)])


def matrix(data, schedule, n):
    require(data.dtype==np.dtype('<i8') and data.shape==(len(schedule),n), 'duration array')
    require((data>0).all() and (data[:,1:]>=data[:,:-1]).all(), 'unsorted duration or zero')


def name(pair):
    return '/'.join(map(str,pair)) if pair else ''


def index_csv(directory, filename, keys, cell):
    result = {}
    with (directory/(filename+'.csv')).open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f):
            if 'cell' in row and row['cell']!=cell:
                continue
            idx = (row['family'], *(int(row[x]) for x in keys.split()))
            require(idx not in result, 'duplicate row '+repr(idx))
            result[idx] = row
    return result


def audit_cell(src, tables, prefix=""):
    plan = read(src/'plan.json')
    config = plan['conf']
    shares = config['shares']
    builds, rounds = config['builds'], config['rounds']
    cells = src.name
    cal, tuning, test = plan['calibration'],plan['tuning'],read(src/'exact_test.json')
    grid = config['grid']
    goals = config['targets']
    ranks = {rank for pair in config['fixed'] for rank in pair}

    def retain(curve, r, j):
        return curve[grid.index(r)][j]/curve[-1][j]

    for multiplier, tier in zip((1,.6,.2),plan['first'],strict=True):
        for role, cols in enumerate(((0,),(1,),(0,1))):
            i = next(i for i,r in enumerate(grid)
                     if all(retain(cal,r,j)>=1-(1-goals[j])*multiplier for j in cols))
            require(grid[i]==tier['widths'][role], 'wrong first passing width')
            ranks.add(grid[i])
            if multiplier==1 and i+1<len(grid):
                ranks.add(grid[i+1])
    require(sorted(ranks)==plan['bank'], 'bank differs from calibration')
    finalists = index_csv(tables,prefix+'finalists','build share percentile',cells)
    outcomes = index_csv(tables,prefix+'outcomes','share percentile',cells)
    screening = index_csv(tables,prefix+'screening','build',cells)
    totals = Counter()
    combined = defaultdict(list)
    for fam,b in product(plan['families'],range(builds)):
        stem = f'{fam}_{b}'
        obs = read(src/(stem+'.json'))
        profiles = {int(r):p for r,p in obs['profiles'].items()}
        require(set(profiles)==ranks,'missing physical measurement')
        eligible = [set(),set()]
        for r, rec in profiles.items():
            depths = config['efforts'][fam]
            for j in (0,1):
                ok = [i for i,row in enumerate(rec['tune']) if row[j]/tuning[-1][j]>=goals[j]]
                want = ok[0] if ok else len(depths)-1
                require(rec['choice']['effort'][j]==depths[want] and
                        rec['choice']['passed'][j]==bool(ok),'depth mismatch')
                if ok and min(retain(cal,r,j),retain(tuning,r,j))>=goals[j]:
                    eligible[j].add(r)
        def cost(pair):
            return sum(profiles[r]['bytes'] for r in set(pair))
        common = eligible[0].intersection(eligible[1])
        limit = int(config['cap']*min((profiles[r]['bytes'] for r in common),default=0))
        feasible = {p for p in product(*eligible) if cost(p)<=limit}
        one = {p for p in feasible if p[0]==p[1]}
        two = feasible-one
        require(feasible==set(map(tuple,obs['options']['layouts'])) and
                limit==obs['options']['budget'],'feasible layouts mismatch')

        with np.load(src/(stem+'.npz'),allow_pickle=False) as timing:
            require(set(timing.files)=={'tune','test'},'unexpected array')
            tu, ev = timing['tune'],timing['test']
        matrix(tu,obs['tune_schedule'],plan['sample']['sizes']['tuning'])
        matrix(ev,obs['test_schedule'],plan['sample']['sizes']['test'])
        stats = screening.pop((fam,b))
        for k,v in [('single',len(one)),('split',len(two)),('budget',limit),('built',len(ranks)),
                    ('test_calls',ev.size),('tuning_calls',tu.size),
                    ('bank_bytes',sum(p['bytes'] for p in profiles.values()))]:
            require(int(stats[k])==v,'invalid cost or work count')
        totals.update(builds=1,indexes=len(ranks),test=ev.size,tune=tu.size)
        estimates = defaultdict(list)
        seen = set()
        for (rep,share,pair),row in zip(obs['tune_schedule'],tu,strict=True):
            trial = (rep,share,tuple(pair))
            require(trial not in seen,'repeated tuning condition')
            seen.add(trial)
            for q in (50,95):
                estimates[share,q,tuple(pair)].append(pct(row,q))
        require(seen==set(product(range(config['tune_rounds']),shares,feasible)),
                'incomplete tuning coverage')
        chosen = {}
        for share,q in product(shares,(50,95)):
            def pick(pair):
                return median(estimates[share,q,pair]),cost(pair),pair
            u = min(one,key=pick,default=None)
            v = min(two,key=pick,default=None)
            pref = 'none' if not u else 'split' if v and pick(v)[0]<pick(u)[0] else 'single'
            record = finalists.pop((fam,b,share,q))
            require((record['single'],record['split'],record['prefer'])==(name(u),name(v),pref),
                    f'{cells} {fam} {b} {share} {q} tuning winner mismatch, check rounding')
            for key,pool,winner in [('single',one,u),('split',two,v)]:
                small = min(pool,key=lambda pair:(cost(pair),pair),default=None)
                require(name(small)==record['small_'+key], 'byte-minimum choice')
                if winner:
                    require(abs(float(record[key+'_tune_us'])-pick(winner)[0]/100000)<1e-7,
                            'tuning score')
            chosen[share,q] = (u,v,record)
        # Test data first enter here. P50 and p95 can reuse a measured comparison.
        required = {(m,u,v) for (m,q),(u,v,_) in chosen.items() if v}
        paired = defaultdict(dict)
        first = defaultdict(list)
        schedule = obs['test_schedule']
        require(len(schedule)==2*rounds*len(required),'test timing count')
        for k in range(0,len(schedule),2):
            rep,share,u,v,arm = schedule[k]
            require(schedule[k][:-1]==schedule[k+1][:-1] and
                    {arm,schedule[k+1][-1]}=={'single','split'},'broken pair')
            job = (share,tuple(u),tuple(v))
            require(job in required and rep==len(first[job]),'unselected or unordered condition')
            first[job].append(arm)
            x,y = (ev[k],ev[k+1]) if arm=='single' else (ev[k+1],ev[k])
            for q in (50,95):
                paired[job,q][rep] = (pct(x,q),pct(y,q))
        require(set(first)==required and all(len(seq)==rounds and
                all(x!=y for x,y in zip(seq,seq[1:])) for seq in first.values()),'order balance')
        def gate(pair):
            if not pair:
                return 'absent'
            misses = []
            for j,r in enumerate(pair):
                if retain(test,r,j)<goals[j]:
                    misses.append('exact'+str(j))
                if profiles[r]['test_map10'][j]/test[-1][j]<goals[j]:
                    misses.append('ann'+str(j))
            return ','.join(misses) or 'pass'
        for (share,q),(u,v,record) in chosen.items():
            for key in ('single','split','small_single','small_split'):
                pair = tuple(map(int,record[key].split('/'))) if record[key] else None
                require(record[key+'_gate']==gate(pair), 'wrong acceptance diagnosis')
                if pair:
                    require(cost(pair)==int(record[key+'_bytes'])<=limit, 'wrong finalist cost')
            label = 'absent'
            if v:
                job = (share,u,v)
                rows = list(paired[job,q].values())
                for j in (0,1):
                    diff = profiles[v[j]]['test_map10'][j]-profiles[u[j]]['test_map10'][j]
                    require(abs(diff-float(record['map_delta'+str(j)]))<5.1e-10,
                            'incorrect absolute mAP difference')
                for arm in ('single','split'):
                    subset = [x-y for rep,(x,y) in enumerate(rows) if first[job][rep]==arm]
                    require(len(subset)==rounds//2 and
                            abs(median(subset)/100000-float(record[arm+'_first_us']))<1e-7,
                            'incorrect order-specific time difference')
                require(sum(x>y for x,y in rows)==int(record['split_round_wins']),
                        'incorrect round win count')
                delta = median([x-y for x,y in rows])
                fraction = median([100*(x-y)/x for x,y in rows])
                require(abs(delta/100000-float(record['saved_us']))<1e-7 and
                        abs(fraction-float(record['saved_pct']))<1e-7,'incorrect saving')
                label = ('failed' if gate(u)!='pass' or gate(v)!='pass' else
                         'tie' if delta==0 else 'single' if delta<0 else 'split')
            else:
                require(all(not record[k] for k in ('map_delta0','map_delta1','single_first_us',
                                                     'split_first_us','split_round_wins')),
                        'unexpected differences for missing layouts')
            require(label==record['direction'], f'{cells} {stem} {share} {q}: {label}, check ties')
            combined[fam,share,q].append((label,record['prefer']))
            totals.update(finalists=1)
    for key,items in combined.items():
        out = outcomes.pop(key)
        counts = Counter(v for v,_ in items)
        truth = ('absent' if counts['absent'] else 'failed' if counts['failed'] else
                 'single' if counts['single']==builds else 'split' if counts['split']==builds else 'mixed')
        valid = counts['single']+counts['split']
        correct = sum(a==b for a,b in items if a in ('single','split'))
        require(len(items)==builds and truth==out['direction'] and valid==int(out['decisive']) and
                correct==int(out['correct']) and counts['tie']+valid==int(out['both']),
                'incorrect across-build summary')
        totals.update(conditions=1)
    require(not outcomes and not finalists and not screening,'unaccounted rows')
    return totals


def audit(root, dest):
    totals = Counter()
    for p in sorted((root/'data/design').glob('*/plan.json')):
        totals.update(audit_cell(p.parent,dest/'tables/eab'))
    require((totals['builds'],totals['finalists'],totals['conditions'])==(36,216,72),
            'missing study blocks')
    print('Independent integer quantile audit:',dict(totals))
    extra = Counter()
    for p in sorted((root/'data/scale').glob('*/plan.json')):
        extra.update(audit_cell(p.parent,dest/'tables/eab','scale_'))
    require((extra['builds'],extra['finalists'],extra['conditions'])==(24,144,48),
            'missing size sensitivity blocks')
    print('Independent nested subset audit:',dict(extra))
    return totals


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path)
    p.add_argument('--run',type=Path,help='check a single run with its own tables')
    args = p.parse_args()
    if args.run:
        print(dict(audit_cell(args.run,args.out or args.run/'tables')))
    else:
        audit(args.root,args.out or args.root)
