"""Control the quality requirement without changing the build, candidate bank or byte cap."""
from itertools import product
import numpy as np

from protocol import QUANTILES, check, decisions, ratio

GOALS = (94, 95, 97)
MEASURES = ('map10', 'ndcg10', 'hit10')


def bank_for(plan):
    """Union of the original candidates and local crossings at all three floors."""
    conf = plan['conf']
    grid = conf['grid']
    check(conf['targets']==[.95, .95] and conf['cap']==2, 'expected the original reference protocol')
    check(decisions(conf, plan['calibration'])['bank']==plan['bank'], 'unexpected original bank')
    keep = set(plan['bank'])
    rates = ratio(plan['calibration'], plan['calibration'][-1])
    for goal in GOALS:
        ok = rates >= goal/100
        for flag in [ok[:, 0], ok[:, 1], ok.all(axis=1)]:
            ix = int(np.flatnonzero(flag)[0])
            keep.update(grid[ix:ix+2])
    return sorted(keep)


def bytes_for(arm, profiles):
    return sum(profiles[str(w)]['bytes'] for w in set(arm[:2]))


def eligible(plan, family, profiles):
    """An arm is (width0, width1, effort0, effort1), in request-key order."""
    conf = plan['conf']
    depths = conf['efforts'][family]
    result = {goal: [dict(), dict()] for goal in GOALS}
    bank = bank_for(plan)
    check(set(profiles)==set(map(str,bank)), 'wrong width bank')
    exact = np.minimum(*(ratio(plan[s],plan[s][-1]) for s in ('calibration','tuning')))
    for w in bank:
        record = profiles[str(w)]
        check(record['bytes']>0 and record['train_ns']>=0 and record['insert_ns']>0, 'build cost')
        scores = ratio(record['tune'],plan['tuning'][-1])
        check(0<len(scores)<=len(depths) and scores.shape==(len(scores),2), 'effort trace')
        passed = (scores>=max(GOALS)/100)
        check(passed.any(axis=0).all() or len(scores)==len(depths), 'unfinished effort sweep')
        check(not passed[:-1].any(axis=0).all(), 'continued after both targets passed')
        for goal in GOALS:
            for j in (0,1):
                indices = np.flatnonzero(scores[:,j]>=goal/100)
                if exact[conf['grid'].index(w),j]>=goal/100 and len(indices):
                    result[goal][j][w] = depths[int(indices[0])]
    common = result[95][0].keys() & result[95][1].keys()
    cap = 2*min((profiles[str(w)]['bytes'] for w in common), default=0)
    pools = {}
    for goal, (a,b) in result.items():
        arms = [(u,v,a[u],b[v]) for u,v in product(a,b)]
        pools[goal] = [arm for arm in arms if bytes_for(arm,profiles)<=cap]
    return cap,pools


def tune_jobs(conf, build, pools):
    jobs = [(pct,arm) for pct in conf['shares'] for arm in sorted(set().union(*pools.values()))]
    rng = np.random.default_rng(conf['seed']+10000+build)
    return [[rep,jobs[i][0],list(jobs[i][1])] for rep in range(conf['tune_rounds'])
            for i in rng.permutation(len(jobs))]


def quantile_ticks(row, q):
    """Return the linearly interpolated percentile in units of 0.01 ns."""
    k,r = divmod((len(row)-1)*q,100)
    return int(row[k])*(100-r) + (int(row[k+1])*r if r else 0)


def choose(conf, profiles, pools, jobs, times):
    check(len(jobs)==len(times), 'missing tuning times')
    grouped = {}
    for (_,pct,arm),t in zip(jobs,times,strict=True):
        for q in QUANTILES:
            grouped.setdefault((pct,tuple(arm),q),[]).append(quantile_ticks(t,q))
    check(all(len(t)==conf['tune_rounds'] for t in grouped.values()), 'incomplete tuning rounds')
    result = []
    for goal,pct,q in product(GOALS,conf['shares'],QUANTILES):
        def cost(arm):
            return (int(np.median(grouped[pct,arm,q])),bytes_for(arm,profiles),arm)
        entry = dict(goal=goal,share=pct,percentile=q)
        for label,one in [('single',True),('split',False)]:
            best = min((a for a in pools[goal] if (a[0]==a[1])==one),key=cost,default=None)
            entry[label] = list(best) if best else None
            entry[label+'_ticks'] = cost(best)[0] if best else None
        result.append(entry)
    return result


def test_jobs(conf, build, choices):
    pairs = sorted({(c['share'],tuple(c['single']),tuple(c['split'])) for c in choices
                    if c['single'] and c['split']})
    rng = np.random.default_rng(conf['seed']+20000+build)
    first = rng.integers(0,2,size=len(pairs))
    rows = []
    for rep in range(conf['rounds']):
        for ix in rng.permutation(len(pairs)):
            pct,a,b = pairs[ix]
            j = int((first[ix]+rep)%2)
            for role in (j,1-j):
                rows.append([rep,pct,list(a),list(b),role])
    return rows


def keys_used(choices):
    arms = {tuple(c[k]) for c in choices for k in ('single','split') if c[k]}
    return sorted({(arm[j],arm[j+2]) for arm in arms for j in (0,1)})
