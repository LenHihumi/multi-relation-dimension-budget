"""Pure NumPy planning and replay of the fixed, prefix and split comparison."""
from itertools import permutations, product
import numpy as np

from protocol import QUANTILES, check, decisions, ratio
from floor_protocol import quantile_ticks

CLASSES = ('fixed','prefix','split')
ANCHORS = {'clip_vitl14__inshop':(224,64),'dinov3_vitl16__instre':(112,64)}


def modes(plan):
    """Physical width, scoring width and the two exact-screen flags."""
    grid = plan['conf']['grid']
    check(plan['bank']==decisions(plan['conf'],plan['calibration'])['bank'],'different candidate bank')
    rates = np.minimum(*(ratio(plan[s],plan[s][-1]) for s in ('calibration','tuning')))
    exact = {r:(rates[grid.index(r)]>=plan['conf']['targets']).tolist() for r in plan['bank']}
    for big in plan['bank']:
        for r in plan['bank']:
            if r>big:
                continue
            keys = [exact[r][j] and (r==big or exact[big][1-j]) for j in range(2)]
            if any(keys):
                yield big,r,keys


def sufficient(scores, ref, targets, keys):
    good = (ratio(scores,ref)>=targets).any(axis=0)
    return all(not used or passed for used,passed in zip(keys,good,strict=True))


def depths(plan, family, traces):
    """First eligible effort by (physical width, scoring width, request key)."""
    steps = plan['conf']['efforts'][family]
    ref = plan['tuning'][-1]
    targets = plan['conf']['targets']
    active = list(modes(plan))
    check(set(traces)=={f'{w}/{r}' for w,r,_ in active},'missing or extra search mode')
    first = {}
    for w,r,keys in active:
        t = traces[f'{w}/{r}']
        scores = t['tune']
        check(t['scale_ns']>0 if w>r else t['scale_ns']==0,'scale timing mismatch')
        check(0<len(scores)<=len(steps) and (len(scores)==len(steps) or
              sufficient(scores,ref,targets,keys)) and (len(scores)==1 or not
              sufficient(scores[:-1],ref,targets,keys)), 'invalid effort search stop')
        good = ratio(scores,ref)>=targets
        for j in range(2):
            if keys[j] and good[:,j].any():
                first[w,r,j] = steps[int(np.argmax(good[:,j]))]
    return first


def mode(arm,j):
    """Return (storage, scoring, effort) for key j of one candidate."""
    kind,u,v,e,f = arm
    r = (u,v)[j]
    return (max(u,v) if kind=='prefix' else r,r,(e,f)[j])


def make(kind, pair, first):
    u,v = pair
    check(kind in CLASSES and (kind=='fixed')==(u==v),'invalid layout')
    depths_ = [first.get((max(pair) if kind=='prefix' else r,r,j)) for j,r in enumerate(pair)]
    return None if None in depths_ else [kind,u,v,*depths_]


def cost_bytes(arm, profiles, n):
    kind,u,v = arm[:3]
    if kind=='prefix':
        return profiles[str(max(u,v))]['bytes']+4*n
    return sum(profiles[str(w)]['bytes'] for w in {u,v})


def catalog(plan, family, profiles, traces):
    n = plan['sample']['indexed']
    bank = plan['bank']
    check(set(profiles)==set(map(str,bank)), 'wrong bank')
    for w in bank:
        a = profiles[str(w)]
        check(a['bytes']>=n*w*4 and a['insert_ns']>0 and a['train_ns']>=0, 'bad build record')
    first = depths(plan,family,traces)
    items = []
    for u,v in product(bank,repeat=2):
        for kind in (('fixed',) if u==v else ('prefix','split')):
            arm = make(kind,(u,v),first)
            if arm:
                items.append(arm)
    budget = int(plan['conf']['cap']*min((cost_bytes(a,profiles,n) for a in items
                                         if a[0]=='fixed'),default=0))
    return first,budget,[a for a in items if cost_bytes(a,profiles,n)<=budget]


def tune_jobs(conf, build, items):
    jobs = [(pct,a) for pct in conf['shares'] for a in items]
    rng = np.random.default_rng(conf['seed']+11000+build)
    return [[rep,*jobs[i]] for rep in range(conf['tune_rounds']) for i in rng.permutation(len(jobs))]


def choose(plan, profiles, items, jobs, times):
    """Three separate class finalists. 'one' picks a deployment using only tuning data."""
    conf = plan['conf']
    groups = {}
    for (_,pct,arm),t in zip(jobs,times,strict=True):
        for q in QUANTILES:
            groups.setdefault((pct,tuple(arm),q),[]).append(quantile_ticks(t,q))
    check(all(len(x)==3 for x in groups.values()),'expected three tuning rounds')
    choices = []
    for pct,q in product(conf['shares'],QUANTILES):
        def cost(a):
            return (sorted(groups[pct,tuple(a),q])[1],cost_bytes(a,profiles,plan['sample']['indexed']),
                    a[1],a[2],a[0])
        row = dict(share=pct,percentile=q)
        for label in (*CLASSES,'one'):
            valid = [a for a in items if (a[0]!='split' if label=='one' else a[0]==label)]
            best = min(valid,key=cost,default=None)
            row[label] = best
            row[label+'_ticks'] = cost(best)[0] if best else None
        choices.append(row)
    return choices


def groups_for(cell, family, choices, first):
    """Share identical triples. A missing matched view never borrows another width."""
    groups = []
    cases = []

    def add(source, pct, q, arms):
        group = [pct,*arms]
        if group not in groups:
            groups.append(group)
        cases.append([source,pct,q,groups.index(group)])

    def matched(source, pct, q, pair):
        if pair is None:
            arms = [None]*3
        else:
            shared = (max(pair),)*2
            arms = [make(kind,shared if kind=='fixed' else pair,first) for kind in CLASSES]
        add(source,pct,q,arms)

    for c in choices:
        add('chosen',c['share'],c['percentile'],[c[k] for k in CLASSES])
        matched('matched',c['share'],c['percentile'],c['split'][1:3] if c['split'] else None)
    if family=='hnsw' and cell in ANCHORS:
        for q in QUANTILES:
            matched('anchor',10,q,ANCHORS[cell])
    return groups,cases


def eval_jobs(conf, build, groups):
    check(conf['rounds']==6,'six balanced rounds required')
    rng = np.random.default_rng(conf['seed']+21000+build)
    perms = list(permutations(range(3)))
    orders = [rng.permutation(6) for _ in groups]
    rows = []
    for rep in range(6):
        for i in rng.permutation(len(groups)):
            for slot in perms[orders[i][rep]]:
                if groups[i][1+slot]:
                    rows.append([rep,groups[i][0],int(i),slot])
    return rows


def used(groups):
    return sorted({mode(arm,j) for group in groups for arm in group[1:] if arm for j in (0,1)})


def freeze(cell, plan, family, build, profiles, traces, times):
    first,budget,items = catalog(plan,family,profiles,traces)
    schedule = tune_jobs(plan['conf'],build,items)
    choices = choose(plan,profiles,items,schedule,times)
    groups,cases = groups_for(cell,family,choices,first)
    return dict(budget=budget,tune_schedule=schedule,choices=choices,groups=groups,
                cases=cases,test_schedule=eval_jobs(plan['conf'],build,groups))
