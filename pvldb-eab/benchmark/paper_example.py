"""Optional retrospective Table 10 view. Never used to measure or select a new configuration."""
from pathlib import Path
import numpy as np

from menu import option
from prefix_protocol import ANCHORS, cost_bytes, mode
from protocol import check, read
from results import verify_timing


def examples(data: Path):
    menus = []
    for cell, (wide, short) in ANCHORS.items():
        plan = read(data/'design'/cell/'plan.json')
        conf = plan['conf']
        sample = plan['sample']
        exact = read(data/'design'/cell/'exact_test.json')
        for build in range(conf['builds']):
            base = data/'prefix'/cell/f'hnsw_{build}'
            rec = read(base.with_suffix('.json'))
            anchors = [(share, q, idx) for source, share, q, idx in rec['cases'] if source == 'anchor']
            check(rec['family'] == 'hnsw' and rec['build'] == build and len(anchors) == 2
                  and {a[:2] for a in anchors} == {(10, 50), (10, 95)}
                  and anchors[0][2] == anchors[1][2], 'unexpected paper example')
            group = anchors[0][2]
            share, *arms = rec['groups'][group]
            check(share == 10 and arms == [['fixed', wide, wide, 16, 16], ['prefix', wide, short, 16, 16],
                                            ['split', wide, short, 16, 16]], 'wrong example layout')
            with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
                times = z['test']
            schedule = rec['test_schedule']
            size = sample['sizes']['test']
            verify_timing(times, schedule, size, rec['test_sha256'])
            rows = []
            for slot, arm in enumerate(arms):
                rounds = [row for (rep, s, idx, role), row in zip(schedule, times, strict=True)
                          if (s, idx, role) == (share, group, slot)]
                check(len(rounds) == conf['rounds'] == 6, 'incomplete example rounds')
                ann, scores = [], []
                for j in (0, 1):
                    name = '/'.join(map(str, mode(arm, j)))
                    ann.append(rec['ann'][name]['map10'][j])
                    scores.append(exact[conf['grid'].index(arm[j+1])][j])
                size_b = cost_bytes(arm, rec['profiles'], sample['indexed'])
                rows.append(option(arm, size_b, exact[-1], scores, ann, rounds))
            menus.append(dict(phase='retrospective', family='hnsw', cell=cell, build=build, share=share,
                              queries=size, rounds=6, native=True, indexed=sample['indexed'], rows=rows))
    return menus
