"""Regression tests requiring only NumPy. Run from the unpacked release."""
import unittest
import numpy as np

from protocol import (candidates, decisions, depths, ratio, select, settings, size,
                      test_schedule as evaluation_schedule, tune_schedule, validate_layout)
from workload import Workload, demo
from subsets import nested
from results import aggregate, bootstrap, paired_quantiles


class Inputs(unittest.TestCase):
    def setUp(self):
        self.d = dict(x=np.eye(18), labels=np.c_[np.arange(18)%2,np.arange(18)%3],
                      gallery=np.arange(13),calibration=np.array([0,1]),tuning=np.array([14]),
                      test=np.array([15,16]))

    def test_map_is_ordered_and_self_by_id(self):
        data = Workload(self.d)
        rows = np.array([[1,2,0,3,4,5,6,7,8,9,10]])
        q = data.queries['calibration'][:1]
        a,b = data.score(rows,q,data.gallery)
        self.assertAlmostEqual(a,2.5/6)
        self.assertAlmostEqual(b,1/4)

    def test_missing_neighbors_are_not_hits(self):
        data = Workload(self.d)
        measured = data.score(np.full((1,11), -1),np.array([14]),data.gallery)
        self.assertEqual(measured,[0.,0.])

    def test_qrels_equals_grouped(self):
        labels = self.d['labels']
        qs = [0,1,14,15,16]
        rows = [(k,q,i) for k in (0,1) for q in qs for i in self.d['gallery']
                if i!=q and labels[q,k]==labels[i,k]]
        direct = dict(self.d,qrels=np.asarray(rows))
        del direct['labels']
        grouped = Workload(self.d)
        sparse = Workload(direct)
        found = np.tile(np.arange(11),(len(qs),1))
        order = grouped.gallery[::-1]
        q = np.array(qs)
        np.testing.assert_array_equal(grouped.score(found,q,order),sparse.score(found,q,order))
        with self.assertRaises(ValueError):
            Workload(dict(direct,qrels=np.asarray(rows+[rows[0]])))

    def test_ambiguous_or_invalid_inputs(self):
        for delta in (dict(test=np.array([1])),dict(gallery=np.array([1]*12)),
                      dict(labels=np.c_[np.arange(18),np.arange(18)]),
                      dict(labels=np.full((18,2),'  ')),dict(x=np.full((18,4),np.nan)),
                      dict(test=np.array([-1])),dict(qrels=np.array([[0,1,2]]))):
            with self.assertRaises(ValueError):
                Workload(dict(self.d,**delta))

    def test_nested_gallery(self):
        d = demo()
        out = list(nested(d['gallery'],d['labels'],(300,600),123))
        subset, stats = out[0]
        self.assertTrue(set(subset)<set(out[1][0])<set(d['gallery']))
        self.assertLessEqual(stats['reserved'],34)
        for ids,_ in out:
            Workload(dict(d,gallery=ids))
        with self.assertRaises(ValueError):
            list(nested(d['gallery'],d['labels'],(5,),123))

    def test_fit_ignores_outside_rows(self):
        a = demo()
        b = {k:v.copy() for k,v in a.items()}
        b['x'][b['test']] += 100
        orig, changed = Workload(a),Workload(b)
        orig.project()
        changed.project()
        np.testing.assert_array_equal(orig.scores[orig.gallery],changed.scores[orig.gallery])
        self.assertTrue(all(n>1 for n in orig.meta['indexed_crossed']))


class Decisions(unittest.TestCase):
    def setUp(self):
        self.conf = settings(64,8000,grid=[8,16,32],shares=[10],builds=1)
        self.cal = [[.96,.94],[.94,.96],[.97,.97],[1.,1.]]
        self.stats = {str(r):dict(bytes=r*4,choice={'passed':[True,True]},test_map10=[1.,1.])
                      for r in (8,16,32,64)}

    def test_nonmonotone(self):
        info = decisions(self.conf,self.cal)
        self.assertEqual(info['first'][0]['widths'],[8,16,32])
        self.assertIn(64,info['bank'])

    def test_different_targets(self):
        custom = dict(self.conf,targets=[.95,.99])
        self.assertEqual(decisions(custom,self.cal)['first'][0]['widths'],[8,64,64])
        with self.assertRaises(ValueError):
            ratio([.1,1],[0,1])
        with self.assertRaises(ValueError):
            settings(16,500,target=[.8,1.1])

    def test_separate_effort_and_fallback(self):
        q = depths(self.conf,'hnsw',[[.94,.97],[.98,.91]],[1.,1.])
        self.assertEqual(q,dict(effort=[32,16],map10=[.98,.97],passed=[True,True]))
        q = depths(self.conf,'ivf',[[1.,0.]]*len(self.conf['efforts']['ivf']),[1.,1.])
        self.assertEqual(q['effort'],[1,200])
        self.assertEqual(q['passed'],[True,False])
        with self.assertRaises(ValueError):
            depths(self.conf,'hnsw',[[.91,.90]],[1.,1.])

    def test_independent_gate_and_cost(self):
        c = candidates(self.conf,self.cal,self.cal,self.stats)
        self.assertEqual(c['budget'],2*128)
        self.assertIn([8,16],c['layouts'])
        self.assertNotIn([16,8],c['layouts'])
        self.assertNotIn([64,32],c['layouts'])
        self.assertEqual(size([32,32],self.stats),128)
        self.assertEqual(validate_layout(self.conf,[16,16],self.cal,self.stats),'exact0')
        self.stats['8']['test_map10']=[.8,.9]
        self.assertEqual(validate_layout(self.conf,[8,16],self.cal,self.stats),'ann0')
        self.assertEqual(c,candidates(self.conf,self.cal,self.cal,self.stats))

    def test_missing_shared_or_split(self):
        for r in self.stats.values():
            r['choice']['passed'][1]=False
        c = candidates(self.conf,self.cal,self.cal,self.stats)
        self.assertEqual(c['layouts'],[])
        pick = select(self.conf,self.stats,[],[])
        self.assertTrue(all(v['prefer']=='none' for v in pick))
        self.assertFalse(list(evaluation_schedule(self.conf,0,pick)))

    def test_tuning_crossover(self):
        jobs = list(tune_schedule(self.conf,0,[[32,32],[8,16],[32,16]]))
        times = {(32,32):[4]*10,(8,16):[1]*8+[9]*2,(32,16):[5]*10}
        picks = select(self.conf,self.stats,jobs,[times[tuple(p)] for _,_,p in jobs])
        self.assertEqual([p['prefer'] for p in picks],['split','single'])
        self.assertEqual([p['split'] for p in picks],[[8,16],[32,16]])
        schedule = list(evaluation_schedule(self.conf,0,picks))
        self.assertEqual(len(schedule),24)
        for i in range(0,len(schedule),2):
            self.assertEqual(schedule[i][:-1],schedule[i+1][:-1])
            self.assertNotEqual(schedule[i][-1],schedule[i+1][-1])

    def test_consistency_gate(self):
        def row(status):
            return dict(family='hnsw',share=50,percentile=50,single_gate='pass',split_gate='pass',
                small_single_gate='pass',small_split_gate='pass',direction=status,
                prefer='single',saved_pct=3.,extra_bytes_pct=5.)
        for a,b,expected in [('split','single','mixed'),('split','split','split'),
                             ('failed','split','failed'),('absent','single','absent')]:
            self.assertEqual(next(aggregate([row(a),row(b)]))['direction'],expected)

    def test_opposite_equal_differences_are_ties(self):
        rows = [(8100,8400),(8600,8700),(8300,8100),(8600,8100),(8200,8450),(8500,8400)]
        for q in (50,95):
            values = [paired_quantiles(np.repeat(np.array(r)[:,None],1000,axis=1),q)
                      for r in rows]
            self.assertEqual(np.median([v['saved_us'] for v in values]),0)
            self.assertGreater(np.median([v['saved_pct'] for v in values]),0)
        ex = paired_quantiles(np.array([[10,20,40],[18,19,21]]),95)
        self.assertAlmostEqual(ex['saved_us'],.0172)

    def test_ratio_of_means_bootstrap(self):
        full = np.array([[.01,.3,.4],[.2,.4,.7]])
        intervals = bootstrap(np.stack((full*.5,full)),3,500)
        for count,ranges in intervals.values():
            self.assertEqual(count,500)
            np.testing.assert_allclose(ranges,[[.5,1.],[.5,1.]])


if __name__=='__main__':
    unittest.main()
