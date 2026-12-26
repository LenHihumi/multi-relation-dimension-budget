"""Regression tests of filtering and the tune/check boundary. No Faiss or empirical inputs."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from measure_menu import freeze, grid, identity, orderings
from menu import METRICS, load_build, option, report, screen, select_mix
from protocol import candidates, depths, dump, fingerprint, read, settings, tune_schedule


def row():
    return option(('split', 12, 8, 32, 16), 750, [.5, .25], [.47, .25], [.49, .24],
                  [[100, 200, 900, 1000], [110, 210, 910, 1010]])


class Requirements(unittest.TestCase):
    def test_unequal_targets_and_exact_gate(self):
        r = row()
        self.assertEqual((r['ret0'], r['ret1']), (.94, .96))
        self.assertEqual(screen([r], {'ret0': .95, 'ret1': .96})[0]['missed'], 'ret0')
        self.assertTrue(screen([r], {'ret0': .94, 'ret1': .96})[0]['meets'])

    def test_absolute_ann_is_separate(self):
        r = row()
        result = screen([r], {'ann0': .48, 'ann1': .241, 'ret1': .95})[0]
        self.assertEqual(result['missed'], 'ann1')
        self.assertAlmostEqual(result['margin_ann1'], -.001)

    def test_inclusive_limits_and_no_defaults(self):
        r = row()
        self.assertTrue(screen([r], {k: r[k] for k in METRICS})[0]['meets'])
        self.assertTrue(screen([dict(r, ret0=.01, ret1=.001)], {})[0]['meets'])
        self.assertNotIn('missed', r)

    def test_two_percentiles_even_rounds_and_one_request(self):
        r = row()
        self.assertEqual((r['p50_us'], r['p95_us']), (.555, .99))
        other = option(('fixed', 8, 8, 16, 32), 100, [.5, .5], [.55, .5], [.6, .45], [[129]])
        self.assertEqual(other['p50_us'], other['p95_us'])
        self.assertGreater(other['ret0'], 1)

    def test_keep_every_shortfall_and_all_rows(self):
        a, b = row(), dict(row(), bytes=899)
        results = screen([a, b], dict(bytes=749, p50_us=.4, p95_us=.98, ret1=.99))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not r['meets'] and r['missed']=='ret1 bytes p50_us p95_us' for r in results))
        self.assertEqual([r['margin_bytes'] for r in results], [-1, -150])
        self.assertEqual(screen([], {}), [])

    def test_invalid_limits(self):
        for bad in [{'ret1': 95}, {'x': 1}, {'bytes': 1.1}, {'bytes': True}, {'ann0': -.1},
                    {'p95_us': float('nan')}, {'p50_us': float('inf')}, {'ann1': None}, []]:
            with self.assertRaises(ValueError):
                screen([], bad)

    def test_bad_input(self):
        for full, times in [([0, 1], [[1]]), ([1, 1], []), ([1, 1], [[]])]:
            with self.assertRaises(ValueError):
                option(('fixed', 8, 8, 1, 1), 10, full, [1, 1], [1, 1], times)

    def test_no_extrapolation(self):
        self.assertEqual(select_mix({10: 'observed'}, 10), 'observed')
        with self.assertRaisesRegex(ValueError, 'unmeasured'):
            select_mix({10: 20, 90: 80}, 50)

    def test_empty_report_has_columns(self):
        with TemporaryDirectory() as d:
            dest = Path(d)
            report(dest, dict(rows=[], phase='tuning'), {}, 'en')
            with (dest/'options.csv').open(encoding='utf8') as f:
                table = list(csv.reader(f))
            self.assertEqual(len(table), 1)
            self.assertIn('margin_p95_us', table[0])
            self.assertNotIn('/*MEASUREMENTS*/', (dest/'index.html').read_text('utf8'))


class DeclaredStudy(unittest.TestCase):
    def setUp(self):
        self.plan = dict(widths=[8, 12], efforts=[[32, 16]], native=True, trial='a')
        arms = grid([8, 12], [[32, 16]], True)
        self.menu = dict(rows=[dict(row(), id=identity(a)) for a in arms], trial='a', phase='tuning')
        self.pick = ['split-12-8-32-16']

    def test_grid_roles_and_efforts(self):
        self.assertEqual(len(grid([8, 12], [[32, 16], [16, 32]], False)), 8)
        bank = grid([12, 8], [[32, 16]], True)
        self.assertEqual(len(bank), 6)
        self.assertIn(('prefix', 8, 12, 32, 16), bank)
        self.assertIn(('prefix', 12, 8, 32, 16), bank)
        self.assertNotIn(('split', 12, 12, 32, 16), bank)

    def test_bad_grids(self):
        for widths, steps in [([8, 8], [[1, 1]]), ([8], [[1, 1], [1, 1]]), ([-1], [[2, 2]]), ([8], [[0, 1]])]:
            with self.assertRaises(ValueError):
                grid(widths, steps, False)

    def test_freeze_preserves_effort_and_order(self):
        self.assertEqual(freeze(self.menu, self.plan, self.pick, {}),
                         [('split', 12, 8, 32, 16)])
        for ids in [[], self.pick*2, ['bad-id']]:
            with self.assertRaises(ValueError):
                freeze(self.menu, self.plan, ids, {})

    def test_reject_failed_or_unrelated_choice(self):
        for menu, bounds in [(self.menu, {'bytes': 749}), (dict(self.menu, trial='b'), {}),
                             (dict(self.menu, phase='test'), {}), (dict(self.menu, rows=[]), {})]:
            with self.assertRaises(ValueError):
                freeze(menu, self.plan, self.pick, bounds)

    def test_balanced_order(self):
        orders = list(orderings(7, 6, 128))
        for a, b in zip(orders[::2], orders[1::2], strict=True):
            self.assertEqual(sorted(a), list(range(7)))
            self.assertEqual(a, b[::-1])


class TuningOnly(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        conf = settings(12, 20, grid=[8, 12], shares=[20, 80], builds=1, target=[.94, .97])
        curve = [[.48, .5], [.5, .5]]
        plan = dict(conf=conf, families=['hnsw'], calibration=curve, tuning=curve, bank=[8, 12],
                    sample=dict(sizes=dict(tuning=5), indexed=20))
        profiles = {str(r): dict(bytes=r*100, tune=[vals], choice=depths(conf, 'hnsw', [vals], curve[-1]))
                    for r, vals in zip((8, 12), curve, strict=True)}
        options = candidates(conf, curve, curve, profiles)
        scheduled = list(tune_schedule(conf, 0, options['layouts']))
        times = np.asarray([[share*100 + i for i in range(5)] for _, share, _ in scheduled], dtype='<i8')
        dump(self.src/'plan.json', plan)
        dump(self.src/'hnsw_0.json', dict(build=0, family='hnsw', profiles=profiles, options=options,
                                         tune_schedule=scheduled, tune_sha256=fingerprint(times)))
        np.savez_compressed(self.src/'hnsw_0.npz', tune=times)

    def test_no_holdout_files_needed(self):
        menus = load_build(self.src, 'hnsw', 0)
        self.assertEqual(menus[20]['original_targets'], [.94, .97])
        self.assertEqual([r['bytes'] for r in menus[20]['rows']], [800, 1200])
        self.assertEqual(menus[80]['rows'][0]['p50_us'], 8.002)
        self.assertEqual(menus[20]['rows'][0]['p50_us'], 2.002)

    def test_reject_unmeasured_build_and_family(self):
        for fam, build in [('ivf', 0), ('hnsw', 1), ('hnsw', -1)]:
            with self.assertRaises(ValueError):
                load_build(self.src, fam, build)

    def test_check_schedule_and_digest(self):
        file = self.src/'hnsw_0.json'
        block = read(file)
        for key, value in [('tune_schedule', []), ('tune_sha256', 'wrong')]:
            dump(file, dict(block, **{key: value}))
            with self.assertRaises(ValueError):
                load_build(self.src, 'hnsw', 0)


if __name__ == '__main__':
    unittest.main()
