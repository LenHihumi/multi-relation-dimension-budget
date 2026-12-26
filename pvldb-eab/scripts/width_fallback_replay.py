"""Replay width proposals and measured fallback on archived exact AP scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np


SEED = 20261222
REPETITIONS = 100
SPLIT_SIZES = (400, 300, 300)
QUERY_COUNT = sum(SPLIT_SIZES)
FLOORS = ('relative', 'fixed_absolute')
BUDGETS = ('full_grid', 'half_dim')
POLICIES = ('task', 'linear', 'task_step', 'guarded_task', 'guarded_linear', 'gate_sweep')
PAIRS = (
    ('task', 'linear'),
    ('guarded_task', 'guarded_linear'),
    ('guarded_task', 'task'),
    ('guarded_linear', 'linear'),
    ('guarded_task', 'task_step'),
    ('guarded_task', 'gate_sweep'),
    ('guarded_linear', 'gate_sweep'),
)


def masks_for_splits():
    rng = np.random.default_rng(SEED)
    boundaries = np.cumsum(SPLIT_SIZES)[:-1]
    masks = np.zeros((len(SPLIT_SIZES), REPETITIONS, QUERY_COUNT))
    for r in range(REPETITIONS):
        indices = np.split(rng.permutation(QUERY_COUNT), boundaries)
        for mask, part in zip(masks, indices, strict=True):
            mask[r, part] = 1
    assert np.all(masks.sum(axis=0) == 1)
    assert np.all(masks.sum(axis=2) == np.array(SPLIT_SIZES)[:, None])
    return masks


def load_ap(path, cell):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(cell['grid'], data['grid'])
        ap = np.vstack([data['perq'], data['full']]).astype(np.float64)
    assert ap.shape == (len(cell['grid']) + 1, QUERY_COUNT)
    assert np.isfinite(ap).all() and np.all((ap >= 0) & (ap <= 1))
    np.testing.assert_allclose(
        ap.mean(axis=1), np.r_[(1 - cell['delta']) * cell['full'], cell['full']],
        rtol=0, atol=1e-4,
    )
    return ap


def candidates(cell, proposal_scores, eps, anchors, decide):
    grid = cell['grid']
    proposal_loss = 1 - proposal_scores[:-1] / proposal_scores[-1]
    task, branch, read = decide(grid, cell['rho'], proposal_loss.__getitem__, anchors, eps)
    linear, linear_branch, linear_read = decide(
        grid, cell['rho'], proposal_loss.__getitem__, anchors, eps, interpolate='linear',
    )
    assert linear_branch == branch and linear_read == read
    step = min(task + 1, len(grid) - 1) if task is not None else None
    return {
        'task': task, 'linear': linear, 'task_step': step, 'guarded_task': task,
        'guarded_linear': linear, 'gate_sweep': None,
    }, branch, tuple(int(grid[k]) for k in read)


def choose(proposals, allowed, grid, gate_scores, gate_floor, select_width):
    """Freeze all policies' selections using only proposal and fallback data."""
    lookup = dict(zip(grid, gate_scores[:-1], strict=True))

    def gate_passes(width):
        return lookup[width] >= gate_floor

    decisions = {}
    for name in POLICIES:
        index = proposals[name]
        proposal = grid[index] if index is not None else None
        if name.startswith('guarded_') or name == 'gate_sweep':
            decision = select_width(proposal, allowed, gate_passes)
            selected, checked = decision.width, decision.checked
            assert len(checked) == len(set(checked))
            assert set(checked).issubset(allowed)
            if selected is not None:
                assert checked[-1] == selected and gate_passes(selected)
                assert not any(gate_passes(w) for w in checked[:-1])
            else:
                assert set(checked) == set(allowed)
        else:
            selected = proposal if proposal in allowed else None
            checked = ()
        decisions[name] = proposal, selected, checked
    return decisions


def replay(cell, means, eps, anchors, decide, select_width, full_candidate_matches_reference):
    grid = tuple(map(int, cell['grid']))
    scores_index = {width: j for j, width in enumerate(grid)}
    dim = cell['dim']
    menus = {'full_grid': grid, 'half_dim': tuple(w for w in grid if w <= dim // 2)}
    for split in range(REPETITIONS):
        proposal_scores, gate_scores = means[:2, split]
        proposals, branch, proposal_reads = candidates(cell, proposal_scores, eps, anchors, decide)
        frozen = []
        for floor_name in FLOORS:
            proposal_floor = (1 - eps) * proposal_scores[-1]
            gate_floor = (1 - eps) * gate_scores[-1] if floor_name == 'relative' else proposal_floor
            for budget, allowed in menus.items():
                decisions = choose(
                    proposals, allowed, grid, gate_scores, gate_floor, select_width,
                )
                frozen.append((floor_name, budget, allowed, gate_floor, decisions))

        test = means[2, split]
        for floor_name, budget, allowed, gate_floor, decisions in frozen:
            test_floor = (1 - eps) * test[-1] if floor_name == 'relative' else proposal_floor
            test_oracle = next((w for w in allowed if test[scores_index[w]] >= test_floor), None)
            gate_oracle = next((w for w in allowed if gate_scores[scores_index[w]] >= gate_floor), None)
            assert decisions['gate_sweep'][1] == gate_oracle
            for name, (proposal, selected, scans) in decisions.items():
                if scans:
                    assert (selected is None) == (gate_oracle is None)
                have_proposal = proposal in allowed
                p = scores_index[proposal] if have_proposal else None
                j = scores_index[selected] if selected is not None else None
                measures = proposal_reads if name != 'gate_sweep' else ()
                uses_proposal_ref = name != 'gate_sweep' or floor_name == 'fixed_absolute'
                uses_gate_ref = bool(scans) and floor_name == 'relative'
                proposal_reuse = uses_proposal_ref and full_candidate_matches_reference and dim in measures
                gate_reuse = uses_gate_ref and full_candidate_matches_reference and dim in scans
                proposal_dim_queries = SPLIT_SIZES[0] * (sum(measures) + (uses_proposal_ref - proposal_reuse) * dim)
                gate_dim_queries = SPLIT_SIZES[1] * (sum(scans) + (uses_gate_ref - gate_reuse) * dim)
                test_score = float(test[j]) if j is not None else None
                yield dict(
                    cell=cell['id'], split=split, floor=floor_name, budget=budget, policy=name,
                    dimension=dim, allowed_count=len(allowed),
                    allowed_max=allowed[-1] if allowed else None,
                    proposal_branch=branch if name != 'gate_sweep' else None,
                    proposal_width=proposal, proposal_allowed=have_proposal,
                    proposal_split_pass=bool(proposal_scores[p] >= proposal_floor) if have_proposal else None,
                    # The gate score at an unguarded proposal is an offline diagnostic.
                    initial_gate_pass=bool(gate_scores[p] >= gate_floor) if have_proposal else None,
                    initial_test_pass=bool(test[p] >= test_floor) if have_proposal else None,
                    proposal_probe_widths=' '.join(map(str, measures)), proposal_probes=len(measures),
                    proposal_below_full_probes=sum(w < dim for w in measures),
                    proposal_ref_scans=int(uses_proposal_ref), proposal_ref_reuse=int(proposal_reuse),
                    proposal_width_sum=sum(measures), proposal_dimension_queries=proposal_dim_queries,
                    gate_check_widths=' '.join(map(str, scans)), gate_checks=len(scans),
                    gate_below_full_checks=sum(w < dim for w in scans),
                    gate_ref_scans=int(uses_gate_ref), gate_ref_reuse=int(gate_reuse),
                    gate_width_sum=sum(scans), gate_dimension_queries=gate_dim_queries,
                    planning_dimension_queries=proposal_dim_queries + gate_dim_queries,
                    selected_width=selected, gate_oracle=gate_oracle, test_oracle=test_oracle,
                    gate_score=float(gate_scores[j]) if j is not None else None,
                    test_score=test_score, proposal_floor=float(proposal_floor),
                    gate_floor=float(gate_floor), test_floor=float(test_floor),
                    test_status='no_selection' if j is None else 'pass' if test_score >= test_floor else 'fail',
                    width_over_test_oracle=(selected / test_oracle
                                            if j is not None and test_score >= test_floor else None),
                    test_shortfall_map_pp=100 * max(0, test_floor - test_score) if j is not None else None,
                )


def distribution(values):
    if not values:
        return None
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), max=max(values))


def status_counts(rows):
    trial_count = len(rows)
    passed = sum(r['test_status'] == 'pass' for r in rows)
    failed = sum(r['test_status'] == 'fail' for r in rows)
    return dict(
        trials=trial_count, selected=passed + failed, test_pass=passed, test_fail=failed,
        no_selection=trial_count - passed - failed,
        test_pass_fraction=passed / trial_count,
        selected_test_fail_fraction=failed / (passed + failed) if passed + failed else None,
    )


def policy_summary(rows, by_cell):
    eligible = [r for r in rows if r['proposal_allowed']]
    chosen = [r for r in rows if r['selected_width'] is not None]
    gate_impossible = [r for r in rows if r['gate_oracle'] is None]
    test_impossible = [r for r in rows if r['test_oracle'] is None]
    selected_test_failures = [r for r in chosen if r['test_status'] == 'fail']
    worst_test = min(r['test_pass'] for r in by_cell)
    worst_failed = max(r['test_fail'] for r in by_cell)
    max_shortfall = max((r['test_shortfall_map_pp'] for r in selected_test_failures), default=None)
    return dict(
        **status_counts(rows), proposals_in_budget=len(eligible),
        proposal_split_pass=sum(r['proposal_split_pass'] for r in eligible),
        initial_gate_pass=sum(r['initial_gate_pass'] for r in eligible),
        initial_test_pass=sum(r['initial_test_pass'] for r in eligible),
        selected_after_moving=sum(r['selected_width'] != r['proposal_width'] for r in chosen),
        gate_infeasible=len(gate_impossible), test_infeasible=len(test_impossible),
        both_infeasible=sum(r['test_oracle'] is None for r in gate_impossible),
        no_selection_when_test_feasible=sum(r['selected_width'] is None and r['test_oracle'] is not None
                                            for r in rows),
        selected_when_test_infeasible=sum(r['selected_width'] is not None for r in test_impossible),
        worst_cell_test_pass=worst_test,
        worst_by_passes=[r['cell'] for r in by_cell if r['test_pass'] == worst_test],
        worst_cell_selected_test_fail=worst_failed,
        worst_by_selected_failures=[r['cell'] for r in by_cell if r['test_fail'] == worst_failed],
        max_test_shortfall_map_pp=max_shortfall,
        selected_width=distribution([r['selected_width'] for r in chosen]),
        passing_width_over_test_oracle=distribution(
            [r['width_over_test_oracle'] for r in chosen if r['width_over_test_oracle'] is not None]
        ),
        proposed_above_budget=sum(r['proposal_width'] is not None and not r['proposal_allowed']
                                  for r in rows),
        proposal_probes=distribution([r['proposal_probes'] for r in rows]),
        proposal_below_full_probes=distribution([r['proposal_below_full_probes'] for r in rows]),
        proposal_probes_above_budget=distribution([
            sum(int(w) > r['allowed_max'] for w in r['proposal_probe_widths'].split())
            if r['allowed_max'] is not None else r['proposal_probes'] for r in rows
        ]),
        gate_checks=distribution([r['gate_checks'] for r in rows]),
        gate_below_full_checks=distribution([r['gate_below_full_checks'] for r in rows]),
        gate_checks_when_infeasible=distribution([r['gate_checks'] for r in gate_impossible]),
        proposal_reference_scans=distribution([r['proposal_ref_scans'] for r in rows]),
        gate_reference_scans=distribution([r['gate_ref_scans'] for r in rows]),
        proposal_reference_reuses=sum(r['proposal_ref_reuse'] for r in rows),
        gate_reference_reuses=sum(r['gate_ref_reuse'] for r in rows),
        proposal_width_sum=distribution([r['proposal_width_sum'] for r in rows]),
        gate_width_sum=distribution([r['gate_width_sum'] for r in rows]),
        planning_dimension_queries=distribution([r['planning_dimension_queries'] for r in rows]),
    )


def pair_summary(rows_by_trial, pairs):
    all_cells = sorted({cell for cell, _ in rows_by_trial})
    for a, b in pairs:
        matched = [(policies[a], policies[b]) for policies in rows_by_trial.values()]
        both_pass = [(x, y) for x, y in matched if x['test_status'] == y['test_status'] == 'pass']
        differences = [y['selected_width'] - x['selected_width'] for x, y in both_pass]
        smaller_saving = [100 * (y['selected_width'] - x['selected_width']) / y['selected_width']
                          for x, y in both_pass if x['selected_width'] < y['selected_width']]
        left_only = sum(x['test_status'] == 'pass' and y['test_status'] != 'pass' for x, y in matched)
        right_only = sum(y['test_status'] == 'pass' and x['test_status'] != 'pass' for x, y in matched)
        yield dict(
            left=a, right=b, cells=len(all_cells), n=len(matched), both_pass=len(both_pass),
            left_only_pass=left_only, right_only_pass=right_only,
            left_pass_right_fail=sum(x['test_status'] == 'pass' and y['test_status'] == 'fail' for x, y in matched),
            left_pass_right_no_selection=sum(
                x['test_status'] == 'pass' and y['test_status'] == 'no_selection' for x, y in matched
            ),
            right_pass_left_fail=sum(y['test_status'] == 'pass' and x['test_status'] == 'fail' for x, y in matched),
            right_pass_left_no_selection=sum(
                y['test_status'] == 'pass' and x['test_status'] == 'no_selection' for x, y in matched
            ),
            neither_pass=len(matched) - len(both_pass) - left_only - right_only,
            left_smaller_both_pass=sum(d > 0 for d in differences),
            equal_both_pass=sum(d == 0 for d in differences),
            left_larger_both_pass=sum(d < 0 for d in differences),
            median_left_width_saving_dimensions=float(np.median(differences)) if differences else None,
            median_left_width_saving_pct_when_smaller=float(np.median(smaller_saving)) if smaller_saving else None,
            mean_left_minus_right_gate_checks=float(np.mean([x['gate_checks'] - y['gate_checks'] for x, y in matched])),
            mean_left_minus_right_dimension_queries=float(np.mean(
                [x['planning_dimension_queries'] - y['planning_dimension_queries'] for x, y in matched]
            )),
        )


def summaries(rows):
    conditions, cell_records, pair_records = [], [], []
    for floor in FLOORS:
        for budget in BUDGETS:
            condition = dict(floor=floor, budget=budget)
            matched = {}
            for r in rows:
                if r['floor'] == floor and r['budget'] == budget:
                    matched.setdefault((r['cell'], r['split']), {})[r['policy']] = r
            assert len(matched) == 19 * REPETITIONS and all(len(m) == len(POLICIES) for m in matched.values())
            pairs = list(pair_summary(matched, PAIRS))
            pair_records.extend(dict(**condition, **p) for p in pairs)
            policies = {}
            for policy in POLICIES:
                policy_rows = [m[policy] for m in matched.values()]
                by_cell = {}
                for r in policy_rows:
                    by_cell.setdefault(r['cell'], []).append(r)
                details = []
                for cell, records in by_cell.items():
                    details.append(dict(
                        **condition, policy=policy, cell=cell, **status_counts(records),
                        gate_infeasible=sum(r['gate_oracle'] is None for r in records),
                        test_infeasible=sum(r['test_oracle'] is None for r in records),
                        average_gate_checks=float(np.mean([r['gate_checks'] for r in records])),
                        max_test_shortfall_map_pp=max(
                            (r['test_shortfall_map_pp'] for r in records if r['test_status'] == 'fail'),
                            default=None,
                        ),
                    ))
                cell_records.extend(details)
                policies[policy] = policy_summary(policy_rows, details)
            conditions.append(dict(**condition, policies=policies, paired=pairs))
    return conditions, cell_records, pair_records


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='curve verification archive with data/ and scripts/')
    parser.add_argument('mesh', type=Path, help='19 archived per-query exact score grids')
    parser.add_argument('out', type=Path, help='new directory for replay output')
    parser.add_argument('--fallback-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'eab' / 'benchmark')
    args = parser.parse_args()
    sys.path[:0] = [str(args.archive.resolve() / 'scripts'), str(args.fallback_dir.resolve())]
    from sb_probe import EPS, PRIOR, decide, idx_for
    from sb_review_checks import load_cells
    from width_fallback import select_width

    parts = args.archive / 'data' / 'metric_std_parts'
    inputs = sorted(parts.glob('*.json'))
    assert len(inputs) == 11
    assert all(p.read_bytes() == (args.mesh.parent / 'metric_std_parts' / p.name).read_bytes() for p in inputs)
    cells = load_cells(args.archive / 'data')
    mesh_paths = [args.mesh / (c['id'].replace('/', '__') + '.npz') for c in cells]
    assert len(cells) == 19 and sum(len(c['grid']) for c in cells) == 486
    assert all(c['n'] == QUERY_COUNT for c in cells)
    assert all(c['grid'][-1] <= c['dim'] for c in cells)

    masks = masks_for_splits()
    rows = []
    full_candidate_reusable_cells = []
    for cell, mesh_path in zip(cells, mesh_paths, strict=True):
        ap = load_ap(mesh_path, cell)
        means = (masks @ ap.T) / np.array(SPLIT_SIZES)[:, None, None]
        assert np.all(means[:, :, -1] > 0)
        full_reusable = cell['grid'][-1] == cell['dim'] and np.array_equal(ap[-2], ap[-1])
        if full_reusable:
            full_candidate_reusable_cells.append(cell['id'])
        rows.extend(replay(cell, means, EPS, idx_for(cell, *PRIOR), decide, select_width, bool(full_reusable)))
    assert len(rows) == len(cells) * REPETITIONS * len(FLOORS) * len(BUDGETS) * len(POLICIES)
    conditions, cells_stats, pair_stats = summaries(rows)

    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / 'decisions.csv', rows)
    write_csv(args.out / 'cells.csv', cells_stats)
    write_csv(args.out / 'paired.csv', pair_stats)
    input_paths = inputs + mesh_paths + [Path(sys.modules[m].__file__) for m in (
        'sb_probe', 'sb_review_checks', 'sb_acceptance', 'sb_common', 'sb_lodo_true', 'width_fallback',
    )] + [Path(__file__)]
    with (args.out / 'inputs.sha256').open('x', encoding='utf-8') as f:
        for path in input_paths:
            f.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.resolve()}\n')
    summary = dict(
        host=platform.node(), kernel=platform.release(), python=platform.python_version(), numpy=np.__version__,
        seed=SEED, repetitions=REPETITIONS, split_sizes=SPLIT_SIZES, cells=len(cells), grid_points=486,
        loss_tolerance=EPS, task_anchors=PRIOR, reference_files_byte_matched=len(inputs),
        full_candidate_reusable_cells=full_candidate_reusable_cells,
        scope='measured exact grid; repeated disjoint splits of the same queries and fixed galleries',
        cost='arithmetic proxy with fixed gallery per cell; dimension-queries include references and reuse an identical full-dimension candidate score in the same split',
        conditions=conditions,
    )
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                          encoding='utf-8')
    print(f'{platform.node()}: {len(cells)} exact cells, {len(rows)} policy decisions, NumPy {np.__version__}')


if __name__ == '__main__':
    main()
