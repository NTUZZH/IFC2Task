#!/usr/bin/env python3
"""Numbers of the test on 108 tasks of the closest public benchmark of IFC edits (Section 5.5 and Section S6).

  usage: python analysis/make_macros_public_benchmark.py [OUT.tex]     (default analysis_out/macros_pm_ext.tex)

Inputs (all in this repository):
  tasks/public_benchmark/subset_108.json                the 108 task ids, 12 per operation and reference category
  tasks/public_benchmark/coverage_labels.jsonl          covered / not covered, fixed before the runs from task metadata
                                                        and instruction text
  tasks/public_benchmark/base_model_selection_40.json   the 40 tasks on which the base model was chosen
  results/public_benchmark/<run>/per_task_*.jsonl       per-task rows of the runs in the harness of this study
  results/public_benchmark/published_runs/<run>.jsonl   the checker's scores of the edited models that the authors of
                                                        the public benchmark released for four commercial models
  results/public_benchmark/published_rules/*.csv        the unedited source models and the ground truths scored under
                                                        the benchmark's published rules (the property of those rules
                                                        that Section 5.5 reports)

A task counts as completed when geometry, semantics and topology all reach 0.9 (the paper's verdict). Paired
differences use a task-level bootstrap (10,000 resamples, seed 20261201, tasks in the order of subset_108.json) and
the exact two-sided McNemar test.
"""
import csv
import json
import os
import sys
from math import comb

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(ROOT, 'results', 'public_benchmark')
T = os.path.join(ROOT, 'tasks', 'public_benchmark')
AX = ('geometry', 'semantics', 'topology')
RUNS = {'Ours': 'ifc2task9b/per_task_grpo_v14_c20.jsonl',
        'Base': 'base_documented/per_task_Qwen3.5-9B.jsonl',
        'BaseBare': 'base_library_without_description/per_task_Qwen3.5-9B.jsonl',
        'SonFiveFiveAlone': 'commercial_alone/per_task_claude-sonnet-5-5.jsonl',
        'SonFiveFiveLib': 'commercial_library_note/per_task_claude-sonnet-5-5.jsonl',
        'Gem': 'published_runs/gemini-flash-3.0.jsonl', 'Son': 'published_runs/claude-sonnet.jsonl',
        'Gpt': 'published_runs/gpt-5.4.jsonl', 'Mini': 'published_runs/gpt-5.4-mini.jsonl'}
PUB = ('Gem', 'Son', 'Gpt', 'Mini')


def verdicts(path, sub):
    d = {}
    for line in open(path):
        r = json.loads(line)
        sc = r.get('score') or {}
        d.setdefault(r['task_id'], all((sc.get(a) or 0) >= 0.9 for a in AX))
    assert all(t in d for t in sub), path
    return {t: d[t] for t in sub}


def boot(diff, seed=20261201, n=10000):
    diff = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def signed(x):
    return ('\\ensuremath{-}' if x < 0 else '') + f'{100 * abs(x):.1f}'


def f3(x):
    return f'{x:.3f}'


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'analysis_out', 'macros_pm_ext.tex')
    sub = json.load(open(os.path.join(T, 'subset_108.json')))
    lab = {json.loads(l)['task_id']: json.loads(l) for l in open(os.path.join(T, 'coverage_labels.jsonl'))}
    sl = set(json.load(open(os.path.join(T, 'base_model_selection_40.json'))))
    sets = {'All': list(sub), 'Cov': [t for t in sub if lab[t]['coverage'] == 'covered'],
            'Uncov': [t for t in sub if lab[t]['coverage'] == 'not covered']}
    V = {k: verdicts(os.path.join(R, p), sub) for k, p in RUNS.items()}
    M = {'ExtN': len(sub), 'ExtCovN': len(sets['Cov']), 'ExtUncovN': len(sets['Uncov']),
         'ExtSliceN': len(sl), 'ExtSliceInTasks': len(sl & set(sub))}
    for k in V:
        M[f'Ext{k}Done'] = sum(V[k].values())
        M[f'Ext{k}DoneRate'] = f'{100 * np.mean([V[k][t] for t in sub]):.1f}'
        for s in ('Cov', 'Uncov'):
            M[f'Ext{k}Done{s}'] = sum(V[k][t] for t in sets[s])
    done = [M[f'Ext{k}Done'] for k in PUB]
    M['ExtPubDoneMin'], M['ExtPubDoneMax'] = min(done), max(done)
    for k in ('Base',) + PUB:
        for s, sel in sets.items():
            d = [float(V['Ours'][t]) - float(V[k][t]) for t in sel]
            lo, hi = boot(d)
            b = sum(1 for t in sel if V['Ours'][t] and not V[k][t])
            c = sum(1 for t in sel if V[k][t] and not V['Ours'][t])
            p = mcnemar(b, c)
            tag = f'ExtDoneDiff{k}{s}'
            M[tag], M[tag + 'Lo'], M[tag + 'Hi'] = signed(float(np.mean(d))), signed(lo), signed(hi)
            M[tag + 'P'] = '<0.001' if p < 0.001 else f'{p:.3f}'
    rest = [t for t in sub if t not in sl]
    M['ExtRestN'] = len(rest)
    for k in ('Ours', 'Base') + PUB:
        M[f'ExtRest{k}Done'] = sum(V[k][t] for t in rest)
    b = sum(1 for t in rest if V['Ours'][t] and not V['Base'][t])
    c = sum(1 for t in rest if V['Base'][t] and not V['Ours'][t])
    p = mcnemar(b, c)
    M['ExtRestDiffBaseP'] = '<0.001' if p < 0.001 else f'{p:.3f}'
    rp = [M[f'ExtRest{k}Done'] for k in PUB]
    M['ExtRestPubDoneMin'], M['ExtRestPubDoneMax'] = min(rp), max(rp)
    ops = {t: lab[t]['operation'] for t in sub}
    for op in ('create', 'update', 'delete'):
        for s in ('Cov', 'Uncov'):
            sel = [t for t in sets[s] if ops[t] == op]
            M[f'Ext{op.capitalize()}{s}N'] = len(sel)
            for k in ('Ours', 'Base'):
                M[f'Ext{k}{op.capitalize()}{s}Done'] = sum(V[k][t] for t in sel)
    M['ExtOpsPerCell'] = min(sum(1 for t in sub if ops[t] == o and lab[t]['category'] == c)
                             for o in ('create', 'update', 'delete') for c in ('direct', 'spatial', 'topological'))
    for k in ('Ours', 'Base'):
        rows = {}
        for line in open(os.path.join(R, RUNS[k])):
            r = json.loads(line)
            rows.setdefault(r['task_id'], r)
        M[f'Ext{k}Rounds'] = f"{np.mean([rows[t]['tool_rounds'] for t in sub]):.1f}"
        M[f'Ext{k}NoCommit'] = sum(1 for t in sub if not rows[t].get('committed'))
        cu = [t for t in sets['Uncov'] if ops[t] == 'create']
        M[f'Ext{k}CreateUncovCommitted'] = sum(1 for t in cu if rows[t].get('committed'))
        M[f'Ext{k}CreateUncovNoCommit'] = sum(1 for t in cu if not rows[t].get('committed'))
    rules = os.path.join(R, 'published_rules')
    une = {r['task_id']: r for r in csv.DictReader(open(os.path.join(rules, 'unedited_source_models.csv')))}
    gt = {r['task_id']: r for r in csv.DictReader(open(os.path.join(rules, 'ground_truths_against_themselves.csv')))}
    M['ExtNoEditAll'] = f3(np.mean([float(une[t]['final_score']) for t in sub]))
    for op in ('create', 'update', 'delete'):
        M[f'ExtNoEdit{op.capitalize()}'] = f3(np.mean([float(une[t]['final_score']) for t in sub if ops[t] == op]))
    M['ExtCeil'] = f3(np.mean([float(gt[t]['final_score']) for t in sub]))
    M['ExtDeleteCap'] = f3(max(float(gt[t]['final_score']) for t in sub if ops[t] == 'delete'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write('% Written by analysis/make_macros_public_benchmark.py from results/public_benchmark/.\n')
        for k, v in M.items():
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    print(f'wrote {len(M)} macros to {out}')


if __name__ == '__main__':
    main()
