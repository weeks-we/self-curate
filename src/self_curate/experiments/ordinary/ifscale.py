"""IFScale local single-attempt adaptation; never calls the upstream API/judge.

Use only the locked upstream prompt, sampling and keyword predicate.  Full
upstream coherence judging/retries are deliberately NOT represented by this score.
"""
import ast
from pathlib import Path
import random
import re
from .common import digest
from self_curate.preparation.ordinary import normalize_question


def _upstream(root):
    import pandas as pd
    root=Path(root)/'src'
    env={'pd':pd,'random':random,'re':re}
    wanted={'util.py':{'sample_options','evaluate_constraint'},
            'runner.py':{'initial_prompt_template','build_prompt'}}
    for name,names in wanted.items():
        tree=ast.parse((root/name).read_text(encoding='utf-8'))
        kept=[];found=set()
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                kept.append(node);found.add(node.name)
            elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
                kept.append(node);found.update(t.id for t in node.targets if isinstance(t,ast.Name))
        if found!=names:raise ValueError('Locked IFScale pure-function contract changed')
        exec(compile(ast.Module(body=kept,type_ignores=[]),str(root/name),'exec'),env)
    return root,env


def tasks(root):
    root,env=_upstream(root)
    options=env['pd'].read_csv(root/'inputs/pruned_rules.csv',header=None)
    if len(options)<500:raise ValueError('IFScale requires at least 500 official rules')
    for density in range(10,501,10):
        for seed in range(5):
            terms=env['sample_options'](options,density,seed).iloc[:,0].tolist()
            if any(not isinstance(x,str) or not x for x in terms):raise ValueError('Invalid IFScale constraint')
            prompt=env['build_prompt'](terms)
            yield {'id':f'ifscale:density-{density:03d}-seed-{seed}', 'benchmark':'ifscale',
                   'question_hash':digest(normalize_question(prompt)), 'prompt':prompt,
                   'turns':None,'reference':None,'raw':{'constraints':terms,'density':density,'seed':seed,
                   'protocol':'ifscale_local_single_attempt_v1'}}


def grade(task,answer,root):
    _,env=_upstream(root)
    raw=task['raw'];terms=raw['constraints']
    if len(terms)!=raw['density'] or raw['protocol']!='ifscale_local_single_attempt_v1':
        raise ValueError('Invalid frozen IFScale task')
    flags=[env['evaluate_constraint'](answer,x)[0] for x in terms]
    return {'correct':all(flags),'matched':sum(flags),'total':len(flags),
            'density':raw['density'],'seed':raw['seed'],
            'constraint_accuracy':sum(flags)/len(flags),'coherence_judged':False,
            'word_count':len(answer.split()),'protocol':raw['protocol']}


def summarize(results):
    # Every density must contain the same five frozen trials, including failures.
    import statistics
    by={}
    for r in results:by.setdefault(r['density'],[]).append(r)
    if set(by)!=set(range(10,501,10)) or any(len(v)!=5 or {r['seed'] for r in v}!=set(range(5)) for v in by.values()):
        raise ValueError('IFScale density/seed denominator changed')
    bins={str(k):{'count':5,'constraint_accuracy_mean':statistics.mean(r['constraint_accuracy'] for r in v),
                 'constraint_accuracy_std':statistics.pstdev(r['constraint_accuracy'] for r in v),
                 'all_constraints_accuracy':sum(r['correct'] for r in v)/5} for k,v in sorted(by.items())}
    return {'metric':'ifscale_local_single_attempt_macro_constraint_accuracy','correct':None,
            'score':statistics.mean(v['constraint_accuracy_mean'] for v in bins.values()),
            'density_results':bins,'coherence_judged':False,
            'protocol':'ifscale_local_single_attempt_v1','attempts_per_task':1}
