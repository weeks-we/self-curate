"""Explicit repeated-draw metrics; pass@k and avg@n are different estimands."""
import math
from pathlib import Path
from copy import deepcopy
from .common import read, write, sha, digest


def protocol(config, benchmark):
    value = config['evaluation'].get('sampling_metrics', {}).get(benchmark)
    if value is None:
        return None
    n, ks = value.get('samples'), value.get('pass_k', [])
    if value.get('status') != 'confirmed':
        raise ValueError('Sampling protocol is pending: ' + benchmark)
    if type(n) is not int or n < 1 or any(type(k) is not int or not 1 <= k <= n for k in ks):
        raise ValueError('Invalid repeated-sampling n/k')
    if benchmark not in ('livecodebench','mbpp_plus','bigcodebench','aime25','aime26','hmmt_feb_2026','olympiad','gsm_plus'):
        raise ValueError('pass@k requires independent single-answer correctness')
    if n > 1 and value.get('temperature', 0) <= 0:
        raise ValueError('Repeated greedy decoding is not independent sampling')
    if type(value.get('seed')) is not int:
        raise ValueError('Sampling requires an explicit seed')
    return value


def estimate(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError('Invalid pass@k counts')
    return 1.0 if n-c < k else 1 - math.comb(n-c,k)/math.comb(n,k)


def evaluate(backend, job, config, model, benchmark, output, *, resume):
    spec = protocol(config, benchmark)
    if spec is None:
        return backend.evaluate(job,config,model,benchmark,output,resume=resume)
    output=Path(output)/('sampling-'+benchmark)
    output.mkdir(parents=True,exist_ok=True)
    identity=digest({'model':model['identity'],'benchmark':benchmark,'protocol':config['evaluation']})
    manifest=output/'draws.json'
    state=read(manifest) if manifest.exists() else {'identity':identity,'results':{}}
    if state['identity']!=identity:raise ValueError('Repeated sampling identity changed')
    if spec.get('include_greedy',False):
        if 'greedy' not in state['results']:
            cfg=deepcopy(config)
            cfg['evaluation'].update(temperature=0,top_p=1)
            cfg['evaluation'].pop('seed',None)
            value=backend.evaluate(job,cfg,model,benchmark,output/'greedy',resume=resume)
            backend.verify_result(value);state['results']['greedy']=value;write(manifest,state)
        else:
            backend.verify_result(state['results']['greedy'])
    for i in range(spec['samples']):
        key=str(i)
        if key in state['results']:
            backend.verify_result(state['results'][key]);continue
        cfg=deepcopy(config)
        cfg['evaluation'].update(temperature=spec['temperature'],top_p=spec.get('top_p',1.0),seed=spec['seed']+i)
        value=backend.evaluate(job,cfg,model,benchmark,output/('draw-'+key),resume=resume)
        backend.verify_result(value);state['results'][key]=value;write(manifest,state)
    axes=[]
    for i in range(spec['samples']):
        value=state['results'][str(i)]
        rows=read(value['path'])['per_task']
        axis={r['id']:r['correct'] for r in rows}
        if len(axis)!=len(rows) or not axis or any(type(c) is not bool for c in axis.values()):
            raise ValueError('Invalid per-task sampling correctness')
        axes.append(axis)
    if any(set(a)!=set(axes[0]) for a in axes):raise ValueError('Sampling task IDs differ')
    counts={t:sum(a[t] for a in axes) for t in axes[0]}
    n=spec['samples']
    metrics={'avg@'+str(n):sum(counts.values())/(n*len(counts))}
    metrics.update({'pass@'+str(k):sum(estimate(n,c,k) for c in counts.values())/len(counts) for k in spec.get('pass_k',[])})
    if spec.get('include_greedy',False):
        greedy_rows=read(state['results']['greedy']['path'])['per_task']
        greedy={r['id']:r['correct'] for r in greedy_rows}
        if len(greedy)!=len(greedy_rows) or set(greedy)!=set(counts) or any(type(c) is not bool for c in greedy.values()):
            raise ValueError('Greedy task identity/correctness differs')
        if 'pass@1' in metrics:metrics['sampled_pass@1']=metrics.pop('pass@1')
        metrics['pass@1']=sum(greedy.values())/len(greedy)
        metrics['greedy_pass@1']=metrics['pass@1']
    path=output/'scores.json'
    primary=spec.get('primary','avg@'+str(n))
    if primary not in metrics:raise ValueError('Unknown sampling primary metric')
    write(path,{'benchmark':benchmark,'metric':primary,'score':metrics[primary], 'metrics':metrics,
                'count':len(counts),'samples':n,'protocol':spec,'identity':identity,
                'components':list(state['results'].values()),'per_task_correct_counts':counts})
    # Component cost receipts remain authoritative; never sum overlapping cloud intervals.
    return {'path':str(path.resolve()),'sha256':sha(path),'components':list(state['results'].values())}
