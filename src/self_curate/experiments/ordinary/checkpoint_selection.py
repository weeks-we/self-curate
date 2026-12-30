"""Post-evaluation disk retention; all LR/epoch scores remain reportable."""
import math
from pathlib import Path
from .common import read,write,sha,digest
from .checkpoint_lifecycle import retire


def final_score(record,benchmarks,backend,synthetic):
    stages=record['model']['epoch_checkpoints']
    last=stages[-1]
    node=last.get('node') or ('progress-'+str(len(stages)) if last.get('progress') is not None else 'epoch-'+str(last['epoch']).zfill(2))
    metrics=[]
    for name in benchmarks:
        result=record['evaluations'][node+'/'+name];backend.verify_result(result)
        grade=read(result['path']);score=grade.get('score')
        if score is None and synthetic:
            metrics.append({'benchmark':name,'metric':grade.get('metric'),'score':None,'result_sha256':result['sha256']});continue
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:raise ValueError('Missing/invalid primary score for retention: '+name)
        metrics.append({'benchmark':name,'metric':grade.get('metric'),'score':score,'result_sha256':result['sha256']})
    if not metrics:raise ValueError('No benchmarks for checkpoint retention')
    return {'mean':None if any(m['score'] is None for m in metrics) else sum(m['score'] for m in metrics)/len(metrics),'metrics':metrics,'model_identity':last['model']['identity']}


def release_final(folder,record,backend,decision_identity):
    """Extend durable retirement authorization before deleting the unselected final."""
    expected=list(record['evaluations'])
    retire(folder,record,backend,expected,preserve_last=True)
    marker=Path(folder)/'checkpoint-retirement.json';receipt=read(marker)
    previous=receipt.get('final_retention_selection')
    if previous and previous!=decision_identity:raise ValueError('Checkpoint retention decision changed')
    if receipt.get('retained'):
        receipt['paths']+= [v['path'] for v in receipt['retained']]
        receipt['retained']=[];receipt['status']='authorized'
        receipt['final_retention_selection']=decision_identity
        write(marker,receipt)
    return retire(folder,record,backend,expected)


def apply(root,state,state_file,records,decision,backend,*,nice=False):
    root=Path(root);path=root/'checkpoint-selection.json';decision['identity']=digest(decision)
    prior=state.get('checkpoint_selection')
    if prior and (not path.is_file() or sha(path)!=prior['sha256']):raise ValueError('Checkpoint selection receipt missing/changed')
    if path.exists() and read(path)!=decision:raise ValueError('Checkpoint retention decision changed')
    for key,record in records.items():
        previous=record.get('retirement')
        if previous and sha(previous['path'])!=previous['sha256']:
            receipt=read(previous['path'])
            if (root/'complete.json').exists() or key in decision['kept_branches'] or receipt.get('final_retention_selection')!=decision['identity']:
                raise ValueError('Checkpoint retirement receipt changed')
    # Check winners first, including when finishing an interrupted loser retirement.
    for key in sorted(records,key=lambda k:(k not in decision['kept_branches'],k)):
        record=records[key]
        folder=root/'branches'/key if nice else root/key
        record['retirement']=retire(folder,record,backend,list(record['evaluations']),preserve_last=True)
    write(path,decision)
    state['checkpoint_selection']={'path':str(path.resolve()),'sha256':sha(path),'kept_branches':decision['kept_branches']}
    write(state_file,state)  # Publish the exact selection before any final deletion.
    if hasattr(backend,'stop'):backend.stop()
    for key in records:
        folder=root/'branches'/key if nice else root/key
        if key not in decision['kept_branches']:
            records[key]['retirement']=release_final(folder,records[key],backend,decision['identity'])
        else:
            records[key]['retirement']=retire(folder,records[key],backend,list(records[key]['evaluations']),preserve_last=True)
        write(state_file,state)
    return state['checkpoint_selection']


def ordinary(plan,backend,root,state,state_file):
    if plan['config']['runtime'].get('checkpoint_cleanup',{}).get('final_lr_retention')!='best_domain_macro_mean':return
    jobs=[j for j in plan['jobs'] if j.get('method')!='initial']
    records={j['job_id']:state['completed'][j['job_id']] for j in jobs}
    if any(v.get('status')=='incomplete_budget' or v['model'].get('budget_status')=='insufficient' for v in records.values()):return
    groups={};scores={};kept=[]
    for job in jobs:
        key=job['job_id']
        expected={'epoch-'+str(i).zfill(2)+'/'+b for i in range(1,job['epochs']+1) for b in job['benchmarks']}
        if set(records[key].get('evaluations',{}))!=expected:raise ValueError('Incomplete ordinary evaluations; retain checkpoints')
        groups.setdefault((job['domain'],job['method']),[]).append(job)
        scores[key]=final_score(records[key],job['benchmarks'],backend,plan['synthetic'])
    for pair in groups.values():
        if len(pair)!=2 or len({j['learning_rate'] for j in pair})!=2:raise ValueError('Retention requires exactly two LR branches per domain/method')
        winner=min(pair,key=lambda j:(-(scores[j['job_id']]['mean'] or 0),j['learning_rate']))
        kept.append(winner['job_id'])
    return apply(root,state,state_file,records,{'schema':'checkpoint-selection-v1','scope':'ordinary','policy':'final_epoch_domain_equal_benchmark_primary_mean','tie_break':'lower_learning_rate','synthetic':plan['synthetic'],'scores':scores,'kept_branches':sorted(kept),'all_results_retained':True},backend)


def nice(plan,backend,root,state,state_file):
    cleanup=plan['main']['runtime'].get('checkpoint_cleanup',{})
    if plan['main'].get('experiment')=='exp003_llama_old_coding_nice_control' and cleanup.get('nice_final_lr_retention')=='retire_all_after_verified_evaluation':
        records=state['branches'];count=len(plan['nice']['checkpoint_fractions'])
        expected={f'progress-{i}/{b}' for i in range(1,count+1) for b in ['taco_dev']+plan['nice']['evaluation']['benchmarks']}
        branches={g+'-lr'+format(lr,'.8g') for g in ('low','high') for lr in plan['learning_rates']}
        if set(records)!=branches or any(set(r.get('evaluations',{}))!=expected or len(r['model']['epoch_checkpoints'])!=count for r in records.values()):
            raise ValueError('Incomplete NICE control; retain checkpoints')
        # Validate all phase and training costs before authorizing any weight deletion.
        from .nice_cost import summarize
        summarize(plan,state,root,persist=False)
        scores={key:final_score(r,plan['nice']['evaluation']['benchmarks'],backend,plan['synthetic']) for key,r in records.items()}
        return apply(root,state,state_file,records,{'schema':'checkpoint-selection-v1','scope':'nice','policy':'retire_all_after_verified_evaluation','synthetic':plan['synthetic'],'scores':scores,'kept_branches':[],'all_results_retained':True},backend,nice=True)
    if plan['main']['runtime'].get('checkpoint_cleanup',{}).get('nice_final_lr_retention')!='largest_high_minus_low_macro_mean':return
    scores={};gaps=[];records=state['branches']
    expected={f'progress-{i}/{b}' for i in range(1,4) for b in ['taco_dev']+plan['nice']['evaluation']['benchmarks']}
    expected_branches={g+'-lr'+format(lr,'.8g') for g in ('low','high') for lr in plan['learning_rates']}
    if set(records)!=expected_branches:raise ValueError('Incomplete NICE LR pairs; retain checkpoints')
    for key,record in records.items():
        if len(record['model']['epoch_checkpoints'])!=3 or set(record.get('evaluations',{}))!=expected:raise ValueError('Incomplete NICE evaluations; retain checkpoints')
        scores[key]=final_score(record,plan['nice']['evaluation']['benchmarks'],backend,plan['synthetic'])
    for lr in plan['learning_rates']:
        low='low-lr'+format(lr,'.8g');high='high-lr'+format(lr,'.8g')
        a=scores[high]['mean'];b=scores[low]['mean']
        gaps.append({'learning_rate':lr,'high_minus_low':None if a is None or b is None else a-b,'kept_branches':[low,high]})
    winner=min(gaps,key=lambda v:(-(v['high_minus_low'] or 0),v['learning_rate']))
    return apply(root,state,state_file,records,{'schema':'checkpoint-selection-v1','scope':'nice','policy':'final_progress_high_minus_low_equal_benchmark_primary_mean','tie_break':'lower_learning_rate','diagnostic_excluded':True,'synthetic':plan['synthetic'],'scores':scores,'gaps':gaps,'kept_branches':sorted(winner['kept_branches']),'all_results_retained':True},backend,nice=True)
