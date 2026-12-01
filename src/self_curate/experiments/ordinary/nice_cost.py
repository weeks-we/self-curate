"""NICE phase resource receipts; checkpoint costs are cumulative, never summed twice."""
from pathlib import Path
from .common import read,write,sha


def worker_cost(root,mode,synthetic=False):
    root=Path(root)
    attempts=[read(p) for p in sorted((root/'attempts').glob('*.json'))]
    if any(a.get('status')=='running' for a in attempts):raise ValueError('Unreconciled NICE worker attempt; inspect its process/log before retrying')
    value={'schema':'nice-phase-cost-v1','phase':mode,'synthetic':synthetic,
           'attempts':len(attempts),'failed_attempts':sum(a['status']!='complete' for a in attempts),
           'wall_seconds':sum(a['wall_seconds'] for a in attempts),
           'gpu_hours':sum(a['allocated_gpu_hours'] for a in attempts),
           'gpu_hours_basis':'allocated GPU count times launcher wall time; includes load, wait and failed attempts, not utilization',
           'monetary_cost':None,'attempt_receipts':{str(p.resolve()):sha(p) for p in sorted((root/'attempts').glob('*.json'))}}
    completion=root/'complete.json'
    if completion.is_file():
        records=read(completion)['records']
        value.update(completion_path=str(completion.resolve()),completion_sha256=sha(completion),record_count=len(records))
        if mode=='rollout':
            value.update(input_tokens=sum(len(r['prompt_token_ids']) for r in records),output_tokens=sum(len(r['generated_token_ids']) for r in records))
        else:
            value.update(input_tokens=sum(r['input_tokens'] for r in records),supervised_tokens=sum(r['supervised_tokens'] for r in records))
    write(root.parent/(mode+'-cost.json'),value)
    return value


def auxiliary(plan,root):
    root=Path(root);synthetic=plan['synthetic'];result=[]
    if plan['nice'].get('warmup',{}).get('enabled'):
        reference=read(root/'warmup/reference.json');model=reference['scoring_reference']
        if synthetic:cost={'gpu_hours':None,'train_wall_seconds':None,'synthetic':True}
        else:
            path=Path(model['base_path'])/'training-cost.json'
            cost=read(path)
            if not isinstance(cost.get('gpu_hours'),(float,int)) or cost['gpu_hours']<0:raise ValueError('Missing warmup GPU cost')
            cost={**cost,'receipt_path':str(path.resolve()),'receipt_sha256':sha(path)}
        result.append({'phase':'warmup','checkpoint':'last','model_identity':model['identity'],**cost})
    for mode in ('rollout','gradient'):
        path=root/(mode+'-cost.json');cost=read(path)
        if cost.get('completion_path') and sha(cost['completion_path'])!=cost['completion_sha256']:raise ValueError('NICE worker completion changed')
        for receipt,checksum in cost['attempt_receipts'].items():
            if sha(receipt)!=checksum:raise ValueError('NICE phase cost receipt changed')
        result.append(cost)
    for phase in ('canonical','rollout-grading'):
        path=root/phase/'grading/cost.json'
        if path.is_file():result.append({'phase':phase,'grading_wall_seconds':read(path)['wall_seconds'],'receipt_path':str(path.resolve()),'receipt_sha256':sha(path)})
        elif not synthetic:raise ValueError('Missing NICE grader cost: '+phase)
    return result


def summarize(plan,state,root,*,persist=True):
    phases=auxiliary(plan,root);branch_costs=[]
    for key,branch in state['branches'].items():
        cost=branch['model']['epoch_checkpoints'][-1]['model'].get('training_cost',{})
        if not plan['synthetic'] and not isinstance(cost.get('gpu_hours'),(int,float)):raise ValueError('Missing NICE branch cost: '+key)
        branch_costs.append({'phase':'subset_training','branch':key,**cost})
    all_costs=phases+branch_costs
    total=None if plan['synthetic'] else sum(v['gpu_hours'] for v in all_costs if 'gpu_hours' in v)
    value={'schema':'nice-cost-summary-v1','synthetic':plan['synthetic'],'phases':phases,'subset_final_checkpoint_costs':branch_costs,
           'training_and_scoring_gpu_hours':total,'monetary_cost':None,
           'scope':'warmup + rollout/gradient allocated GPU hours + final cumulative subset training; benchmark evaluation separate in summary.csv'}
    if persist:write(Path(root)/'cost-summary.json',value)
    return value
