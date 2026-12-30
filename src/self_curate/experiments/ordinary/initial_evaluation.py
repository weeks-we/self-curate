"""Eight-replica base-model evaluation; durable hard gate before ANY formal SFT."""
import copy,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event,RLock
from .common import read,write,sha,digest,event


def verify_initial(value,backend,output,state,*,require_receipt=True):
    jobs=[j for j in value['jobs'] if j.get('method')=='initial']
    if len(jobs)!=len(value['config']['domains']) or {j['domain'] for j in jobs}!=set(value['config']['domains']):
        raise ValueError('Initial jobs must cover every domain exactly once')
    initial=backend.initial(value['config']);results={}
    for job in jobs:
        if job['benchmarks']!=value['config']['evaluation']['benchmarks'][job['domain']]:raise ValueError('Initial benchmark scope differs from frozen configuration')
        saved=state['completed'].get(job['job_id'],{})
        if saved.get('model',{}).get('identity')!=initial['identity']:raise ValueError('Initial must use the registered original base model')
        expected={'initial/'+b for b in job['benchmarks']}
        if set(saved.get('evaluations',{}))!=expected:raise ValueError('Initial benchmarks incomplete; formal SFT forbidden')
        for label,result in saved['evaluations'].items():
            backend.verify_result(result)
            if backend.kind=='real':
                grade=read(result['path']);score=grade.get('score');count=grade.get('count')
                if grade.get('synthetic') or isinstance(score,bool) or not isinstance(score,(float,int)) or not math.isfinite(score) or isinstance(count,bool) or not isinstance(count,int) or count<1:raise ValueError('Initial needs finite real scores and a positive task count')
                benchmark=label.split('/',1)[1];expected_count=backend.bindings['benchmarks'][benchmark].get('count')
                if expected_count is not None and count!=expected_count:raise ValueError('Initial grading denominator differs from frozen benchmark')
            results[job['job_id']+'/'+label]=result
    receipt={'schema':'ordinary-initial-gate-v1','plan_hash':value['plan_hash'],
        'model_identity':initial['identity'],'results_hash':digest(results),'result_groups':len(results),
        'replicas':8,'synthetic':backend.kind=='mock','passed':True}
    if require_receipt and read(Path(output)/'initial-complete.json')!=receipt:
        raise ValueError('Initial gate receipt mismatch')
    return receipt


def initial_jobs(value,backend,output,state,state_file,*,resume):
    root=Path(output);cfg=copy.deepcopy(value['config']);cfg['evaluation']['replicas']=8
    if backend.kind=='real' and len(cfg['hardware']['gpu_uuids'])!=8:raise ValueError('Initial needs eight authorized GPU UUIDs')
    cancel=Event();lock=RLock();errors=[];futures=[]
    old_cancel=getattr(backend,'cancel_event',None);backend.cancel_event=cancel
    def fail(exc):
        with lock:
            if not errors:errors.append(exc)
        cancel.set()
        if hasattr(backend,'stop'):backend.stop()
    def finish(key,label,fn):
        if cancel.is_set():return
        try:
            result=fn();backend.verify_result(result)
            with lock:
                state['completed'][key].setdefault('evaluations',{})[label]=result
                write(state_file,state)
                event(root,'initial_result',job=key,benchmark=label)
        except BaseException as exc:fail(exc);raise
    try:
        with ThreadPoolExecutor(max_workers=cfg['runtime']['pipeline']['cpu_grading_workers']) as graders:
            try:
                for job in (j for j in value['jobs'] if j.get('method')=='initial'):
                    if sha(job['data'])!=job['data_sha256']:raise ValueError('Initial selection identity changed')
                    key=job['job_id'];folder=root/key/'initial';folder.mkdir(parents=True,exist_ok=True)
                    with lock:
                        saved=state['completed'].setdefault(key,{})
                        if 'model' not in saved:saved['model']=backend.initial(cfg)
                        model=copy.deepcopy(saved['model']);write(state_file,state)
                    if model['identity']!=backend.initial(cfg)['identity']:raise ValueError('Initial reference changed')
                    if hasattr(backend,'verify_model'):backend.verify_model(model)
                    for benchmark in job['benchmarks']:
                        if errors:raise errors[0]
                        label='initial/'+benchmark
                        with lock:cached=copy.deepcopy(saved.get('evaluations',{}).get(label))
                        if cached:backend.verify_result(cached);continue
                        with lock:
                            state['pending']={'job':key,'phase':'initial','benchmark':benchmark};write(state_file,state)
                            event(root,'initial_generate',job=key,benchmark=benchmark,replicas=8)
                        if backend.kind=='mock':
                            fn=lambda j=job,m=model,b=benchmark,f=folder:backend.evaluate(j,cfg,m,b,f,resume=resume)
                        else:
                            ticket=backend.prepare_evaluation(job,cfg,model,benchmark,folder,resume=resume)
                            fn=lambda t=ticket:backend.finish_evaluation(t)
                        futures.append(graders.submit(finish,key,label,fn))
                for future in futures:future.result()
                if errors:raise errors[0]
            except BaseException as exc:fail(exc);raise errors[0]
    finally:
        if hasattr(backend,'stop'):backend.stop()
        backend.cancel_event=old_cancel
    receipt=verify_initial(value,backend,root,state,require_receipt=False)
    write(root/'initial-complete.json',receipt)
    state['pending']=None;write(state_file,state)
    event(root,'initial_gate_passed',result_groups=receipt['result_groups'],replicas=8)
    return receipt
