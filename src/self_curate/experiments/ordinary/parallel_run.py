"""Disjoint configurable GPU lanes, asynchronous CPU grading, atomic shared state."""
import copy
from concurrent.futures import ThreadPoolExecutor,as_completed
from threading import RLock,Event
from pathlib import Path
from .common import write,sha,event,digest


class Pipeline:
    def __init__(self,backend,config,output,state,state_file,section):
        self.backend=backend;self.config=config;self.output=Path(output);self.state=state
        self.state_file=state_file;self.section=section;self.lock=RLock();self.abort=Event();self.errors=[];self.futures=[];self.by_job={}
        spec=config['runtime']['pipeline'];self.spec=spec
        self.graders=ThreadPoolExecutor(max_workers=spec['cpu_grading_workers'])
        self.lanes=[]
        ids=config['hardware']['gpu_uuids']
        if backend.kind=='real' and (len(ids)!=8 or len(set(ids))!=8):raise ValueError('Pipeline needs eight exclusive authorized GPUs')
        widths=spec.get('lane_gpu_counts') or [spec['gpus_per_lane']]*spec['lanes']
        if len(widths)!=spec['lanes'] or sum(widths)!=config['hardware']['gpu_count']:
            raise ValueError('Lane GPU partition mismatch')
        for i in range(spec['lanes']):
            lane=backend.fork_lane(i) if hasattr(backend,'fork_lane') else copy.copy(backend)
            lane.port_base=spec['base_port']+i*spec['port_stride'];lane.cancel_event=self.abort
            width=widths[i];offset=sum(widths[:i])
            cfg=copy.deepcopy(config);cfg['hardware']['gpu_uuids']=ids[offset:offset+width]
            geometry=cfg['training']
            if geometry['global_batch_size']%(width*geometry['micro_batch_size']):raise ValueError('Lane cannot preserve global batch')
            geometry.update(world_size=width,gradient_accumulation_steps=geometry['global_batch_size']//(width*geometry['micro_batch_size']),
                            fsdp='none' if width==1 else 'native_transformers_fsdp2')
            cfg['hardware']['gpu_count']=width;cfg['evaluation']['replicas']=width
            self.lanes.append((lane,cfg))
        write(self.output/'pipeline-layout.json',{'synthetic':backend.kind=='mock','lanes':[
            {'lane':i,'gpu_uuids':c['hardware']['gpu_uuids'],'world_size':c['training']['world_size'],
             'global_batch_size':c['training']['global_batch_size'],'base_port':b.port_base} for i,(b,c) in enumerate(self.lanes)],
            'layout_name':spec.get('layout_name','explicit'),
            'layout_hash':digest({'widths':widths,'gpu_uuids':ids,'micro_batch_size':config['training']['micro_batch_size'],'global_batch_size':config['training']['global_batch_size'],'base_port':spec['base_port'],'port_stride':spec['port_stride']}),
            'cpu_grading_workers':spec['cpu_grading_workers'],'assignment':'stable domain/learning-rate group modulo lane count'})

    def record(self,key):
        with self.lock:return copy.deepcopy(self.state.get(self.section,{}).get(key,{}))

    def put(self,key,phase,**values):
        with self.lock:
            entry=self.state.setdefault(self.section,{}).setdefault(key,{})
            entry.update(copy.deepcopy(values));self.state.setdefault('in_flight',{})[key]=phase
            write(self.state_file,self.state)
            event(self.output,'pipeline_progress',job=key,phase=phase)
            print('[pipeline] '+key+' '+phase,flush=True)

    def evaluation(self,key,label,value):
        with self.lock:
            self.state[self.section][key].setdefault('evaluations',{})[label]=value
            write(self.state_file,self.state)

    def fail(self,exc):
        with self.lock:
            if not self.errors:self.errors.append(exc)
        self.abort.set()
        for lane,_ in self.lanes:
            if hasattr(lane,'stop'):lane.stop()

    def submit(self,finish,key,label):
        def task():
            if self.abort.is_set():return
            try:
                value=finish();self.evaluation(key,label,value)
            except BaseException as exc:self.fail(exc);raise
        future=self.graders.submit(task)
        self.futures.append(future);self.by_job.setdefault(key,[]).append(future)

    def evaluate(self,lane,cfg,job,model,benchmark,folder,key,label,resume,tasks=None):
        cached=self.record(key).get('evaluations',{}).get(label)
        if cached:
            lane.verify_result(cached);return
        if self.abort.is_set():raise RuntimeError('Pipeline aborted')
        self.put(key,'generate:'+label)
        if self.backend.kind=='mock':
            self.submit(lambda:lane.evaluate(job,cfg,model,benchmark,folder,resume=resume),key,label)
        elif tasks is not None:
            from .nice_sandbox import prepare_tasks,finish_tasks
            ticket=prepare_tasks(lane,cfg,model,tasks,Path(folder)/'taco_dev')
            self.submit(lambda:finish_tasks(ticket),key,label)
        else:
            ticket=lane.prepare_evaluation(job,cfg,model,benchmark,folder,resume=resume)
            self.submit(lambda:lane.finish_evaluation(ticket),key,label)

    def wait_job(self,key):
        for future in self.by_job.get(key,[]):future.result()
        if self.errors:raise self.errors[0]

    def run(self,jobs,callback):
        def worker(index):
            lane,cfg=self.lanes[index]
            try:
                groups=[]
                assignments=[]
                for position,item in enumerate(jobs):
                    group=(item['domain'],item.get('learning_rate')) if isinstance(item,dict) else ('nice',position)
                    if group not in groups:groups.append(group)
                    if groups.index(group)%len(self.lanes)==index:assignments.append(position)
                for position in assignments:
                    if self.abort.is_set():return
                    callback(position,jobs[position],lane,copy.deepcopy(cfg),self)
            except BaseException as exc:self.fail(exc)
            finally:
                if hasattr(lane,'stop'):lane.stop()
        try:
            with ThreadPoolExecutor(max_workers=len(self.lanes)) as pool:
                futures=[pool.submit(worker,i) for i in range(len(self.lanes))]
                for f in as_completed(futures):f.result()
            for f in self.futures:
                try:f.result()
                except BaseException as exc:self.fail(exc)
        finally:
            self.graders.shutdown(wait=True,cancel_futures=self.abort.is_set())
        if self.errors:raise self.errors[0]
        with self.lock:
            self.state['in_flight']={};self.state['pending']=None;write(self.state_file,self.state)


def ordinary_jobs(value,backend,output,state,state_file,resume):
    def run(index,job,lane,cfg,pipe):
        if job.get('learning_rate') is not None:cfg['training']['learning_rate']=job['learning_rate']
        cfg['training']['epochs']=job.get('epochs',cfg['training']['epochs'])
        from self_curate.baselines.gip_sc.training_gate import enforce_plan_job_gate
        # Unified gate precedes reuse/retired receipts and every trainer call.
        enforce_plan_job_gate(job, plan=value, config=cfg, backend=lane,
                              branch_config=cfg)
        if sha(job['data'])!=job['data_sha256']:raise ValueError('Selected data changed')
        key=job['job_id'];folder=Path(output)/key;folder.mkdir(exist_ok=True)
        prior=pipe.record(key)
        uds_mode=bool(cfg['training'].get('uds'))
        if job['method']=='initial':
            expected=['initial/'+b for b in job['benchmarks']]
        elif uds_mode:
            # Token-budgeted runs stop off-epoch; node labels are resolved after
            # the actual progress checkpoints are known.
            expected=None
        else:
            expected=['epoch-'+str(e).zfill(2)+'/'+b for e in range(1,cfg['training']['epochs']+1) for b in job['benchmarks']]
        from .checkpoint_lifecycle import verify_retired,retire
        if uds_mode:
            if prior.get('evaluations'):
                prior_expected=list(prior['evaluations'])
                if verify_retired(folder,prior,lane,prior_expected):
                    marker=folder/'checkpoint-retirement.json'
                    pipe.put(key,'checkpoints_retired',retirement={'path':str(marker.resolve()),'sha256':sha(marker),'status':'retired'})
                    return
        elif verify_retired(folder,prior,lane,expected):
            marker=folder/'checkpoint-retirement.json'
            pipe.put(key,'checkpoints_retired',retirement={'path':str(marker.resolve()),'sha256':sha(marker),'status':'retired'})
            return
        if 'model' not in prior:
            pipe.put(key,'train')
            enforce_plan_job_gate(job, plan=value, config=cfg, backend=lane,
                                  branch_config=cfg)
            model=lane.initial(cfg) if job['method']=='initial' else lane.train(job,cfg,folder,resume=resume)
            pipe.put(key,'model_published',model=model)
        else:model=prior['model']
        if hasattr(lane,'verify_model'):lane.verify_model(model)
        if job['method']=='initial':
            stages=[('initial',model)]
        elif uds_mode:
            saved=model['epoch_checkpoints']
            if not saved:raise ValueError('UDS saved no progress checkpoint')
            stages=[(node['node'],node['model']) for node in saved]
            expected=[f"{node['node']}/{b}" for node in saved for b in job['benchmarks']]
        else:
            saved=model['epoch_checkpoints']
            if [r['epoch'] for r in saved]!=list(range(1,cfg['training']['epochs']+1)):raise ValueError('All epoch receipts required')
            stages=[('epoch-'+str(s['epoch']).zfill(2),s['model']) for s in saved if s['epoch'] in cfg['evaluation']['epochs']]
        for name,stage in stages:
            if hasattr(lane,'verify_model'):lane.verify_model(stage)
            stage_folder=folder/name;stage_folder.mkdir(exist_ok=True)
            for benchmark in job['benchmarks']:
                pipe.evaluate(lane,cfg,job,stage,benchmark,stage_folder,key,name+'/'+benchmark,resume)
        pipe.wait_job(key)
        if job['method']!='initial' and model.get('budget_status')=='insufficient':
            # The run ended at the epoch cap without reaching its token budget.
            # Keep checkpoints and record why; do not authorize deletion.
            pipe.put(key,'budget_incomplete',status='incomplete_budget',
                     shortfall_tokens=(model.get('uds') or {}).get('shortfall_tokens'),
                     spent_response_tokens=(model.get('uds') or {}).get('global_spent_response_tokens'))
        elif job['method']!='initial' and cfg['runtime'].get('checkpoint_cleanup',{}).get('enabled'):
            if hasattr(lane,'stop'):lane.stop()
            result=retire(folder,pipe.record(key),lane,expected,preserve_last=cfg['runtime']['checkpoint_cleanup'].get('preserve_last',False))
            pipe.put(key,'checkpoints_retired',retirement=result)
    from .initial_evaluation import verify_initial
    verify_initial(value,backend,output,state)
    jobs=[j for j in value['jobs'] if j.get('method')!='initial']
    event(output,'ordinary_phase',phase='trained_branches')
    Pipeline(backend,value['config'],output,state,state_file,'completed').run(jobs,run)


def nice_jobs(plan,base,backend,root,state,state_file,resume):
    from .epoch_checkpoints import progress_steps
    jobs=[(group,selection,lr) for group,selection in state['selections'].items() for lr in plan['learning_rates']]
    steps=progress_steps(1000,base['training']['global_batch_size'],base['training']['save_at_fractions'])
    def run(index,descriptor,lane,cfg,pipe):
        group,selection,lr=descriptor
        if sha(selection['data'])!=selection['data_sha256']:raise ValueError('Frozen NICE subset changed')
        key=group+'-lr'+format(lr,'.8g');cfg['training']['learning_rate']=lr
        job={**selection,'job_id':'nice-'+key,'domain':'coding','method':group,'benchmarks':plan['nice']['evaluation']['benchmarks']}
        folder=Path(root)/'branches'/key;folder.mkdir(parents=True,exist_ok=True)
        prior=pipe.record(key)
        expected=['progress-'+str(i)+'/'+b for i in range(1,len(steps)+1) for b in ['taco_dev']+job['benchmarks']]
        from .checkpoint_lifecycle import verify_retired,retire
        if verify_retired(folder,prior,lane,expected):
            marker=folder/'checkpoint-retirement.json'
            pipe.put(key,'checkpoints_retired',retirement={'path':str(marker.resolve()),'sha256':sha(marker),'status':'retired'})
            return
        pipe.put(key,'train',group=group,learning_rate=lr)
        if 'model' not in prior:
            branch_resume=resume
            if plan['main'].get('experiment')=='exp003_llama_old_coding_nice_control':
                branch_resume=resume and (folder/'training/job.json').is_file()
                if resume and not branch_resume and any((folder/'training').glob('checkpoint-*')):
                    raise ValueError('NICE checkpoints without matching native job identity')
            model=lane.train(job,cfg,folder,resume=branch_resume);pipe.put(key,'model_published',model=model)
        else:model=prior['model']
        stages=model['epoch_checkpoints']
        if [v['global_step'] for v in stages]!=steps:raise ValueError('Wrong NICE progress checkpoints')
        for i,stage in enumerate(stages,1):
            name='progress-'+str(i);model=stage['model']
            if hasattr(lane,'verify_model'):lane.verify_model(model)
            stage_folder=folder/name;stage_folder.mkdir(exist_ok=True)
            for benchmark in ['taco_dev']+job['benchmarks']:
                pipe.evaluate(lane,cfg,job,model,benchmark,stage_folder,key,name+'/'+benchmark,resume,
                    tasks=plan['tasks'] if benchmark=='taco_dev' else None)
        pipe.wait_job(key)
        if cfg['runtime'].get('checkpoint_cleanup',{}).get('enabled') and not cfg['runtime']['checkpoint_cleanup'].get('defer_to_control_complete'):
            if hasattr(lane,'stop'):lane.stop()
            result=retire(folder,pipe.record(key),lane,expected,preserve_last=cfg['runtime']['checkpoint_cleanup'].get('preserve_last',False))
            pipe.put(key,'checkpoints_retired',retirement=result)
    Pipeline(backend,base,root,state,state_file,'branches').run(jobs,run)
