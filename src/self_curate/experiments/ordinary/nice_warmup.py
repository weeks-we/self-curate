"""Auxiliary warmup; target branch base remains unchanged, last checkpoint scores only."""
import copy,random,math
from pathlib import Path
from .common import rows,jsonl,read,write,sha,digest


def prepare_reference(plan,backend,output,*,resume):
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(plan['main']);warm=plan['nice']['warmup']
    values=list(rows(plan['candidates']));random.Random(plan['nice']['seed']).shuffle(values)
    count=math.floor(len(values)*warm['candidate_fraction'])
    if count<1:raise ValueError('Empty NICE warmup pool')
    data=root/'data.jsonl'
    if data.exists():
        if list(rows(data))!=values[:count]:raise ValueError('Warmup subset changed')
    else:jsonl(data,values[:count])
    cfg['training'].update(epochs=warm['epochs'],world_size=8,micro_batch_size=1,
        gradient_accumulation_steps=4,global_batch_size=32,learning_rate=warm['learning_rate'],
        save_strategy='epoch',save_total_limit=1,retain_last_epoch_only=True,fsdp='native_transformers_fsdp2')
    cfg['training'].pop('save_at_fractions',None)
    job={'job_id':'nice-auxiliary-warmup','data':str(data.resolve()),'data_sha256':sha(data),'count':count}
    config_hash=digest(cfg)
    file=root/'reference.json'
    if file.exists():
        saved=read(file)
        if saved['job_hash']!=digest(job) or saved.get('config_hash')!=config_hash:raise ValueError('Warmup identity changed')
        if backend.kind=='real':
            backend.verify_model(saved['scoring_reference'])
            from .nice_optimizer import verify
            verify(saved['scoring_optimizer'],saved['scoring_reference']['identity'],data_sha256=sha(data),config_hash=config_hash)
        return {**{k:saved[k] for k in ('scoring_reference','scoring_optimizer')},'warmup_data_sha256':sha(data),'warmup_config_hash':config_hash}
    warmup_resume=resume
    if plan['main'].get('experiment')=='exp003_llama_old_coding_nice_control':
        warmup_resume=resume and (root/'training/job.json').is_file()
        if resume and not warmup_resume and any((root/'training').glob('checkpoint-*')):
            raise ValueError('Warmup checkpoints without matching native job identity')
    model=backend.train(job,cfg,root,resume=warmup_resume)
    if backend.kind=='mock':optimizer={'synthetic':True}
    else:
        checkpoint=Path(model['base_path'])
        options=[checkpoint/'optimizer.bin',checkpoint/'optimizer.pt']
        optimizer_path=next((p for p in options if p.is_file()),None)
        if optimizer_path is None:raise ValueError('Full native warmup Adam state missing')
        from .nice_optimizer import create
        optimizer=create(str(optimizer_path.resolve()),model['identity'],sha(data),config_hash)
    saved={'config_hash':config_hash,'job_hash':digest(job),'scoring_reference':model,'scoring_optimizer':optimizer,
        'candidate_count':count,'epochs':warm['epochs'],'scoring_checkpoints':1,
        'target_base_unchanged':True,'synthetic':backend.kind=='mock'}
    write(file,saved)
    return {**{k:saved[k] for k in ('scoring_reference','scoring_optimizer')},'warmup_data_sha256':sha(data),'warmup_config_hash':config_hash}
