"""HF Trainer + Accelerate full-parameter FSDP2, assistant payload/EOS supervision, native checkpoint resume."""
import os
from pathlib import Path
import time
from self_curate.experiments.ordinary.common import digest, read, rows, write, sha, event, run_id


def project_training_rows(source, destination, columns=("id", "messages")):
    """Project only training columns before a Dataset/Arrow build.

    Raw rows stay at the source path; large integers/nonfinite metadata never
    enter Arrow.  This is intentionally explicit and versioned by the caller.
    """
    import json
    from self_curate.experiments.ordinary.common import rows
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary=destination.with_name(destination.name+'.'+run_id()+'.tmp')
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            for row in rows(source):
                stream.write(json.dumps({k: row[k] for k in columns if k in row},
                                        ensure_ascii=False) + "\n")
        os.replace(temporary,destination)
    finally:
        if temporary.exists():temporary.unlink()
    return destination


def last_assistant_mask(messages, spans, length):
    """Keep only the final assistant payload tokens; history/user/pad stay unsupervised."""
    indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not indices:
        raise ValueError("empty_supervision")
    span = spans[indices[-1]]
    mask = [False] * length
    start = span.start if hasattr(span, "start") else span[0]
    end = span.end if hasattr(span, "end") else span[1]
    mask[start:end] = [True] * (end - start)
    return mask


def encode_example(record, tokenizer, max_length, *, last_assistant_only=False):
    messages = record['messages']
    if len(messages) < 2 or messages[-1].get('role') != 'assistant':
        raise ValueError('Expected a trailing assistant answer')
    from self_curate.preparation.ordinary_tokenization import renderer
    from self_curate.contracts.parsing import message
    encoded, rendered, offsets, payloads = renderer(tokenizer).align(
        tuple(message(m) for m in messages))
    full=list(encoded.input_ids)
    if max_length is None or len(full) > max_length:
        raise ValueError('over_length')
    labels=[token if mask else -100 for token,mask in zip(full,encoded.assistant_mask)]
    if last_assistant_only:
        labels=[token if keep else -100 for token,keep in zip(full,last_assistant_mask(messages, encoded.message_spans, len(full)))]
    if not any(x!=-100 for x in labels):
        raise ValueError('empty_supervision')
    from self_curate.training.supervision import assistant_eos_index
    end_index = assistant_eos_index(tokenizer, full, rendered, offsets, payloads[-1][1])
    labels[end_index] = full[end_index]
    return {'input_ids':full,'attention_mask':[1]*len(full),'labels':labels}


def validate_batch_geometry(cfg, world):
    if cfg.get('uds'):
        selected = int(cfg['uds'].get('selected_per_microbatch') or 0)
        effective = selected * cfg['gradient_accumulation_steps'] * world
        if selected < 1 or effective != cfg['global_batch_size']:
            raise ValueError('UDS selected × accumulation × world != global batch')
        if int(cfg['micro_batch_size']) < selected:
            raise ValueError('UDS candidate batch must be >= selected rows')
    else:
        effective = cfg['micro_batch_size'] * cfg['gradient_accumulation_steps'] * world
        if effective != cfg['global_batch_size']:
            raise ValueError('micro × accumulation × world != global batch')
    return effective


def checkpoint_save_due(step, planned_steps, recovery_interval=None):
    """Combine progress and periodic recovery saves in ONE Trainer callback."""
    return step in planned_steps or bool(recovery_interval and step > 0 and step % int(recovery_interval) == 0)


def train(job, *, resume=False):
    import torch
    from datasets import load_dataset
    from accelerate import PartialState
    from transformers import (AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText,
                              Trainer, TrainingArguments, TrainerCallback, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from self_curate.training.recovery import lease
    job = read(job) if not isinstance(job, dict) else job
    if job.get('execution') != 'server' or not job.get('approved'):
        raise ValueError('Formal training requires approved parameters and execution=server')
    from self_curate.training.supervision import training_config
    job = {**job, 'training': training_config(job['training'])}
    world=job['training'].get('world_size',8)
    if job['training'].get('parameterization')=='lora' and world!=1:
        raise ValueError('The engineering LoRA profile is serial micro1/world1; do not claim FSDP LoRA support')
    if world not in (1,2,4,8) or not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE','1')) != world:
        raise ValueError('Use torchrun with the explicitly authorized one/two/four/eight-GPU group; no CPU fallback')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible) != world or visible != job['gpu_uuids'] or not all(x.startswith('GPU-') for x in visible):
        raise ValueError('GPU UUID authorization mismatch')
    cfg, output = job['training'], Path(job['output'])
    if job['loader']=='AutoModelForImageTextToText' and cfg.get('require_optimized_linear_kernels',True):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from causal_conv1d import causal_conv1d_fn
        if not callable(chunk_gated_delta_rule) or not callable(causal_conv1d_fn):
            raise ValueError('Optimized Qwen3.5 linear-attention kernels are unavailable')
    if sha(job['data']) != job['data_sha256']:
        raise ValueError('Selected training data changed')
    data_path = job['data']
    validate_batch_geometry(cfg, world)
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get('RANK','0'))
    # Rank zero owns publication; HF/Accelerate owns distributed barriers/state.
    identity = {k:v for k,v in job.items() if k != 'output'}
    if rank == 0:
        if (output/'job.json').exists() and read(output/'job.json') != identity:
            raise ValueError('Resume model/data/config identity mismatch')
        write(output/'job.json',identity)
    state=PartialState()
    if cfg.get('project_training_columns'):
        # One writer; all ranks wait before Dataset/Arrow reads the publication.
        data_path=str(output/'projected-training-input.jsonl')
        if state.is_main_process:project_training_rows(job['data'],data_path)
    if resume and rank==0:
        from self_curate.experiments.ordinary.epoch_checkpoints import resumable_checkpoint
        resumable_checkpoint(output,world_size=world)
    state.wait_for_everyone()
    checkpoint = get_last_checkpoint(str(output)) if resume else None
    if resume and checkpoint is None:
        raise ValueError('No HF training checkpoint to resume; never silently restart')
    if not resume and any(output.glob('checkpoint-*')):
        raise ValueError('Existing checkpoints require --resume')
    set_seed(job['seed'])
    tokenizer = AutoTokenizer.from_pretrained(job['model_path'],local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = 'right'
    # Memory-mapped Arrow cache: do not materialize a million-tokenized-record
    # Python list on EACH of eight ranks. Rank zero prepares once, others reuse.
    state=PartialState()
    from self_curate.preparation.ordinary_tokenization import renderer
    cache_identity = {'supervision_policy': cfg['supervision_policy'],
        'data_sha256': job['data_sha256'], 'max_length': cfg['max_length'],
        'tokenizer': renderer(tokenizer).identity.to_dict()}
    cache=output/'tokenized'/digest(cache_identity);cache.mkdir(parents=True,exist_ok=True)
    with state.main_process_first():
        receipt=cache/'identity.json'
        if receipt.exists() and read(receipt)!=cache_identity:
            raise ValueError('Tokenization cache identity changed')
        write(receipt,cache_identity)
    def encode(record):
        value=encode_example(record,tokenizer,cfg['max_length'],
            last_assistant_only=cfg.get('supervision_policy')=='last_assistant_only_v1')
        item={**value,'length':len(value['input_ids']),
                'supervised_tokens':sum(x!=-100 for x in value['labels'])}
        if cfg.get('uds'):
            # The online selector must report exact IDs; pass the pool ID with the
            # sample so the collator can carry it to training_step.
            item['sample_id']=record['id']
        return item
    with state.main_process_first():
        raw=load_dataset('json',data_files=data_path,split='train',cache_dir=str(cache/'raw'))
        encoded=raw.map(encode,remove_columns=raw.column_names,
             cache_file_name=str((cache/'encoded.arrow').resolve()),
             num_proc=cfg['dataloader_num_workers'],load_from_cache_file=True,
             desc='Encode frozen ordinary subset')
    from self_curate.training.ordinary_model import build
    model,targets=build(job)
    if rank==0:write(output/'trainable-parameters.json',{'names':targets,'count':len(targets),
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    if cfg['gradient_checkpointing']:
        model.enable_input_require_grads()
    class Collator:
        def __call__(self, batch):
            size=max(len(v['input_ids']) for v in batch)
            multiple=cfg.get('pad_to_multiple_of',8)
            size=((size+multiple-1)//multiple)*multiple
            value={key:torch.tensor([v[key]+[(-100 if key=='labels' else tokenizer.pad_token_id if key=='input_ids' else 0)]*(size-len(v[key]))
                                      for v in batch],dtype=torch.long) for key in ('input_ids','attention_mask','labels')}
            if cfg.get('uds'):
                value['sample_ids']=[v['sample_id'] for v in batch]
            return value
    supervised=sum(encoded['supervised_tokens'])
    previous=read(Path(checkpoint)/'training-cost.json') if checkpoint else {}
    if checkpoint and not previous:
        raise ValueError('Resume requires checkpoint accounting receipt')
    # Device counters are reduced only at publication: no per-microbatch .item() sync.
    counts=torch.zeros(4,dtype=torch.int64,device=state.device)
    session_id=os.environ.get('SELF_CURATE_SESSION_ID') or run_id()
    receipt_base={k:int(previous.get(k,0)) for k in
                  ('sample_exposures','input_tokens','supervised_tokens','micro_batches')}
    previous_elapsed=float(previous.get('train_wall_seconds',0))
    from self_curate.experiments.ordinary.epoch_checkpoints import progress_steps
    planned_steps=progress_steps(len(encoded),cfg['global_batch_size'],cfg.get('save_at_fractions',[]))
    class AccountedTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            if cfg.get('loss_reduction')!='sample_mean':
                return super().compute_loss(model,inputs,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch)
            import torch.nn.functional as F
            labels=inputs['labels']
            outputs=model(**{k:v for k,v in inputs.items() if k!='labels'})
            shifted=labels[:,1:]
            losses=F.cross_entropy(outputs.logits[:,:-1].float().reshape(-1,outputs.logits.shape[-1]),
                                   shifted.reshape(-1),ignore_index=-100,reduction='none').reshape_as(shifted)
            valid=(shifted!=-100).sum(-1)
            if (valid==0).any():raise ValueError('Empty sample supervision')
            loss=(losses.sum(-1)/valid).mean()
            return (loss,outputs) if return_outputs else loss

        def training_step(self, model, inputs, *args, **kwargs):
            # The first label cannot be predicted by causal shift; count loss targets.
            loss=super().training_step(model,inputs,*args,**kwargs)
            counts[0]+=inputs['input_ids'].shape[0]
            counts[1]+=inputs['attention_mask'].sum().to(counts.device)
            counts[2]+=(inputs['labels'][...,1:]!=-100).sum().to(counts.device)
            counts[3]+=1
            return loss
    class Logging(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            if cfg.get('recovery_save_steps'):
                control.should_save=True
            return control
        def on_train_begin(self,args,state,control,**kwargs):
            if state.is_world_process_zero:
                optimizer=kwargs.get('optimizer')
                if optimizer is None or not optimizer.param_groups:
                    raise ValueError('Training recipe requires actual nonempty optimizer groups')
                groups=[
                    {'weight_decay':g.get('weight_decay'),'lr':g.get('lr'),
                     'parameters':sum(p.numel() for p in g['params']),
                     'parameter_dtypes':sorted({str(p.dtype) for p in g['params']})}
                    for g in optimizer.param_groups]
                write(output/'training-recipe.json',{'global_batch_size':cfg['global_batch_size'],
                    'world_size':world,'micro_batch_size':cfg['micro_batch_size'],
                    'gradient_accumulation_steps':cfg['gradient_accumulation_steps'],
                    'total_optimizer_steps':state.max_steps,'warmup_ratio':cfg['warmup_ratio'],
                    'resolved_warmup_steps':args.get_warmup_steps(state.max_steps),
                    'weight_decay':cfg['weight_decay'],'optimizer_groups':groups,
                    'resume_checkpoint':checkpoint,'supervision_policy':cfg.get('supervision_policy')})
            return control

        def on_step_end(self,args,state,control,**kwargs):
            if checkpoint_save_due(state.global_step,planned_steps,cfg.get('recovery_save_steps')):
                control.should_save=True
            return control

        def on_save(self,args,state,control,**kwargs):
            totals=counts.clone()
            if torch.distributed.is_initialized():torch.distributed.all_reduce(totals,op=torch.distributed.ReduceOp.SUM)
            elapsed=torch.tensor(time.monotonic()-started,device=counts.device,dtype=torch.float64)
            if torch.distributed.is_initialized():torch.distributed.all_reduce(elapsed,op=torch.distributed.ReduceOp.MAX)
            if state.is_world_process_zero:
                values={k:receipt_base[k]+int(v) for k,v in zip(receipt_base,totals.tolist())}
                value={**values,'schema':'checkpoint-training-cost-v1','synthetic':False,
                    'session_id':session_id,'epoch':state.epoch,'global_step':state.global_step,
                    'unique_examples':len(encoded),'train_wall_seconds':previous_elapsed+elapsed.item(),
                    'gpu_count':world,'gpu_hours':world*(previous_elapsed+elapsed.item())/3600,
                    'native_input_tokens_seen':state.num_input_tokens_seen,
                    'counting':'successful consumed training microbatches across all ranks; includes sampler repeats',
                    'wall_scope':'trainer.train plus native epoch checkpoint IO; excludes model/tokenizer startup',
                    'replayed_or_lost_work_before_resume_not_in_checkpoint':bool(checkpoint),
                    'monetary_cost':None,'resume_checkpoint':checkpoint}
                write(output/f'checkpoint-{state.global_step}'/'training-cost.json',value)
                event(output,'checkpoint_cost',**value)
            if torch.distributed.is_initialized():torch.distributed.barrier()

        def on_log(self,args,state,control,logs=None,**kwargs):
            event(output/'ranks'/str(rank),'consumed_work',session_id=session_id,step=state.global_step,
                  rank_session_counts=dict(zip(receipt_base,counts.tolist())),
                  elapsed_seconds=time.monotonic()-started,resume_checkpoint=checkpoint)
            event(output/'ranks'/str(rank),'gpu_log',step=state.global_step,
                  allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                  peak_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started)
            if state.is_world_process_zero:
                event(output,'train_log',step=state.global_step,epoch=state.epoch,metrics=logs or {},
                      gpu_peak_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started)
    args=TrainingArguments(output_dir=str(output),num_train_epochs=cfg['epochs'],learning_rate=cfg['learning_rate'],
         per_device_train_batch_size=cfg['micro_batch_size'],gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
         bf16=True,gradient_checkpointing=cfg['gradient_checkpointing'] if world==1 else False,lr_scheduler_type=cfg.get('lr_scheduler_type','linear'),
         adam_beta1=cfg.get('adam_beta1',.9),adam_beta2=cfg.get('adam_beta2',.999),adam_epsilon=cfg.get('adam_epsilon',1e-8),
         max_grad_norm=cfg.get('max_grad_norm',1.0),
         fsdp=world>1,fsdp_config={'version':2,'reshard_after_forward':cfg.get('fsdp_reshard_after_forward',False),
              'auto_wrap_policy':'TRANSFORMER_BASED_WRAP','state_dict_type':'FULL_STATE_DICT',
              'cpu_ram_efficient_loading':False,'activation_checkpointing':cfg['gradient_checkpointing']} if world>1 else None,
         save_strategy=cfg['save_strategy'],save_total_limit=cfg['save_total_limit'],save_only_model=False,
         optim=cfg.get('optimizer','adamw_torch_fused'),dataloader_pin_memory=True,
         dataloader_persistent_workers=cfg['dataloader_num_workers']>0,
         logging_steps=cfg['logging_steps'],report_to='none',seed=job['seed'],data_seed=job['seed'],
         warmup_steps=cfg['warmup_ratio'],weight_decay=cfg['weight_decay'],dataloader_drop_last=False,
         train_sampling_strategy='group_by_length',include_num_input_tokens_seen='non_padding',
         length_column_name='length',
         dataloader_num_workers=cfg['dataloader_num_workers'],
         dataloader_prefetch_factor=cfg.get('dataloader_prefetch_factor',2) if cfg['dataloader_num_workers'] else None,
         remove_unused_columns=False)
    started=time.monotonic()
    trainer_class=AccountedTrainer
    trainer_extra={}
    uds_cfg=cfg.get('uds')
    if uds_cfg:
        # Optional online track: only active when the job's training block carries
        # `uds`.  Candidate forward is no-grad; only selected rows update.
        from self_curate.baselines.uds.trainer import make_uds_trainer
        from self_curate.baselines.uds.trainer_adapter import UDSSelector

        vocab=uds_cfg.get('vocab_size') or getattr(model.config,'vocab_size',None) or getattr(getattr(model.config,'text_config',None),'vocab_size',None)
        if not vocab:raise ValueError('UDS needs the real text vocab size; model.config exposes none')
        k_selected=int(uds_cfg.get('selected_per_microbatch') or 1)
        world_size=int(cfg.get('world_size',1));accumulation=int(cfg['gradient_accumulation_steps'])
        from self_curate.baselines.uds.trainer import planned_update_batch
        expected_update=planned_update_batch(world_size,k_selected,accumulation)
        if expected_update!=int(cfg['global_batch_size']):
            raise ValueError('UDS update batch mismatch: world_size*selected_per_microbatch*accumulation != global_batch_size')
        selector=UDSSelector(max_seq_len=cfg['max_length'],vocab_size=int(vocab),
             queue_size=int(uds_cfg.get('queue_size',1024)),
             projection_dim1=int(uds_cfg.get('projection_dim1',128)),
             projection_dim2=int(uds_cfg.get('projection_dim2',8)),
             alpha=float(uds_cfg['alpha']),
             k_base=k_selected,
             start_sampling_step=int(uds_cfg.get('start_sampling_step',0)),
             seed=int(job['seed']))
        def uds_account(small):
            counts[0]+=small['input_ids'].shape[0]
            counts[1]+=small['attention_mask'].sum().to(counts.device)
            counts[2]+=(small['labels'][...,1:]!=-100).sum().to(counts.device)
            counts[3]+=1
        trainer_class=make_uds_trainer(AccountedTrainer)
        trainer_extra={'uds_selector':selector,'uds_start_step':int(uds_cfg.get('start_sampling_step',0)),'uds_account':uds_account,'uds_token_budget':uds_cfg.get('response_token_budget'),'uds_save_fractions':(uds_cfg.get('save_at_token_fractions') or ()) if uds_cfg.get('response_token_budget') else ()}
        if rank==0:write(output/'uds-config.json',{'identity':selector.identity(),'k_base':selector.k_base,
            'candidate_batch':int(cfg['micro_batch_size']),'selected_per_microbatch':k_selected,
            'gradient_accumulation_steps':accumulation,'world_size':world_size,
            'planned_update_batch':expected_update,'configured_global_batch_size':int(cfg['global_batch_size']),
            'tail_policy':'select min(k, batch) and record tail','candidate_batch_is_not_update_batch':True})
    trainer=trainer_class(model=model,args=args,train_dataset=encoded,data_collator=Collator(),callbacks=[Logging()],**trainer_extra)
    if cfg.get('loss_reduction')=='sample_mean':trainer.model_accepts_loss_kwargs=False
    event(output/'ranks'/str(rank),'train_session_start',session_id=session_id,resume_checkpoint=checkpoint)
    try:
        result=trainer.train(resume_from_checkpoint=checkpoint)
    finally:
        event(output/'ranks'/str(rank),'train_session_exit',session_id=session_id,
              rank_session_counts=dict(zip(receipt_base,counts.tolist())),elapsed_seconds=time.monotonic()-started)

    trainer.save_state()
    if rank == 0:
        from self_curate.experiments.ordinary.epoch_checkpoints import collect
        from self_curate.experiments.ordinary.epoch_checkpoints import collect_progress
        if cfg.get('uds'):
            # Token-budgeted runs stop off-epoch; evaluate progress nodes.
            from self_curate.baselines.uds.checkpoints import collect_dynamic
            checkpoints=collect_dynamic(output, world_size=int(cfg.get('world_size',1)))
        elif cfg.get('recovery_save_steps'):
            from self_curate.experiments.ordinary.epoch_checkpoints import collect_with_recovery
            checkpoints=collect_with_recovery(output,int(cfg['epochs']))
        elif cfg.get('retain_last_epoch_only'):
            from self_curate.experiments.ordinary.epoch_checkpoints import collect_last
            checkpoints=collect_last(output,int(cfg['epochs']))
        else:checkpoints=collect_progress(output,planned_steps) if planned_steps else collect(output,int(cfg['epochs']))
        for item in checkpoints:tokenizer.save_pretrained(item['path'])
        completion={'epochs':cfg['epochs'],'epoch_checkpoints':checkpoints,'job_hash':digest(identity),'examples':len(encoded),
              'supervision_policy':cfg['supervision_policy'],'tokenization_cache_identity':cache_identity,
              'supervised_tokens_per_epoch':supervised,'input_tokens_per_epoch':sum(encoded['length']),
              'elapsed_seconds':time.monotonic()-started,'metrics':result.metrics,'adapter':checkpoints[-1]['path'],
              'parameterization':cfg.get('parameterization','full'),
              'lora':dict(cfg.get('lora') or {}) if cfg.get('parameterization')=='lora' else None,
              'resume_checkpoint':checkpoint,'global_batch_size':effective}
        if cfg.get('uds') and (output/'uds-summary.json').exists():
            summary=read(output/'uds-summary.json')
            completion['uds']=summary
            if summary.get('status')=='incomplete_budget':
                completion['status']='incomplete_budget'
        write(output/'complete.json',completion)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    train(args.job,resume=args.resume)


if __name__ == '__main__':
    main()
