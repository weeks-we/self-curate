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
    from self_curate.training.supervision import (
        LAST_ASSISTANT_POLICY, SUPERVISION_POLICY, build_expected_example,
    )
    messages = record['messages']
    policy = LAST_ASSISTANT_POLICY if last_assistant_only else SUPERVISION_POLICY
    expected = build_expected_example(tokenizer, messages, max_length, policy)
    return {'input_ids': expected['input_ids'],
            'attention_mask': expected['attention_mask'],
            'labels': expected['labels']}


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


class _PairedRows:
    """Sequential rank pairs with an inert final slot for an odd manifest."""
    def __init__(self, rows, pad_id):
        self.rows, self.pad_id = rows, pad_id
        lengths = list(rows["supervised_tokens"])
        self.totals = [sum(lengths[i:i+32]) for i in range(0, len(lengths), 32)]
        if not lengths or min(lengths) < 1:
            raise ValueError("LoRA needs supervised tokens on every row")

    def __len__(self):
        return len(self.rows) + len(self.rows) % 2

    def __getitem__(self, index):
        if index == len(self.rows):
            row = dict(input_ids=[self.pad_id]*2, attention_mask=[1,1], labels=[-100,-100])
        else:
            row = self.rows[index]
        return dict(row, manifest_index=index, group_tokens=self.totals[index//32])


class UDSCandidateSampler:
    """Deterministic per-pass candidate-group sampler for global-count UDS.

    Every pass covers all frozen IDs exactly once across ranks.  Candidate
    groups are kept intact (a short tail is padded only with inert sentinel
    index ``N``, never with another research ID).  Ranks with fewer groups
    receive full sentinel groups so DDP runs the same microbatch count; the
    trainer turns sentinels into zero-loss steps and records them as padding.
    """

    def __init__(self, size, *, world_size, rank, candidate_batch):
        self.size = int(size)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.candidate_batch = int(candidate_batch)
        self.epoch = 0
        if self.size < 1 or self.world_size < 1 or self.candidate_batch < 1:
            raise ValueError("Invalid UDS sampler geometry")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("UDS sampler rank outside world_size")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        from self_curate.baselines.uds.budget import candidate_shards, rank_work_plan
        pool_ids = [str(i) for i in range(self.size)]
        shards = candidate_shards(pool_ids, world_size=self.world_size,
                                  candidate_batch=self.candidate_batch,
                                  passes=max(1, self.epoch + 1))
        work = rank_work_plan(shards, pass_index=self.epoch + 1)["ranks"][self.rank]
        sentinel = self.size
        rows = []
        for group in work:
            if group["sentinel"]:
                ids = [sentinel] * self.candidate_batch
            else:
                ids = [int(x) for x in group["ids"]]
                ids = ids + [sentinel] * (self.candidate_batch - len(ids))
            rows.extend(ids)
        return iter(rows)

    def __len__(self):
        from self_curate.baselines.uds.budget import candidate_shards, rank_work_plan
        pool_ids = [str(i) for i in range(self.size)]
        shards = candidate_shards(pool_ids, world_size=self.world_size,
                                  candidate_batch=self.candidate_batch,
                                  passes=max(1, self.epoch + 1))
        return (rank_work_plan(shards, pass_index=self.epoch + 1)["max_groups"]
                * self.candidate_batch)


class _UDSRows:
    """Dataset wrapper providing an inert sentinel row at index N."""

    def __init__(self, rows, *, pad_id):
        self.rows = rows
        self.pad_id = int(pad_id)
        self.size = len(rows)

    def __len__(self):
        return self.size + 1

    def __getitem__(self, index):
        index = int(index)
        if index == self.size:
            return {"input_ids": [self.pad_id], "attention_mask": [0],
                    "labels": [-100], "length": 1, "supervised_tokens": 0,
                    "manifest_index": self.size, "sample_id": None}
        if not 0 <= index < self.size:
            raise IndexError(index)
        return self.rows[index]


def train(job, *, resume=False):
    import torch
    from datasets import load_dataset
    from accelerate import PartialState
    from transformers import (AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText,
                              Trainer, TrainingArguments, TrainerCallback, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from self_curate.training.recovery import lease
    job = read(job) if not isinstance(job, dict) else job
    from self_curate.baselines.selection_artifact import job_declares_gip, verify_training_job
    if job_declares_gip(job):
        from self_curate.baselines.gip_sc.training_gate import verify_gip_training_job_standalone
        verify_gip_training_job_standalone(job)
    elif job.get('selection_artifact'):
        verify_training_job(job)
    if job.get('execution') != 'server' or not job.get('approved'):
        raise ValueError('Formal training requires approved parameters and execution=server')
    from self_curate.training.supervision import training_config
    job = {**job, 'training': training_config(job['training'])}
    world=job['training'].get('world_size',8)
    paired = job['training'].get('dual4090_ddp') is True
    if paired:
        t = job['training']
        if (world, t.get('parameterization'), t.get('micro_batch_size'),
                t.get('gradient_accumulation_steps'), t.get('global_batch_size')) != (
                2, 'lora', 1, 16, 32) or t.get('uds') or t.get('loss_reduction') == 'sample_mean':
            raise ValueError('Dual4090 DDP requires token-mean LoRA 2x1x16')
    if job['training'].get('parameterization')=='lora' and world!=1 and not paired:
        raise ValueError('The engineering LoRA profile is serial micro1/world1; do not claim FSDP LoRA support')
    if world not in (1,2,4,8) or not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE','1')) != world:
        raise ValueError('Use torchrun with the explicitly authorized one/two/four/eight-GPU group; no CPU fallback')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible) != world or visible != job['gpu_uuids'] or not all(x.startswith('GPU-') for x in visible):
        raise ValueError('GPU UUID authorization mismatch')
    if world == 1 and job['training'].get('parameterization') == 'lora':
        from self_curate.experiments.ordinary.gpu_ownership import adaptive, limit_torch
        if adaptive(visible[0]):
            limit_torch(torch)
    cfg, output = job['training'], Path(job['output'])
    # Construct the real library arguments before dataset/tokenizer/weight work.
    # Logging defaults live in the invocation adapter, never in frozen job data.
    from self_curate.training.native_arguments import trainer_arguments
    args = TrainingArguments(**trainer_arguments(job))
    if job['loader']=='AutoModelForImageTextToText' and cfg.get('require_optimized_linear_kernels',True):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from causal_conv1d import causal_conv1d_fn
        if not callable(chunk_gated_delta_rule) or not callable(causal_conv1d_fn):
            raise ValueError('Optimized Qwen3.5 linear-attention kernels are unavailable')
    if sha(job['data']) != job['data_sha256']:
        raise ValueError('Selected training data changed')
    data_path = job['data']
    data_rows = rows(data_path)
    manifest_order = [row.get('id') for row in data_rows]
    if not data_rows or any(not isinstance(item, str) or not item for item in manifest_order):
        raise ValueError('Selected training data lacks explicit IDs')
    if len(set(manifest_order)) != len(manifest_order):
        raise ValueError('Selected training data repeats IDs')
    effective = validate_batch_geometry(cfg, world)
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get('RANK','0'))
    # Rank zero owns publication; HF/Accelerate owns distributed barriers/state.
    identity = {k:v for k,v in job.items() if k != 'output'}
    if rank == 0:
        current_path = output/'job.json'
        if current_path.exists():
            existing = read(current_path)
            def _science(value):
                return {k:v for k,v in value.items() if k not in ('output','gpu_uuids','device_history')}
            if _science(existing) != _science(identity):
                raise ValueError('Resume model/data/config identity mismatch')
            history = list(existing.get('device_history') or [])
            if existing.get('gpu_uuids') != identity.get('gpu_uuids'):
                history.append({'previous_gpu_uuids': existing.get('gpu_uuids'),
                                'new_gpu_uuids': identity.get('gpu_uuids')})
            identity = {**identity, 'device_history': history}
        else:
            identity = {**identity, 'device_history': []}
        from self_curate.training.native_arguments import bind_manifest_sampler
        bind_manifest_sampler(output,manifest_order,resume=resume,
                              parameterization=cfg.get('parameterization','full'))
        write(current_path,identity)
    state=PartialState()
    if paired:
        if state.num_processes != 2 or state.local_process_index != rank or torch.cuda.current_device() != rank:
            raise ValueError("DDP rank/device mapping mismatch")
        print(f"[LoRA DDP] rank={rank} GPU={visible[rank]} micro=1 accumulation=16 global=32", flush=True)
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
    def encode(record, index):
        value=encode_example(record,tokenizer,cfg['max_length'],
            last_assistant_only=cfg.get('supervision_policy')=='last_assistant_only_v1')
        item={**value,'length':len(value['input_ids']),
                'supervised_tokens':sum(x!=-100 for x in value['labels']),
                'manifest_index':int(index)}
        if paired and item['labels'][0] != -100:
            raise ValueError('LoRA global normalization requires a masked first token')
        if cfg.get('uds'):
            # The online selector must report exact IDs; pass the pool ID with the
            # sample so the collator can carry it to training_step.
            item['sample_id']=record['id']
        return item
    with state.main_process_first():
        raw=load_dataset('json',data_files=data_path,split='train',cache_dir=str(cache/'raw'))
        encoded=raw.map(encode,remove_columns=raw.column_names,with_indices=True,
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
            if paired:
                value.update(manifest_index=batch[0]['manifest_index'],
                             group_tokens=batch[0]['group_tokens'])
            else:
                value['manifest_index']=[int(v['manifest_index']) for v in batch]
            return value
    supervised=sum(encoded['supervised_tokens'])
    previous=read(Path(checkpoint)/'training-cost.json') if checkpoint else {}
    if checkpoint and not previous:
        raise ValueError('Resume requires checkpoint accounting receipt')
    # Device counters are reduced only at publication: no per-microbatch .item() sync.
    counts=torch.zeros(4,dtype=torch.int64,device=state.device)
    session_id=os.environ.get('SELF_CURATE_SESSION_ID') or run_id()
    access_by_epoch={}
    micro_events={'count':int(previous.get('micro_batches',0))}
    def record_microbatch_progress(trainer, rank_value):
        micro_events['count']+=1
        event(output/'ranks'/str(rank_value),'train_microbatch_progress',
              micro_step=micro_events['count'],global_step=int(trainer.state.global_step),
              epoch=float(trainer.state.epoch or 0))
    def manifest_count():
        return len(manifest_order)
    def record_manifest_access(epoch, indices):
        epoch_index=int(epoch)+1
        if epoch_index < 1:
            epoch_index=1
        bucket=access_by_epoch.setdefault(epoch_index, {'manifest_indices': [], 'padding_indices': []})
        for raw_index in indices:
            index=int(raw_index)
            if index < 0:
                raise ValueError('Invalid negative manifest index')
            if index < manifest_count():
                bucket['manifest_indices'].append(index)
            else:
                bucket['padding_indices'].append(index)
    receipt_base={k:int(previous.get(k,0)) for k in
                  ('sample_exposures','input_tokens','supervised_tokens','micro_batches')}
    previous_elapsed=float(previous.get('train_wall_seconds',0))
    from self_curate.experiments.ordinary.epoch_checkpoints import progress_steps
    planned_steps=progress_steps(len(encoded),cfg['global_batch_size'],cfg.get('save_at_fractions',[]))
    progress_holder={'task':None}
    class AccountedTrainer(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            if paired or cfg.get('parameterization') == 'lora':
                return torch.utils.data.SequentialSampler(self.train_dataset)
            if cfg.get('uds') and cfg.get('uds', {}).get('global_selected_count_gate'):
                return UDSCandidateSampler(len(encoded), world_size=world, rank=rank,
                                           candidate_batch=int(cfg['micro_batch_size']))
            return super()._get_train_sampler(*args, **kwargs)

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
            if paired:
                index = inputs.pop("manifest_index")
                denominator = inputs.pop("group_tokens")
                if index % 2 != rank or index // 32 != self.state.global_step % ((len(encoded)+31)//32):
                    raise ValueError("Unexpected DDP manifest partition or optimizer step")
                record_manifest_access(self.state.epoch, [index])
                model.train()
                inputs = self._prepare_inputs(inputs)
                with self.compute_loss_context_manager():
                    logits = model(input_ids=inputs["input_ids"],
                                   attention_mask=inputs["attention_mask"]).logits
                    # Rank gradients are averaged. Normalize by actual supervised
                    # tokens in the global update, including the short last update.
                    loss = torch.nn.functional.cross_entropy(
                        logits[0,:-1].float(), inputs["labels"][0,1:],
                        ignore_index=-100, reduction="sum") * (world / denominator)
                self.accelerator.backward(loss * self.accelerator.gradient_accumulation_steps)
                loss = loss.detach()
                if index == len(encoded):
                    record_microbatch_progress(self, rank)
                    return loss
            else:
                manifest_indices = inputs.pop("manifest_index", None)
                if manifest_indices is None:
                    raise ValueError("Training batch lacks manifest_index consumption metadata")
                if hasattr(manifest_indices, "tolist"):
                    manifest_indices = manifest_indices.tolist()
                if not isinstance(manifest_indices, (list, tuple)):
                    manifest_indices = [manifest_indices]
                record_manifest_access(self.state.epoch, manifest_indices)
                loss=super().training_step(model,inputs,*args,**kwargs)
            # The first label cannot be predicted by causal shift; count loss targets.
            counts[0]+=inputs['input_ids'].shape[0]
            counts[1]+=inputs['attention_mask'].sum().to(counts.device)
            counts[2]+=(inputs['labels'][...,1:]!=-100).sum().to(counts.device)
            counts[3]+=1
            record_microbatch_progress(self, rank)
            return loss
    from self_curate.experiments.ordinary.checkpoint_manifest import (
        build_manifest, checkpoint_interval as _ckpt_interval,
    )
    resolved_checkpoint_interval = _ckpt_interval(cfg)
    if rank == 0:
        write(output / 'checkpoint-policy.json', {
            'schema': 'training-checkpoint-policy-v1',
            'checkpoint_interval_updates': resolved_checkpoint_interval,
            'save_strategy': cfg.get('save_strategy'),
            'boundary': 'optimizer_update_boundary_after_callback',
            'uncommitted_microsteps_policy': 'replay_from_last_optimizer_boundary_not_restored_gradients',
        })
    def write_checkpoint_manifest(folder, state, extra_method_state=None):
        manifest_spec = {
            **identity,
            'output': str(output),
            'training': cfg,
            'data': job['data'],
            'data_sha256': job['data_sha256'],
            'base_identity': job.get('base_identity'),
            'parameterization': job.get('parameterization', cfg.get('parameterization', 'full')),
        }
        return build_manifest(folder, manifest_spec,
                              global_step=int(state.global_step),
                              epoch=state.epoch, max_steps=state.max_steps,
                              method_state=extra_method_state,
                              checkpoint_interval_updates=resolved_checkpoint_interval)

    class Logging(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            if resolved_checkpoint_interval or cfg.get('recovery_save_steps'):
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
                event(output,'train_progress_start',step=int(state.global_step or 0),
                      max_steps=int(state.max_steps or 0),epoch=state.epoch)
                try:
                    from self_curate.experiments.ordinary.observability import current_observer
                    observer=current_observer()
                    if observer is not None:
                        progress_holder['task']=observer.progress(
                            '训练 step', int(state.max_steps or 0), unit='step',
                            skipped=int(state.global_step or 0))
                except Exception:
                    pass
            return control

        def on_step_end(self,args,state,control,**kwargs):
            if checkpoint_save_due(state.global_step,planned_steps,resolved_checkpoint_interval):
                control.should_save=True
            if state.is_world_process_zero:
                event(output,'train_step_progress',step=int(state.global_step or 0),
                      max_steps=int(state.max_steps or 0),epoch=state.epoch)
                task=progress_holder.get('task')
                if task is not None:
                    try:
                        task.advance_to(int(state.global_step or 0))
                    except Exception:
                        pass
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
                if paired:
                    value.update(counting="ordered manifest rows across two DDP ranks; inert slot excluded",
                                 gpu_uuids=job['gpu_uuids'], mode="dual4090_ddp")
                write(output/f'checkpoint-{state.global_step}'/'training-cost.json',value)
                event(output,'checkpoint_cost',**value)
            if torch.distributed.is_initialized():torch.distributed.barrier()
            if not cfg.get('uds'):
                folder = output / f'checkpoint-{state.global_step}'
                if not folder.is_dir():
                    raise ValueError('Checkpoint folder missing at manifest publication')
                if state.is_world_process_zero:
                    write_checkpoint_manifest(folder, state)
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
        uds_budget = None
        if uds_cfg.get('global_selected_count_gate') or uds_cfg.get('global_count_budget'):
            from self_curate.baselines.uds.budget import UDSGlobalBudget, TorchDistributedSync, LocalSyncView
            pool_ids = [str(row.get('id')) for row in data_rows]
            if any(not x or x == 'None' for x in pool_ids):
                raise ValueError('UDS global count budget needs explicit candidate IDs')
            sync = TorchDistributedSync() if world_size > 1 else LocalSyncView(rank=rank, world_size=1)
            uds_budget = UDSGlobalBudget(
                pool_ids=pool_ids,
                rate=uds_cfg.get('selection_rate'),
                global_k=uds_cfg.get('global_k'),
                passes=int(cfg['epochs']),
                world_size=world_size,
                candidate_batch=int(cfg['micro_batch_size']),
                selected_per_microbatch=k_selected,
                gradient_accumulation_steps=accumulation,
                configured_global_batch_size=int(cfg['global_batch_size']),
                rank=rank, sync=sync, seed=int(job['seed']),
                require_complete_candidate_coverage=bool(uds_cfg.get('require_complete_candidate_coverage', True)),
                max_logits_bytes=uds_cfg.get('max_logits_bytes'),
                candidate_chunk_rows=uds_cfg.get('candidate_chunk_rows'))
            if rank == 0:
                from self_curate.experiments.ordinary.common import write as write_json_file
                write_json_file(output / 'uds-budget-protocol.json', {
                    'schema': 'uds-online-count-budget-protocol-v1',
                    'protocol': uds_budget.identity(),
                    'shards': uds_budget.shards,
                    'adaptation_note': 'engineering global selected-count gate relative to upstream UDS; '
                                       'online utility/diversity/queue semantics retained',
                })
        trainer_class=make_uds_trainer(AccountedTrainer)
        trainer_extra={'uds_selector':selector,'uds_start_step':int(uds_cfg.get('start_sampling_step',0)),'uds_account':uds_account,
             'uds_record_access':record_manifest_access,
             'uds_token_budget':uds_cfg.get('response_token_budget'),'uds_save_fractions':(uds_cfg.get('save_at_token_fractions') or ()) if uds_cfg.get('response_token_budget') else (),
             'uds_budget':uds_budget,
             'uds_candidate_chunk_rows':uds_cfg.get('candidate_chunk_rows'),
             'uds_scoring_chunk_rows':uds_cfg.get('candidate_chunk_rows'),
             'uds_manifest_writer': (lambda folder, state: write_checkpoint_manifest(
                 folder, state, extra_method_state={'uds_budget_summary': uds_budget.summary() if uds_budget is not None else None}))}
        if rank==0:write(output/'uds-config.json',{'identity':selector.identity(),'k_base':selector.k_base,
            'candidate_batch':int(cfg['micro_batch_size']),'selected_per_microbatch':k_selected,
            'gradient_accumulation_steps':accumulation,'world_size':world_size,
            'planned_update_batch':expected_update,'configured_global_batch_size':int(cfg['global_batch_size']),
            'tail_policy':'select min(k, batch) and record tail','candidate_batch_is_not_update_batch':True,
            'global_count_budget': (uds_budget.identity() if uds_budget is not None else None)})
    if paired:
        dataset = _PairedRows(encoded, tokenizer.pad_token_id)
    elif cfg.get('uds') and uds_budget is not None:
        dataset = _UDSRows(encoded, pad_id=tokenizer.pad_token_id)
    else:
        dataset = encoded
    trainer=trainer_class(model=model,args=args,train_dataset=dataset,data_collator=Collator(),callbacks=[Logging()],**trainer_extra)
    if cfg.get('loss_reduction')=='sample_mean':trainer.model_accepts_loss_kwargs=False
    event(output/'ranks'/str(rank),'train_session_start',session_id=session_id,resume_checkpoint=checkpoint)
    train_error = None
    try:
        result=trainer.train(resume_from_checkpoint=checkpoint)
    except BaseException as exc:
        train_error = exc
        raise
    finally:
        event(output/'ranks'/str(rank),'train_session_exit',session_id=session_id,
              rank_session_counts=dict(zip(receipt_base,counts.tolist())),elapsed_seconds=time.monotonic()-started)
        task = progress_holder.get('task')
        if task is not None:
            try:
                task.finish('failed' if train_error is not None else 'completed')
            except Exception:
                pass
            progress_holder['task'] = None

    session_accesses = [
        {"epoch": epoch, "rank": rank,
         "manifest_indices": list(bucket["manifest_indices"]),
         "padding_indices": list(bucket["padding_indices"])}
        for epoch, bucket in sorted(access_by_epoch.items())
    ]
    write(output / 'ranks' / str(rank) / 'consumption' / (session_id + '.json'), {
        "schema": "training-consumption-session-v1",
        "session_id": session_id, "rank": rank, "world_size": world,
        "accesses": session_accesses,
    })
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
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
        if paired:
            cost = read(Path(checkpoints[-1]['path'])/'training-cost.json')
            if (cost['sample_exposures'] != len(encoded)*int(cfg['epochs'])
                    or cost['supervised_tokens'] != supervised*int(cfg['epochs'])):
                raise ValueError("Paired LoRA consumption differs from frozen manifest")
        # Merge per-session, per-rank actual access logs.  The logs are written
        # by each rank after real training_step calls; the canonical manifest
        # order remains the data-file order while epoch/rank access may be a
        # legal shuffle, rank partition or inert padded slot.
        merged = {}
        for path in sorted((output / 'ranks').glob('*/consumption/*.json')):
            body = read(path)
            if body.get('schema') != 'training-consumption-session-v1':
                raise ValueError('Unsupported training consumption session schema')
            for item in body.get('accesses') or ():
                key = (int(item['epoch']), int(item['rank']))
                bucket = merged.setdefault(key, {'manifest_indices': [], 'padding_indices': []})
                bucket['manifest_indices'].extend(int(x) for x in item.get('manifest_indices') or ())
                bucket['padding_indices'].extend(int(x) for x in item.get('padding_indices') or ())
        from self_curate.experiments.ordinary.training_consumption import (
            make_consumption_evidence, validate_training_consumption,
        )
        access_rows = [
            {"epoch": epoch, "rank": access_rank,
             "manifest_indices": bucket["manifest_indices"],
             "padding_indices": bucket["padding_indices"]}
            for (epoch, access_rank), bucket in sorted(merged.items())
        ]
        consumption = make_consumption_evidence(
            manifest_order, access_rows, epochs=int(cfg['epochs']),
            world_size=world,
            padding=({
                "enabled": True,
                "schedule": "paired_ddp_odd_inert_slot",
            } if paired else {"enabled": False}))
        validate_training_consumption(
            {"training_order": manifest_order, "training_consumption": consumption},
            expected_order=manifest_order)
        write(output / 'training-consumption.json', consumption)
        completion={'epochs':cfg['epochs'],'epoch_checkpoints':checkpoints,'job_hash':digest(identity),'examples':len(encoded),
              'supervision_policy':cfg['supervision_policy'],'tokenization_cache_identity':cache_identity,
              'supervised_tokens_per_epoch':supervised,'input_tokens_per_epoch':sum(encoded['length']),
              'elapsed_seconds':time.monotonic()-started,'metrics':result.metrics,'adapter':checkpoints[-1]['path'],
              'parameterization':cfg.get('parameterization','full'),
              'lora':dict(cfg.get('lora') or {}) if cfg.get('parameterization')=='lora' else None,
              'resume_checkpoint':checkpoint,'global_batch_size':effective,
              'training_order':manifest_order,'training_consumption':consumption}
        if cfg.get('uds') and (output/'uds-summary.json').exists():
            summary=read(output/'uds-summary.json')
            completion['uds']=summary
            if summary.get('status')=='incomplete_budget':
                completion['status']='incomplete_budget'
        if cfg.get('uds') and (output/'uds-budget-summary.json').exists():
            budget_summary=read(output/'uds-budget-summary.json')
            completion['uds_budget']=budget_summary
            if completion.get('status') not in ('incomplete_budget',):
                if (budget_summary.get('schema') != 'uds-global-count-budget-summary-v1'
                        or budget_summary.get('passed_exact_global_K') is not True
                        or budget_summary.get('boundary_error_total') != 0):
                    raise ValueError('UDS global count budget did not finish at exact target K')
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
