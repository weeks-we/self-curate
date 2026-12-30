"""Real offline execution and an explicitly synthetic CPU backend."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from .common import digest, read, write, sha, event, run_id, rows
from .device_env import child_env, terminate_process_group


def _startup_detail(path):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 131072))
            lines = stream.read().decode("utf8", errors="replace").splitlines()
    except OSError as exc:
        return f"{path}: {exc}"
    hints = [line.strip()[:450] for line in lines if any(key in line.lower()
             for key in ("error:", "kv cache", "out of memory", "free memory", "failed to"))]
    return f"{path}: " + " | ".join(hints[-4:] or [line[:300] for line in lines[-2:]])


def validate_serving_config(cfg):
    """Validate explicit serving parser metadata before touching GPUs/processes."""
    if not isinstance(cfg, dict):
        raise ValueError('Serving config must be an object')
    parser = cfg.get('tool_parser')
    if cfg.get('enable_tool_calling', True):
        if not isinstance(parser, str) or not parser.strip():
            raise ValueError('Serving with tool calling requires an explicit tool_parser; no generic fallback')
        if parser not in ('hermes', 'llama3_json', 'mistral'):
            raise ValueError('Unsupported explicit serving tool_parser: ' + str(parser))
    elif parser is not None and parser not in ('hermes', 'llama3_json', 'mistral'):
        raise ValueError('Unsupported explicit serving tool_parser: ' + str(parser))
    return parser


def served_name(config):
    return config['evaluation'].get('served_model_name') or 'target-'+config['model'].replace('_','-')


def effective_gpu_uuids(config):
    """Explicit device mapping; dual profile routes benchmark/compute only."""
    hardware = config.get('hardware') or {}
    if hardware.get('compute_gpu_uuid'):
        return [hardware['compute_gpu_uuid']]
    return list(hardware.get('gpu_uuids') or [])


def effective_training_gpu_uuids(config):
    hardware = config.get('hardware') or {}
    if config.get("training", {}).get("dual4090_ddp"):
        ids = [hardware["role_gpu_uuid"], hardware["compute_gpu_uuid"]]
        if len(set(ids)) != 2 or not all(i.startswith("GPU-") for i in ids):
            raise ValueError("Dual LoRA needs two distinct authorized GPU UUIDs")
        return ids
    if hardware.get('compute_gpu_uuid'):
        return [hardware['compute_gpu_uuid']]
    return list(hardware.get('gpu_uuids') or [])


class MockBackend:
    kind='mock'
    def initial(self,config):
        return {'identity':'synthetic-initial','synthetic':True}
    def train(self,job,config,output,*,resume):
        initial=job.get('init_model') or self.initial(config)
        if job.get('data') and Path(job['data']).is_file():
            order=[row.get('id') for row in rows(job['data'])]
        else:
            order=list(job.get('ids') or ())
        if not order or any(not isinstance(item,str) or not item for item in order) or len(set(order))!=len(order):
            raise ValueError('Mock training needs explicit unique data IDs')
        epochs=int(config['training']['epochs'])
        world=int(config['training'].get('world_size',1))
        from .training_consumption import make_consumption_evidence, validate_training_consumption
        access_rows=[]
        for epoch in range(1,epochs+1):
            for rank in range(world):
                indices=[i for i in range(len(order)) if i % world == rank]
                access_rows.append({'epoch':epoch,'rank':rank,
                                    'manifest_indices':indices,'padding_indices':[]})
        consumption=make_consumption_evidence(
            order,access_rows,epochs=epochs,world_size=world,
            padding={'enabled':False})
        validate_training_consumption(
            {'training_order':order,'training_consumption':consumption},
            expected_order=order)
        value={'identity':digest({'selection':job['data_sha256'],'seed':config['seed'],'learning_rate':config['training']['learning_rate'],'init':initial.get('identity')}),'synthetic':True,
               'training_order':order,'training_consumption':consumption}
        uds_cfg = (config.get('training') or {}).get('uds')
        if isinstance(uds_cfg, dict) and (uds_cfg.get('global_selected_count_gate') or uds_cfg.get('global_count_budget')):
            # Explicit synthetic CPU consumer path for the global selected-count
            # protocol; real runs use baselines.uds.trainer/UDSTrainer.
            from self_curate.baselines.uds.budget import (
                candidate_shards, rank_work_plan, allocate_rank_caps, resolve_budget,
            )
            import hashlib
            info = resolve_budget(len(order), rate=uds_cfg.get('selection_rate'),
                                  global_k=uds_cfg.get('global_k'))
            passes = int(epochs)
            candidate_batch = int(config['training']['micro_batch_size'])
            selected_per = int(uds_cfg.get('selected_per_microbatch') or 1)
            shards = candidate_shards(order, world_size=world, candidate_batch=candidate_batch,
                                      passes=passes)
            row_map = {}
            if job.get('data') and Path(job['data']).is_file():
                for row in rows(job['data']):
                    row_map[str(row.get('id'))] = int(row.get('supervised_tokens') or row.get('answer_tokens') or 0)
            per_pass = []
            seen_by_pass = {}
            selected_seen = {}
            tokens_by_pass = {}
            rank_counts = {}
            candidate_counts = {}
            token_rank = {}
            stopped_reason = 'completed_all_passes_exact_global_K'
            for pass_index in range(1, passes + 1):
                work = rank_work_plan(shards, pass_index=pass_index)
                selected_total = 0
                seen = set()
                sel_ids = []
                rc = {str(r): 0 for r in range(world)}
                cc = {str(r): 0 for r in range(world)}
                tr = {str(r): 0 for r in range(world)}
                for step in range(work['max_groups']):
                    cands = {r: list(work['ranks'][r][step]['ids']) for r in range(world)}
                    for r, ids in cands.items():
                        if len(set(ids)) != len(ids) or set(ids) & seen:
                            raise ValueError('Synthetic UDS candidate shard duplicate or overlap')
                        seen.update(ids)
                        cc[str(r)] += len(ids)
                    headroom = info['K'] - selected_total
                    caps = allocate_rank_caps({r: len(cands[r]) for r in range(world)},
                                              headroom=headroom, per_rank_max=selected_per)
                    for r in range(world):
                        cap = min(caps[r], len(cands[r]))
                        if cap < 0:
                            raise ValueError('Invalid synthetic UDS cap')
                        ranked = sorted(cands[r],
                                        key=lambda sid: (-int(hashlib.sha256(
                                            (str(config['seed']) + ':' + str(pass_index) + ':' +
                                             str(step) + ':' + str(sid) + ':' + str(uds_cfg.get('alpha'))).encode()).hexdigest()[:12], 16), sid))
                        chosen = ranked[:cap]
                        if len(set(chosen)) != len(chosen):
                            raise ValueError('Synthetic UDS duplicate selection')
                        selected_total += len(chosen)
                        rc[str(r)] += len(chosen)
                        tr[str(r)] += sum(row_map.get(sid, 1) for sid in chosen)
                        sel_ids.extend(chosen)
                    if selected_total > info['K']:
                        raise ValueError('Synthetic UDS global budget overrun')
                if seen != set(order):
                    raise ValueError('Synthetic UDS candidate coverage incomplete')
                if selected_total != info['K']:
                    raise ValueError('Synthetic UDS pass budget mismatch')
                selected_seen[pass_index] = sorted(set(sel_ids))
                if len(set(sel_ids)) != len(sel_ids):
                    raise ValueError('Synthetic UDS selected same candidate twice in one pass')
                seen_by_pass[pass_index] = seen
                rank_counts[pass_index] = rc
                candidate_counts[pass_index] = cc
                token_rank[pass_index] = tr
                tokens_by_pass[pass_index] = sum(tr.values())
                per_pass.append({
                    'pass_index': pass_index, 'target_K': info['K'],
                    'selected_exposures': selected_total, 'boundary_error': selected_total - info['K'],
                    'unique_selected_ids': selected_seen[pass_index],
                    'unique_selected_count': len(selected_seen[pass_index]),
                    'candidate_rows': len(seen),
                    'candidate_coverage': {'expected_unique': len(order), 'seen_unique': len(seen),
                                           'missing_count': 0, 'duplicate_or_extra_count': 0,
                                           'complete': True, 'missing_sample': [], 'extra_sample': []},
                    'selected_by_rank': rc, 'candidate_rows_by_rank': cc,
                    'response_tokens_by_rank': tr,
                    'selected_response_tokens': tokens_by_pass[pass_index],
                    'status': 'completed_exact_K',
                })
            all_ids = sorted({sid for p in selected_seen.values() for sid in p})
            total_exposures = sum(row['selected_exposures'] for row in per_pass)
            total_tokens = sum(tokens_by_pass.values())
            budget_summary = {
                'schema': 'uds-global-count-budget-summary-v1',
                'protocol': {'schema': 'uds-online-count-budget-protocol-v1',
                             'method': 'uds', 'N': len(order), 'K_per_pass': info['K'],
                             'rate': info['rate'], 'passes': passes, 'world_size': world,
                             'candidate_batch': candidate_batch,
                             'selected_per_microbatch': selected_per,
                             'gradient_accumulation_steps': int(config['training']['gradient_accumulation_steps']),
                             'effective_update_batch': world * selected_per * int(config['training']['gradient_accumulation_steps']),
                             'candidate_shards_hash': shards['shards_hash'],
                             'candidate_batch_is_not_update_batch': True},
                'N': len(order), 'rate': info['rate'], 'global_K_per_pass': info['K'],
                'passes_expected': passes, 'passes_completed': passes,
                'current_pass': passes, 'finished': True, 'stop_reason': stopped_reason,
                'passed_exact_global_K': True, 'selected_exposures': total_exposures,
                'target_exposures': info['K'] * passes,
                'boundary_error_total': total_exposures - info['K'] * passes,
                'unique_selected_ids': all_ids, 'unique_selected_id_count': len(all_ids),
                'candidate_rows': sum(row['candidate_rows'] for row in per_pass),
                'planned_candidate_rows': len(order) * passes,
                'response_tokens': total_tokens, 'selected_response_tokens': total_tokens,
                'tokens_per_selected_exposure': total_tokens / total_exposures if total_exposures else None,
                'extra_forward': {'candidate_forward_steps': passes * work['max_groups'] if passes else 0,
                                  'candidate_forward_examples': len(order) * passes,
                                  'selected_backward_examples': total_exposures,
                                  'extra_forward_examples_per_selected_exposure': (len(order) * passes / total_exposures) if total_exposures else None,
                                  'communication_sync_steps': passes * (work['max_groups'] if passes else 0),
                                  'note': 'synthetic CPU explicit consumer simulation; real trainer uses UDSGlobalBudget/TorchDistributedSync'},
                'gpu_cost': {'controller_measured_wall_seconds': None, 'gpu_hours': None,
                             'status': 'synthetic_cpu_not_real_gpu', 'cost_scope': 'online_branch_incremental_only'},
                'tail': {'tail_groups_total': None, 'rank_tail_steps': None,
                         'no_candidate_inert_steps': None,
                         'policy': 'retain short tail; inert sentinel steps; no extra research sample'},
                'per_pass': per_pass, 'per_epoch': per_pass,
                'synthetic': True,
            }
            value['uds_budget_summary'] = budget_summary
            write(Path(output) / 'uds-budget-summary.json', budget_summary)
            write(Path(output) / 'uds-budget-protocol.json', {
                'schema': 'uds-online-count-budget-protocol-v1', 'protocol': budget_summary['protocol'],
                'shards': shards, 'synthetic': True})
        value['epoch_checkpoints']=[{'epoch':i,'global_step':i,'progress':None,'model':{'identity':digest({'final':value['identity'],'epoch':i}),'synthetic':True}} for i in range(1,epochs+1)]
        if config['training'].get('save_at_fractions'):
            from .epoch_checkpoints import progress_steps
            steps=progress_steps(job['count'],config['training']['global_batch_size'],config['training']['save_at_fractions'])
            value['epoch_checkpoints']=[{'epoch':s/steps[-1],'global_step':s,'progress':s/steps[-1],
                'model':{'identity':digest({'branch':value['identity'],'step':s}),'synthetic':True}} for s in steps]
        write(Path(output)/'mock-training.json',value)
        return value
    def evaluate(self,job,config,model,benchmark,output,*,resume):
        Path(output).mkdir(parents=True, exist_ok=True)
        file=Path(output)/(benchmark+'-synthetic.json')
        write(file,{'benchmark':benchmark,'synthetic':True,'score':None,'model':model,'data':job['data_sha256']})
        return {'path':str(file.resolve()),'sha256':sha(file)}
    def verify_result(self,value):
        if value.get('cost_path') and sha(value['cost_path'])!=value['cost_sha256']:
            raise ValueError('Saved evaluation cost changed')
        if sha(value['path'])!=value['sha256']:
            raise ValueError('Saved evaluation changed')


def build_training_stages(saved,initial,method):
    """Convert a training completion into evaluation stages without dropping IDs.

    Dynamic UDS nodes carry ``node/token_progress/spent_response_tokens/
    token_budget``; the evaluator must receive them unchanged.
    """
    stages=[]
    for checkpoint in saved['epoch_checkpoints']:
        path=Path(checkpoint['path'])
        checkpoint_identity=digest({'base_identity':initial.get('root_identity') or initial.get('base_identity') or initial['identity'],
            'parent_identity':initial['identity'],
            'adapter_files':{str(p.relative_to(path)):sha(p) for p in sorted(path.rglob('*')) if p.is_file()}})
        stage={key:checkpoint.get(key) for key in
               ('epoch','global_step','progress','node','token_progress','spent_response_tokens','token_budget')}
        stage['model']={**initial,'identity':checkpoint_identity,
            'base_identity':initial.get('root_identity') or initial.get('base_identity') or initial['identity'],
            'parent_identity':initial['identity'],
            'adapter':str(path),
            'training_cost':read(path/'training-cost.json'),
            'node':checkpoint.get('node'),'token_progress':checkpoint.get('token_progress'),
            'spent_response_tokens':checkpoint.get('spent_response_tokens'),
            'token_budget':checkpoint.get('token_budget')}
        stages.append(stage)
    if method=='full':
        for item in stages:
            item['model'].update(base_path=item['model']['adapter'],adapter=None,full_checkpoint=True)
    return stages


def training_spec(job, config, initial, output):
    """One shared, CPU-checkable identity for native training and its recovery."""
    from self_curate.training.supervision import training_config
    from .training_authorization import authorized
    spec = {'execution':'server','approved':authorized(config, output),'training':training_config(config['training']),
            'model_path':initial['base_path'],'loader':initial['loader'],'seed':config['seed'],
            'data':job['data'],'data_sha256':job['data_sha256'],
            'output':str((Path(output)/'training').resolve()),
            'gpu_uuids':effective_training_gpu_uuids(config),'base_identity':initial['identity'],
            'parameterization':training_config(config['training']).get('parameterization','full'),
            'parent_adapter':initial.get('adapter'),
            'parent_adapter_hash':initial.get('adapter_hash'),
            'parent_model_ref':initial.get('model_ref')}
    if config.get('profile') == 'framework_lora_dual4090':
        from .training_device_identity import execution_devices
        relocated = execution_devices(config, output)
        if relocated is not None:
            spec['gpu_uuids'] = relocated
    from self_curate.training.native_arguments import trainer_arguments
    trainer_arguments(spec)
    return spec


def match_training_checkpoint(spec):
    """Read-only preflight with manifest validation, fallback and explicit losses."""
    from .checkpoint_manifest import select_resumable_checkpoint, CheckpointError
    try:
        return select_resumable_checkpoint(spec['output'], spec)
    except CheckpointError as exc:
        raise ValueError(str(exc)) from exc


def _read_progress_events(path, offset):
    path = Path(path)
    if not path.is_file():
        return [], offset
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
    except OSError:
        return [], offset
    events = []
    consumed = 0
    for raw in data.splitlines(keepends=True):
        if not raw.endswith(b"\n"):
            break
        consumed += len(raw)
        try:
            value = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events, offset + consumed


class ServerBackend:
    kind='real'
    def __init__(self,bindings,*,execution_profile="ordinary_full"):
        self.bindings=read(bindings) if not isinstance(bindings,dict) else bindings
        self.execution_profile=execution_profile
        self.processes=[];self.serving=None;self.logs=[]
        self.serving_gpu_uuids=None;self.serving_port_base=None
        self.grader_images=self.bindings.get('grader_images',{})
        bcb_image=self.grader_images.get('bigcodebench')
        if 'bigcodebench' in self.bindings.get('benchmarks',{}) and (not bcb_image or not (bcb_image.startswith('sha256:') or '@sha256:' in bcb_image)):
            raise ValueError('BigCodeBench requires its independently built, digest-pinned grader image')
        from .workstation import verify_seal
        seal=verify_seal(self.bindings['storage'],self.bindings.get('asset_seal_file'))
        if seal['seal_hash']!=self.bindings['asset_seal_hash']:
            raise ValueError('Different shared asset seal')
        framework_profiles = ('framework_lora_smoke', 'framework_lora_lab24',
                              'framework_lora_dual4090')
        framework_smoke = (execution_profile in framework_profiles
                           and bool(self.bindings.get('framework_smoke_passed')))
        if execution_profile in framework_profiles:
            if not framework_smoke:
                raise ValueError('Framework LoRA profile needs a framework smoke receipt')
        elif not self.bindings.get('server_smoke_passed'):
            raise ValueError('Ordinary/full execution requires the formal server smoke receipt; '
                             'framework receipt cannot authorize full/FSDP runs')
        receipt_key = ('framework_smoke_receipt' if framework_smoke
                       else 'server_smoke_receipt')
        hash_key = ('framework_smoke_sha256' if framework_smoke
                    else 'server_smoke_sha256')
        receipt=Path(self.bindings[receipt_key])
        if sha(receipt)!=self.bindings[hash_key]:
            raise ValueError('Smoke receipt checksum mismatch')
        proof=read(receipt)
        if proof.get('passed') is not True:
            raise ValueError('Smoke did not pass')
        if proof.get('asset_seal_hash')!=seal['seal_hash']:
            raise ValueError('Smoke used different assets')
        if not framework_smoke and proof.get('grader_image')!=self.bindings['grader_image']:
            raise ValueError('Server smoke used a different grader image')
        if framework_smoke:
            if proof.get('profile') != execution_profile:
                raise ValueError('Framework smoke receipt has the wrong profile')
            if int(proof.get('world_size', 0)) != 1:
                raise ValueError('Framework smoke receipt must be single-GPU micro1')
            if proof.get('parameterization') != 'lora':
                raise ValueError('Framework smoke receipt must be LoRA-only')
            if proof.get('model_identity') not in (None, self.bindings.get('framework_model_identity')):
                raise ValueError('Framework smoke receipt belongs to another model')
    def initial(self,config):
        value=self.bindings['models'][config['model']]
        return {'identity':value['model_hash'],'base_path':value['path'],'loader':value['loader'],'adapter':None}
    def prepare_training_resume(self,job,config,output):
        initial=job.get('init_model') or self.initial(config)
        nested = initial.get("model_ref") or {}
        if (initial.get("parameterization") == "lora" and initial.get("adapter")
                and not initial.get("parent_identity") and nested.get("adapter_hash")):
            from self_curate.training.artifacts import checkpoint_fingerprint
            from self_curate.contracts.parsing import model_ref
            ref = model_ref(nested)
            if (ref.model_hash != initial["identity"] or ref.adapter_hash != initial.get("adapter_hash")
                    or checkpoint_fingerprint(initial["adapter"])[0] != ref.adapter_hash
                    or checkpoint_fingerprint(initial["base_path"])[0] != ref.weights_hash
                    or ref.weights_hash != self.bindings["models"][config["model"]]["model_hash"]):
                raise ValueError("Initial LoRA model or adapter changed before training resume")
        elif (initial.get("adapter") is None and not initial.get("full_checkpoint")
              and nested.get("parameterization") == "full"):
            from self_curate.contracts.parsing import model_ref
            ref = model_ref(nested)
            from self_curate.training.artifacts import checkpoint_fingerprint
            binding = self.bindings["models"][config["model"]]
            if (ref.model_hash != initial["identity"] or ref.weights_hash != binding["model_hash"]
                    or checkpoint_fingerprint(initial["base_path"])[0] != ref.weights_hash):
                raise ValueError("Initial Full model identity changed before training resume")
        else:
            self.verify_model(initial)
        from .training_authorization import never_started
        if never_started(config, output):
            return {'status':'not_started','checkpoint':None}
        spec=training_spec(job,config,initial,output)
        from .training_prestart import validated_retry
        retry=validated_retry(spec)
        if retry is not None:return retry
        return match_training_checkpoint(spec)

    def train(self,job,config,output,*,resume):
        self.stop()
        initial=job.get('init_model') or self.initial(config)
        if not initial.get('base_path'):
            raise ValueError('Initial model has no base_path')
        output=Path(output)/'training'
        spec=training_spec(job,config,initial,output.parent)
        if spec.get("approved") is not True:
            raise ValueError("Server training requires explicit approval in the effective config before launch")
        resume_info = None
        quarantine_actions = []
        if resume:
            resume_info=self.prepare_training_resume(job,config,output.parent)
            if resume_info.get('status') in ('not_started','pretrainer_failed'):
                resume = False
            elif resume_info.get('status') in ('restart_from_initial_required','resumable_fallback'):
                from .checkpoint_manifest import quarantine_unusable_checkpoints, RESUME_RECEIPT_SCHEMA
                quarantine_actions = quarantine_unusable_checkpoints(output.parent, spec, resume_info)
                if resume_info.get('status') == 'restart_from_initial_required':
                    # Explicit recorded restart from initial; never claim checkpoint resume.
                    resume = False
                else:
                    resume = True
            if resume_info.get('status') in ('resumable','resumable_fallback','restart_from_initial_required','completed'):
                from .checkpoint_manifest import record_resume_attempt
                old_device_path = output.parent / 'training' / 'job.json'
                old_job = read(old_device_path) if old_device_path.is_file() else {}
                resume_info.setdefault('old_gpu_uuids', old_job.get('gpu_uuids'))
                record_resume_attempt(output.parent, spec, resume_info, quarantine_actions,
                                      session_id=run_id())
        world=spec['training'].get('world_size',8)
        if len(spec['gpu_uuids'])!=world or len(set(spec['gpu_uuids']))!=world:
            raise ValueError('Training group needs matching distinct GPU UUIDs')
        job_file=output.parent/'training-job.json'
        write(job_file,spec)
        completion=output/'complete.json'
        observer = None
        train_task = None
        try:
            from self_curate.experiments.ordinary.observability import current_observer
            observer = current_observer()
        except Exception:
            observer = None
        if observer is not None and not completion.exists():
            progress_events, _ = _read_progress_events(output / 'events.jsonl', 0)
            max_steps, last_step = 0, 0
            for item in progress_events:
                if item.get('event') in ('train_progress_start', 'train_step_progress'):
                    max_steps = max(max_steps, int(item.get('max_steps') or 0))
                    if item.get('event') == 'train_step_progress':
                        last_step = max(last_step, int(item.get('step') or 0))
                    elif item.get('step') is not None:
                        last_step = max(last_step, int(item.get('step') or 0))
            resumed_step = int((resume_info or {}).get('global_step') or 0) if resume else 0
            skipped_step = resumed_step if resume and resumed_step else (last_step if resume else 0)
            try:
                train_task = observer.progress(
                    "训练 step", max_steps or None, unit="step",
                    skipped=skipped_step)
            except Exception as exc:
                try:
                    from self_curate.experiments.ordinary.observability import (
                        diagnose_output_failure,
                    )
                    diagnose_output_failure(observer, "training-progress", exc)
                except Exception:
                    pass
                train_task = None
        if completion.exists():
            saved=read(completion)
            if saved['job_hash']!=digest({k:v for k,v in spec.items() if k!='output'}):
                raise ValueError('Completed training identity changed')
        else:
            from .gpu_ownership import assert_idle
            assert_idle(spec['gpu_uuids'])
            attempt_id=run_id()
            env=child_env(
                ','.join(spec['gpu_uuids']),
                ray_tmpdir=output.parent/'logs'/attempt_id/'ray-tmp',
                extra={
                    'SELF_CURATE_SESSION_ID': attempt_id,
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'HF_DATASETS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                    'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                },
            )
            command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node='+str(world),
                     '-m','self_curate.training.ordinary','--job',str(job_file)]
            if resume and any(output.glob('checkpoint-*')):
                command.append('--resume')
            logs=output.parent/'logs'/attempt_id;logs.mkdir(parents=True,exist_ok=True)
            write(logs/'attempt.json',{'session_id':attempt_id,'resume':resume,'job_hash':digest({k:v for k,v in spec.items() if k!='output'}),'gpu_uuids':spec['gpu_uuids'],'synthetic':False})
            log=logs/'train.log'
            progress_offset = 0
            progress_path = output/'events.jsonl'
            if train_task is not None:
                try:
                    progress_offset = progress_path.stat().st_size if progress_path.is_file() else 0
                except OSError:
                    progress_offset = 0
            def consume_training_progress():
                nonlocal progress_offset
                if train_task is None:
                    return
                try:
                    events, progress_offset = _read_progress_events(
                        progress_path, progress_offset)
                    for item in events:
                        name = item.get('event')
                        if name in ('train_progress_start', 'train_step_progress'):
                            max_steps = int(item.get('max_steps') or 0)
                            if max_steps:
                                train_task.set_total(max_steps)
                        if name == 'train_step_progress':
                            train_task.advance_to(int(item.get('step') or 0))
                except Exception:
                    pass
            with log.open('a',encoding='utf-8') as stream:
                if (resume_info or {}).get('status')=='pretrainer_failed':
                    from .training_prestart import CONSUMED
                    from self_curate.training.recovery import atomic_json
                    atomic_json(output.parent/CONSUMED,{
                        'schema':'framework-pretrainer-retry-consumed-v1',
                        'proof_hash':resume_info['proof_hash'],'session_id':attempt_id})
                self.training_process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
                attempt=read(logs/'attempt.json');attempt['pid']=self.training_process.pid;write(logs/'attempt.json',attempt)
                try:
                    while self.training_process.poll() is None:
                        if getattr(self,'cancel_event',None) is not None and self.cancel_event.is_set():
                            self.stop();raise RuntimeError('Training lane cancelled')
                        consume_training_progress()
                        time.sleep(.25)
                    if self.training_process.returncode!=0:
                        if resume_info is not None:
                            with (output.parent / 'resume-history.jsonl').open('a', encoding='utf-8', newline='\n') as _fh:
                                import json as _json
                                _fh.write(_json.dumps({'event': 'training_attempt_failed', 'returncode': self.training_process.returncode,
                                                       'resume_status': resume_info.get('status'),
                                                       'log': str(log.resolve()), 'attempt_id': attempt_id}, ensure_ascii=False) + '\n')
                        if train_task is not None:
                            train_task.finish('failed');train_task=None
                        tail=''
                        try:
                            tail=log.read_text(encoding='utf-8',errors='replace')[-2000:]
                        except Exception:
                            pass
                        raise RuntimeError('Native training failed; inspect '+str(log)+(': '+tail if tail else ''))
                    if not completion.is_file():
                        if train_task is not None:
                            train_task.finish('failed');train_task=None
                        tail=''
                        try:
                            tail=log.read_text(encoding='utf-8',errors='replace')[-2000:]
                        except Exception:
                            pass
                        raise RuntimeError('Native training exited without complete.json; inspect '+str(log)+(': '+tail if tail else ''))
                    if train_task is not None:
                        consume_training_progress()
                        train_task.finish('completed');train_task=None
                except BaseException:
                    if train_task is not None:
                        try:train_task.finish('failed')
                        except Exception:pass
                        train_task=None
                    training_process = getattr(self, 'training_process', None)
                    if training_process is not None and training_process.poll() is None:
                        terminate_process_group(training_process)
                    raise
                finally:self.training_process=None
        saved=read(completion)
        if (not isinstance(saved.get('training_order'),list)
                or not isinstance(saved.get('training_consumption'),dict)):
            raise ValueError('Completed server training lacks independent training-consumption evidence')
        adapter=Path(saved['adapter'])
        identity=digest({'base_identity':initial['identity'],
            'adapter_files':{str(p.relative_to(adapter)):sha(p) for p in sorted(adapter.rglob('*')) if p.is_file()}})
        stages=build_training_stages(saved,initial,config['training']['method'])
        if config['training']['method']=='full':
            return {**stages[-1]['model'],'epoch_checkpoints':stages,
                    'training_order':list(saved['training_order']),
                    'training_consumption':saved['training_consumption'],
                    'budget_status':(saved.get('uds') or {}).get('budget_status'),'uds':saved.get('uds')}
        return {**initial,'identity':identity,'base_identity':initial['identity'],'adapter':str(adapter),
                'epoch_checkpoints':stages,
                'training_order':list(saved['training_order']),
                'training_consumption':saved['training_consumption'],
                'budget_status':(saved.get('uds') or {}).get('budget_status'),'uds':saved.get('uds')}
    def fork_lane(self,index):
        import copy
        lane=copy.copy(self)
        lane.processes=[];lane.logs=[];lane.serving=None;lane.serving_base=None;lane.serving_adapter=None
        lane.serving_gpu_uuids=None;lane.serving_port_base=None
        lane.training_process=None;lane.port_base=8000+100*index
        return lane

    def stop(self):
        import signal
        active=list(self.processes)
        training=getattr(self,'training_process',None)
        if training is not None:active.append(training)
        for process in active:
            if process.poll() is not None:continue
            try:
                if os.name!='nt':os.killpg(process.pid,signal.SIGTERM)
                else:process.terminate()
            except ProcessLookupError:pass
        for process in active:
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    if os.name!='nt':os.killpg(process.pid,signal.SIGKILL)
                    else:process.kill()
                except ProcessLookupError:pass
                process.wait()
        for log in self.logs:log.close()
        self.processes=[];self.logs=[];self.serving=None;self.serving_base=None;self.serving_adapter=None
        self.serving_gpu_uuids=None;self.serving_port_base=None

    def endpoints(self,config):
        return [f'http://127.0.0.1:{getattr(self,"port_base",8000)+i}/v1' for i in range(config['evaluation']['replicas'])]

    def serve(self,model,config,output):
        if self.serving==model['identity']:
            return
        cfg=config['evaluation'];gpu_ids=effective_gpu_uuids(config)
        if not gpu_ids and cfg.get('gpu_uuids'):
            gpu_ids=list(cfg['gpu_uuids'])
        base=model.get('base_identity',model['identity'])
        lora_name=cfg.get('lora_module_name') or 'selected'
        port_base=getattr(self,'port_base',8000)
        same_gpu=getattr(self,'serving_gpu_uuids',None)==gpu_ids
        if (self.processes and getattr(self,'serving_base',None)==base and same_gpu
                and cfg.get('runtime_lora_switching')):
            import json
            for index in range(cfg['replicas']):
                url=f'http://127.0.0.1:{port_base+index}'
                if getattr(self,'serving_adapter',None):
                    body=json.dumps({'lora_name':lora_name}).encode()
                    req=urllib.request.Request(url+'/v1/unload_lora_adapter',data=body,headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=120):pass
                if model['adapter']:
                    body=json.dumps({'lora_name':lora_name,'lora_path':model['adapter']}).encode()
                    req=urllib.request.Request(url+'/v1/load_lora_adapter',data=body,headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=120):pass
            self.serving=model['identity'];self.serving_adapter=model['adapter']
            self.serving_gpu_uuids=list(gpu_ids);self.serving_port_base=port_base
            return
        self.stop()
        cfg=config['evaluation']
        parser=validate_serving_config(cfg)
        gpu_ids=effective_gpu_uuids(config)
        if not gpu_ids and cfg.get('gpu_uuids'):
            gpu_ids=list(cfg['gpu_uuids'])
        from .gpu_ownership import assert_idle
        assert_idle(gpu_ids, serving_util=cfg["gpu_memory_utilization"])
        if cfg['replicas'] not in (1,2,4,8) or len(gpu_ids)!=cfg['replicas'] or cfg['tensor_parallel_size']!=1:
            raise ValueError('Ordinary serving requires a supported number of single-GPU replicas')
        logs=Path(output)/'logs'/run_id();logs.mkdir(parents=True,exist_ok=True)
        write(logs/'serving.json',{'model_identity':model['identity'],'gpu_uuids':gpu_ids,'replicas':cfg['replicas'],'synthetic':False})
        try:
            for index,gpu in enumerate(gpu_ids):
                log=(logs/f'vllm-{index}.log').open('a',encoding='utf-8');self.logs.append(log)
                command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',model['base_path'],
                         '--dtype','bfloat16','--served-model-name',served_name(config),'--port',str(port_base+index),'--host','127.0.0.1',
                         '--tensor-parallel-size','1','--max-model-len',str(cfg['max_model_len']),
                         '--max-num-seqs',str(cfg['max_num_seqs_per_replica']),
                         '--gpu-memory-utilization',str(cfg['gpu_memory_utilization']),
                         '--max-num-batched-tokens',str(cfg.get('max_num_batched_tokens',8192))]
                if cfg.get('enable_tool_calling',True):command+=['--enable-auto-tool-choice','--tool-call-parser',parser]
                if cfg.get('enable_chunked_prefill',True):command+=['--enable-chunked-prefill']
                if model['adapter']:
                    command+=['--enable-lora','--max-lora-rank',str(cfg.get('max_lora_rank',64))]
                    command+=['--lora-modules',lora_name+'='+model['adapter']]
                env=child_env(gpu, ray_tmpdir=logs/f'ray-vllm-{index}-tmp',
                              extra={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                                     'VLLM_ALLOW_RUNTIME_LORA_UPDATING':'True'})
                self.processes.append(subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt'))
            deadline=time.monotonic()+900
            remaining=set(range(cfg['replicas']))
            while remaining and time.monotonic()<deadline:
                if getattr(self,'cancel_event',None) is not None and self.cancel_event.is_set():
                    self.stop();raise RuntimeError('Serving lane cancelled')
                for index in tuple(remaining):
                    if self.processes[index].poll() is not None:
                        self.stop()
                        detail = _startup_detail(logs / f"vllm-{index}.log")
                        raise RuntimeError(f"vLLM startup failed: {detail}")
                    try:
                        port=port_base+index
                        with urllib.request.urlopen('http://127.0.0.1:%d/health' % port,timeout=2):
                            remaining.remove(index)
                    except OSError:pass
                time.sleep(1)
            if remaining:
                self.stop()
                detail = _startup_detail(logs / f"vllm-{min(remaining)}.log")
                raise TimeoutError(f"vLLM replica startup timeout: {detail}")
        except BaseException:
            self.stop()
            raise
        self.serving=model['identity'];self.serving_base=base;self.serving_adapter=model['adapter']
        self.serving_gpu_uuids=list(gpu_ids);self.serving_port_base=port_base
    def evaluate(self,job,config,model,benchmark,output,*,resume):
        return self.finish_evaluation(self.prepare_evaluation(job,config,model,benchmark,output,resume=resume))

    def generation_tokenizer(self,model):
        from transformers import AutoTokenizer
        if getattr(self,'length_tokenizer_path',None)!=model['base_path']:
            self.length_tokenizer=AutoTokenizer.from_pretrained(model['base_path'],local_files_only=True)
            self.length_tokenizer_path=model['base_path']
        return self.length_tokenizer

    def prepare_evaluation(self,job,config,model,benchmark,output,*,resume):
        from .evaluation import generate
        output=Path(output)/benchmark;output.mkdir(parents=True,exist_ok=True)
        evaluation_started=time.monotonic()
        dataset=self.bindings['benchmarks'][benchmark]
        tasks=Path(dataset['path'])
        local_if = self.bindings.get('grader_mode') == 'local_python'
        if local_if:
            from .lab_if_grader import command as local_command
            grading = output / 'grading'
            result = grading / 'scores.json'
            command = local_command(self.execution_profile, benchmark, dataset['grader_root'],
                                    tasks, output / 'generation' / 'predictions', result)
        if sha(tasks)!=dataset['sha256']:
            raise ValueError('Frozen benchmark changed')
        if dataset.get('evalplus_data') and sha(dataset['evalplus_data'])!=dataset['evalplus_sha256']:
            raise ValueError('Complete EvalPlus enhanced tests changed')
        self.serve(model,config,output)
        generation=generate(tasks,output/'generation',endpoints=self.endpoints(config),
                 model_id=(config['evaluation'].get('lora_module_name') or 'selected') if model['adapter'] else served_name(config),model_hash=model['identity'],protocol=config['evaluation'],tokenizer=self.generation_tokenizer(model))
        if local_if:
            grading.mkdir(exist_ok=True)
            return dict(command=command, output=str(output), result=str(result),
                        generation=str(generation), model_identity=model['identity'],
                        evaluation_started=evaluation_started, grader_mode='local_python')
        # Grade in a distinct CPU-only container with no network, credentials, home, or GPU mounts.
        project=Path(self.bindings['project']).resolve(); assets=Path(self.bindings['storage']).resolve()
        results=Path(self.bindings['run_root']).resolve()
        def inside(path):
            path=Path(path).resolve()
            for root,prefix in ((assets,'/assets'),(results,'/results'),(project,'/app')):
                try:return prefix+'/'+path.relative_to(root).as_posix()
                except ValueError:pass
            raise ValueError('Artifact is outside explicit container mounts: '+str(path))
        grading=output/'grading';grading.mkdir(exist_ok=True)
        result=grading/'scores.json'
        worker='/opt/olympiad/bin/python' if benchmark=='olympiad' else 'python'
        command=['docker','run','--rm','--network','none','--read-only','--pids-limit','1024',
                 '--memory',str(config['runtime'].get('pipeline',{}).get('grader_memory_gb',48))+'g',
                 '--cpus',str(config['runtime'].get('pipeline',{}).get('grader_cpus_per_job',8)),'--tmpfs','/tmp:rw,size=8g','--tmpfs','/root/.cache:rw,size=2g',
                 '-e','SELF_CURATE_GRADER_SANDBOX=1','-e','HF_HUB_OFFLINE=1','-e','PYTHONPATH=/app/src',
                 '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=',
                 '--mount',f'type=bind,src={project},dst=/app,readonly',
                 '--mount',f'type=bind,src={assets},dst=/assets,readonly',
                 '--mount',f'type=bind,src={results},dst=/results,readonly',
                 '--mount',f'type=bind,src={grading.resolve()},dst={inside(grading)}',self.grader_images.get(benchmark) or self.bindings['grader_image'],worker,
                 '-m','self_curate.experiments.ordinary.grade','--benchmark',benchmark,'--tasks',inside(tasks),
                 '--predictions',inside(generation/'predictions'),'--output',inside(result)]
        if dataset.get('grader_root'):command+=['--grader-root',inside(dataset['grader_root'])]
        if dataset.get('evalplus_data'):command+=['--evalplus-data',inside(dataset['evalplus_data'])]
        return {'command':command,'output':str(output),'result':str(result),'generation':str(generation),
                'model_identity':model['identity'],'evaluation_started':evaluation_started}

    def finish_evaluation(self,ticket):
        output=Path(ticket['output']);result=Path(ticket['result']);generation=Path(ticket['generation'])
        command=ticket['command'];evaluation_started=ticket['evaluation_started']
        grading_started=time.monotonic()
        from .grader_process import run as run_grader
        if ticket.get('grader_mode') == 'local_python':
            from .lab_if_grader import run as run_grader
            if (self.execution_profile != 'framework_lora_dual4090'
                    or self.bindings.get('grader_mode') != 'local_python'
                    or os.environ.get('DUAL4090_IF_GRADER') != 'local_python'):
                raise ValueError('Local IF grading scope mismatch')
        grader_log=output/'logs'/run_id()/'grader.log';grader_log.parent.mkdir(parents=True,exist_ok=True)
        run_grader(command,grader_log,cancel=getattr(self,'cancel_event',None))
        usage=read(generation/'generation.json')
        cost=output/'evaluation-cost.json'
        write(cost,{'schema':'evaluation-cost-v1','synthetic':False,'model_identity':ticket['model_identity'],
            **({'grader_mode':'local_python'} if ticket.get('grader_mode') == 'local_python' else {}),
            'input_tokens':usage['input_tokens'],'output_tokens':usage['output_tokens'],
            'generation_wall_seconds':usage['wall_seconds'],'summed_request_seconds':usage['summed_request_seconds'],
            'grader_log':str(grader_log.resolve()),'grading_wall_seconds':time.monotonic()-grading_started,
            'evaluation_wall_seconds':time.monotonic()-evaluation_started,'monetary_cost':None,
            'generation_receipt':str((generation/'generation.json').resolve()),
            'generation_receipt_sha256':sha(generation/'generation.json'),
            'wall_scope':'this evaluation attempt including serving startup when required; cached work not charged again'})
        return {'path':str(result.resolve()),'sha256':sha(result),'cost_path':str(cost.resolve()),'cost_sha256':sha(cost)}
    verify_result=MockBackend.verify_result

    def verify_model(self,model):
        nested = model.get('model_ref')
        if isinstance(nested,dict) and nested.get('base_model_id'):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            from self_curate.training.artifacts import checkpoint_fingerprint
            ref=parse_model_ref(nested)
            if model.get('identity')!=ref.model_hash:
                raise ValueError('Saved model identity differs from pinned ModelRef')
            if model.get('model_hash',ref.model_hash)!=ref.model_hash:
                raise ValueError('Saved model_hash differs from pinned ModelRef')
            if model.get('weights_hash',ref.weights_hash)!=ref.weights_hash:
                raise ValueError('Saved model weights_hash differs from pinned ModelRef')
            if model.get('parameterization',ref.parameterization)!=ref.parameterization:
                raise ValueError('Saved model parameterization differs from pinned ModelRef')
            bases={v['model_hash'] for v in self.bindings['models'].values()}
            if ref.parameterization=='lora':
                if ref.weights_hash not in bases or model.get('base_identity',ref.weights_hash)!=ref.weights_hash:
                    raise ValueError('Adapter pinned base identity changed')
                if checkpoint_fingerprint(model['base_path'])[0]!=ref.weights_hash:
                    raise ValueError('Adapter base checkpoint bytes changed')
                if (model.get('adapter_hash',ref.adapter_hash)!=ref.adapter_hash
                        or checkpoint_fingerprint(model['adapter'])[0]!=ref.adapter_hash):
                    raise ValueError('Saved adapter bytes differ from pinned ModelRef')
            else:
                if model.get('base_identity',ref.weights_hash) not in bases:
                    raise ValueError('Full checkpoint root base identity changed')
                if model.get('adapter') or checkpoint_fingerprint(model['base_path'])[0]!=ref.weights_hash:
                    raise ValueError('Saved Full checkpoint differs from pinned ModelRef')
            return
        if model.get('full_checkpoint'):
            root=Path(model['base_path'])
            if model['base_identity'] not in {v['model_hash'] for v in self.bindings['models'].values()}:raise ValueError('Full SFT base identity changed')
            observed=digest({'base_identity':model['base_identity'],'parent_identity':model.get('parent_identity'),'adapter_files':{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}})
            if observed!=model['identity']:raise ValueError('Full checkpoint changed or missing')
        elif model['adapter']:
            root=Path(model['adapter'])
            if model['base_identity'] not in {v['model_hash'] for v in self.bindings['models'].values()}:
                raise ValueError('Adapter base identity changed')
            observed=digest({'base_identity':model['base_identity'],
                'parent_identity':model.get('parent_identity'),
                'adapter_files':{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}})
            if observed!=model['identity']:raise ValueError('Saved model adapter changed')
        else:
            if model['identity'] not in {v['model_hash'] for v in self.bindings['models'].values()}:
                raise ValueError('Saved initial model changed')
