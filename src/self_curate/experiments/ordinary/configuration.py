"""Validate executable configuration against supported ordinary/NICE code paths."""
import math


def integer(value,label,minimum=1):
    if isinstance(value,bool) or not isinstance(value,int) or value<minimum:
        raise ValueError('Invalid '+label)


def positive(value,label):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
        raise ValueError('Invalid '+label)


def ordinary(cfg):
    if type(cfg.get('approved')) is not bool:raise ValueError('approved must be a JSON boolean')
    t=cfg['training'];e=cfg['evaluation'];h=cfg['hardware']
    for key in ('epochs','world_size','micro_batch_size','gradient_accumulation_steps','global_batch_size',
                'max_length','logging_steps','pad_to_multiple_of'):
        integer(t[key],'training.'+key)
    if t['method']=='full' and t.get('epochs_by_method')!={'full':1,'random05':3,'random10':2,'random20':2,'random30':2}:raise ValueError('EXP001 per-method epochs changed')
    integer(t['dataloader_num_workers'],'dataloader workers',0)
    if t['world_size'] not in (1,2,4,8) or h['gpu_count']!=8:raise ValueError('Host needs eight GPUs; training groups support one/two/four/eight')
    ids=h['gpu_uuids']
    if cfg['approved'] and (len(ids)!=8 or len(set(ids))!=8 or not all(isinstance(v,str) and v.startswith('GPU-') for v in ids)):
        raise ValueError('Approved real config needs eight distinct GPU UUIDs')
    runtime=cfg['runtime']
    if runtime['execution']!='server' or runtime['offline'] is not True or runtime['automatic_parameter_changes'] is not False or runtime['require_server_smoke'] is not True:
        raise ValueError('Server/offline/frozen-parameter/preflight settings are required')
    if t['method']!='full' or t['fsdp']!=('none' if t['world_size']==1 else 'native_transformers_fsdp2') or t['bf16'] is not True:
        raise ValueError('Full SFT requires no FSDP for one GPU and native FSDP2 for multiple GPUs')
    if t.get('master_parameter_dtype')!='float32' or t.get('forward_dtype')!='bfloat16':raise ValueError('Full SFT requires FP32 masters/BF16 forward')
    if t['packing'] is not False or t['length_grouping'] is not True:
        raise ValueError('Packing/ungrouped sampling are not implemented in this experiment')
    if t['save_strategy']!='epoch' or t['save_only_model'] is not False or t['save_total_limit']<3:
        raise ValueError('Retain native epoch checkpoints until branch evaluation completes')
    if t['max_length']%t['pad_to_multiple_of']:
        raise ValueError('Max length must align with padding multiple')
    if t.get('lora_rank',0)>64:raise ValueError('Current vLLM adapter service caps rank at64')
    if t['global_batch_size']!=t['world_size']*t['micro_batch_size']*t['gradient_accumulation_steps']:
        raise ValueError('Global batch differs from world times micro times accumulation')
    positive(t['learning_rate'],'default learning rate')
    rates=t.get('learning_rates') or [t['learning_rate']]
    for rate in rates:positive(rate,'shared learning rate')
    if len(set(rates))!=len(rates):raise ValueError('Duplicate learning rates')
    if cfg.get('nice',{}).get('enabled') and len(rates)!=2:
        raise ValueError('Integrated NICE requires exactly two shared learning rates')
    for key in ('replicas','tensor_parallel_size','max_num_seqs_per_replica','max_model_len','max_tokens','math_max_tokens'):
        integer(e[key],'evaluation.'+key)
    if e['replicas']!=8 or e['tensor_parallel_size']!=1:raise ValueError('Use eight single-GPU replicas')
    if e['temperature']!=0 or e['top_p']!=1 or e['thinking'] is not False:
        raise ValueError('Greedy non-thinking final evaluation is frozen')
    if max(e['max_tokens'],e['math_max_tokens'])>=e['max_model_len']:
        raise ValueError('Generation budget must leave input context')
    from .evaluation import resolve_protocol
    if e.get('benchmark_budgets'):
        expected={b for values in e['benchmarks'].values() for b in values}
        if set(e['benchmark_budgets'])!=expected:raise ValueError('Benchmark budget registry is incomplete or unknown')
        for benchmark in expected:resolve_protocol(e,benchmark)
    if not 0<e['gpu_memory_utilization']<1:raise ValueError('Invalid vLLM memory fraction')
    if cfg.get('nice',{}).get('enabled') and cfg['nice'].get('order')!='after_ordinary_baseline_training_and_evaluation':
        raise ValueError('Integrated NICE executes after ordinary training and evaluation')
    if e.get('report_all_saved_epochs') is not True:raise ValueError('All saved epochs must be reported')
    if runtime.get('initial_evaluation_order')!='before_any_formal_training':raise ValueError('Initial must be evaluated once before any formal training')
    if runtime.get('initial_replicas')!=8:raise ValueError('Initial must use all eight single-GPU replicas')
    monitor=runtime.get('gpu_monitor',{})
    if monitor.get('enabled') is not True or monitor.get('required_at_start') is not True:raise ValueError('GPU monitoring must be enabled and verified at startup')
    positive(monitor.get('interval_seconds'),'GPU sampling interval')
    pipeline=runtime.get('pipeline',{})
    if t['method']=='full' and not pipeline.get('enabled'):raise ValueError('EXP001 full-SFT requires the guarded two-lane checkpoint lifecycle')
    if not pipeline.get('enabled') and t['world_size']!=8:
        raise ValueError('Four-GPU training requires the explicit two-lane scheduler')
    if pipeline.get('enabled'):
        if 'server_layout_alternative' in pipeline:raise ValueError('Select a layout explicitly using top-level lanes/lane_gpu_counts before freezing')
        widths=pipeline.get('lane_gpu_counts')
        if widths is None:
            widths=[pipeline['gpus_per_lane']]*pipeline['lanes']
            if pipeline['gpus_per_lane']!=t['world_size']:raise ValueError('Uniform lane/training geometry mismatch')
        if len(widths)!=pipeline['lanes'] or any(type(v) is not int or v not in (1,2,4) for v in widths) or sum(widths)!=h['gpu_count']:
            raise ValueError('Pipeline must partition all host GPUs into disjoint supported groups')
        if any(t['global_batch_size']%(w*t['micro_batch_size']) for w in widths):
            raise ValueError('Every lane must preserve integer accumulation and the fixed global batch')
        integer(pipeline['cpu_grading_workers'],'CPU grader workers')
    return cfg


def nice(main,cfg):
    extension = main.get('experiment') == 'exp003_llama_old_coding_nice_control'
    supported = ('llama8b',) if extension else ('qwen9b','qwen3_4b')
    if main.get('model') not in supported or cfg['model']!=main['model'] or cfg['domain']!='coding':
        raise ValueError('NICE needs the main experiment model and coding domain')
    if cfg['selection']!='bottom_and_top_no_middle' or cfg['learning_rates_from']!='exp001.training.learning_rates':
        raise ValueError('NICE selection/LR source mismatch')
    if cfg['seed']!=main['seed']:raise ValueError('NICE and main sampling seed differ')
    integer(cfg['rollouts_per_task'],'NICE MC samples')
    if cfg['rollouts_per_task']!=20:raise ValueError('EXP002 NICE requires exactly 20 rollouts per task')
    if cfg['tasks']!=20 or cfg['rollouts_per_task']!=20:raise ValueError('Formal EXP001 NICE requires 20 tasks x 20 rollouts = 400')
    if type(cfg.get('rollout_count_confirmed')) is not bool:raise ValueError('Explicit rollout confirmation flag required')
    t={**main['training'],**cfg['training_overrides']};s=cfg['score'];r=cfg['rollout'];e=cfg['evaluation'];b=cfg['gradient_smoke']
    if t.get('lora_rank',0)>64 or t['world_size'] not in (4,8) or t['bf16'] is not True or t['packing'] is not False or t['length_grouping'] is not True:
        raise ValueError('Unsupported NICE adapter/distributed/data configuration')
    if t['epochs']!=1 or t['global_batch_size']!=8 or t['micro_batch_size']*t['world_size']*t['gradient_accumulation_steps']!=8:
        raise ValueError('NICE one epoch/effective batch8 mismatch')
    fractions=[1.0] if extension else [1/3,2/3,1.0]
    if cfg['checkpoint_fractions']!=fractions or t['save_at_fractions']!=fractions:
        raise ValueError('NICE three progress schedules differ')
    if t['save_strategy']!='no' or t['save_only_model'] is not False or t['save_total_limit']<3:
        raise ValueError('NICE uses custom native progress saves, not epoch saves')
    if t['loss_reduction']!='sample_mean' or t.get('lora_dropout',0)!=0:
        raise ValueError('NICE requires sample mean and zero dropout')
    if s['adam_epsilon']!=t['adam_epsilon']:raise ValueError('NICE Adam epsilon differs from warmup SFT')
    if s.get('gradient_clipping') is not False or s.get('adam_bias_correction') is not False or s.get('adam_epsilon_placement')!='inside_sqrt' or s.get('projection')!='count_sketch_streaming':raise ValueError('Unsupported NICE Adam/projection convention')
    positive(s['adam_epsilon'],'NICE epsilon')
    integer(s['projection_dimension'],'projection dimension');integer(s['projection_seed'],'projection seed',0)
    if s['projection_seed']>=2**64:raise ValueError('Projection seed exceeds uint64')
    if s['optimizer_step'] is not False or s['candidate_reduction']!='assistant_token_mean' or s['target_reduction']!='generated_token_sum_reward_divided_by_M':
        raise ValueError('NICE gradient formula mismatch')
    if s['zero_target']!='retain_zero_subtasks_in_fixed_20_task_set':raise ValueError('Keep the fixed20 task set including zero targets')
    if r['engine']!='local_huggingface_exact_token_ids' or r['thinking'] is not False or (r['temperature'],r['top_p'],r['top_k'])!=(1.2,.95,50):
        raise ValueError('NICE exact HF rollout sampling protocol mismatch')
    integer(r['max_new_tokens'],'NICE output budget');integer(r['max_model_len'],'NICE context')
    if t['max_length']+r['max_new_tokens']>r['max_model_len']:raise ValueError('NICE context cannot cover admitted input plus output')
    if s.get('subtask_aggregation')!='max':raise ValueError('Each NICE development question is a subtask; max aggregation required')
    warm=cfg.get('warmup',{})
    if warm.get('enabled') and (warm['epochs']!=4 or warm['candidate_fraction']!=.2 or warm['scoring_checkpoints']!='last_only' or warm['reset_selected_training_to_base'] is not True):raise ValueError('Unsupported NICE warmup protocol')
    checkpoint_mode = 'final_only' if extension else 'all_three_progress_points'
    if e['benchmarks']!=main['evaluation']['benchmarks']['coding'] or e['checkpoints']!=checkpoint_mode or e['task_set']!='same_20_development_tasks_diagnostic_only' or e['checkpoint_selection']!='none_report_all_final_primary':
        raise ValueError('NICE evaluation scope disagrees with implemented workflow')
    if b['train'] is not False or b['evaluate'] is not False or b['reward']!='unit_weight_for_backward_probe_not_task_success' or b['rollouts_per_task']!=1:
        raise ValueError('B must remain a unit-weight backward-only probe')
    for key in ('tasks','candidates','max_new_tokens'):integer(b[key],'gradient_smoke.'+key)
    if b['tasks']>20 or b['candidates']>3000 or b['max_new_tokens']>r['max_new_tokens']:
        raise ValueError('Gradient smoke exceeds formal bounds')
    return cfg
