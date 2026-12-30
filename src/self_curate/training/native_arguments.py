"""CPU-checkable native Trainer argument contract; does not alter job identity."""
import math

REQUIRED = ('epochs','learning_rate','micro_batch_size','gradient_accumulation_steps',
            'gradient_checkpointing','save_strategy','save_total_limit',
            'dataloader_num_workers','warmup_ratio','weight_decay','global_batch_size','max_length')

def bind_manifest_sampler(output, ids, *, resume, parameterization):
    if parameterization!='lora':return
    from pathlib import Path
    from self_curate.experiments.ordinary.common import digest,read
    from self_curate.training.recovery import atomic_json
    path=Path(output)/'training-order-contract.json'
    expected={'schema':'lora-manifest-sampler-v1','sampler':'sequential_manifest_positions',
              'order_hash':digest(ids),'count':len(ids)}
    if path.exists():
        if read(path)!=expected:raise ValueError('LoRA manifest/sampler contract changed')
    elif resume:
        raise ValueError('LoRA checkpoint lacks sequential manifest sampler proof; refusing to relabel old work')
    else:atomic_json(path,expected)

def trainer_arguments(job):
    cfg=job['training'];world=cfg.get('world_size',8);paired=cfg.get('dual4090_ddp') is True
    missing=[k for k in REQUIRED if k not in cfg]
    if missing:raise ValueError('Native training config missing required fields: '+', '.join(missing))
    from self_curate.training.ordinary import validate_batch_geometry
    validate_batch_geometry(cfg,world)
    for key in ('micro_batch_size','gradient_accumulation_steps','global_batch_size','max_length'):
        if type(cfg[key]) is not int or cfg[key]<1:raise ValueError(key+' must be a positive integer')
    workers=cfg['dataloader_num_workers']
    if type(cfg['epochs']) not in (int,float) or not math.isfinite(cfg['epochs']) or cfg['epochs']<=0:
        raise ValueError('epochs must be positive and finite')
    if type(workers) is not int or workers<0:raise ValueError('dataloader_num_workers must be nonnegative integer')
    logging=cfg.get('logging_steps',1)
    if type(logging) not in (int,float) or not math.isfinite(logging) or logging<=0 or (logging>=1 and int(logging)!=logging):
        raise ValueError('logging_steps must be positive steps or a fraction in (0,1)')
    for key in ('learning_rate','warmup_ratio','weight_decay'):
        if type(cfg[key]) not in (int,float) or not math.isfinite(cfg[key]):raise ValueError(key+' must be finite numeric')
    if cfg['learning_rate']<=0 or not 0<=cfg['warmup_ratio']<=1 or cfg['weight_decay']<0:
        raise ValueError('Invalid learning_rate/warmup_ratio/weight_decay')
    optimizer=cfg.get('optimizer','adamw_torch_fused')
    if optimizer=='adamw':optimizer='adamw_torch'
    return dict(output_dir=str(job['output']),num_train_epochs=cfg['epochs'],learning_rate=cfg['learning_rate'],
        per_device_train_batch_size=cfg['micro_batch_size'],gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        bf16=True,gradient_checkpointing=cfg['gradient_checkpointing'] if world==1 or paired else False,
        lr_scheduler_type=cfg.get('lr_scheduler_type','linear'),
        adam_beta1=cfg.get('adam_beta1',.9),adam_beta2=cfg.get('adam_beta2',.999),adam_epsilon=cfg.get('adam_epsilon',1e-8),
        max_grad_norm=cfg.get('max_grad_norm',1.0),fsdp=world>1 and not paired,
        fsdp_config={'version':2,'reshard_after_forward':cfg.get('fsdp_reshard_after_forward',False),
            'auto_wrap_policy':'TRANSFORMER_BASED_WRAP','state_dict_type':'FULL_STATE_DICT',
            'cpu_ram_efficient_loading':False,'activation_checkpointing':cfg['gradient_checkpointing']} if world>1 and not paired else None,
        **({'ddp_find_unused_parameters':False} if paired else {}),
        save_strategy=cfg['save_strategy'],save_total_limit=cfg['save_total_limit'],save_only_model=False,
        optim=optimizer,dataloader_pin_memory=True,dataloader_persistent_workers=workers>0,
        logging_steps=logging,report_to='none',seed=job['seed'],data_seed=job['seed'],
        warmup_steps=cfg['warmup_ratio'],weight_decay=cfg['weight_decay'],dataloader_drop_last=False,
        train_sampling_strategy='sequential' if paired or cfg.get('parameterization')=='lora' else 'group_by_length',
        include_num_input_tokens_seen='non_padding',length_column_name='length',dataloader_num_workers=workers,
        dataloader_prefetch_factor=cfg.get('dataloader_prefetch_factor',2) if workers else None,
        remove_unused_columns=False)
