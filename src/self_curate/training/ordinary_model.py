"""Full-parameter ordinary SFT model and immutable NICE scoring views."""
def build(job):
    import torch
    from transformers import AutoModelForCausalLM,AutoModelForImageTextToText
    cfg=job['training']
    lora=cfg.get('parameterization')=='lora' or bool(cfg.get('lora'))
    if cfg.get('method')=='lora' or lora:
        from peft import LoraConfig,get_peft_model
        settings=dict(cfg.get('lora') or {})
        cls=AutoModelForImageTextToText if job['loader']=='AutoModelForImageTextToText' else AutoModelForCausalLM
        model=cls.from_pretrained(job['model_path'],local_files_only=True,dtype=torch.bfloat16)
        model.config.use_cache=False
        for p in model.parameters():p.requires_grad_(False)
        parent=job.get('parent_adapter')
        if parent:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,parent,is_trainable=True,
                                            local_files_only=True)
        else:
            model=get_peft_model(model,LoraConfig(
                r=int(settings.get('rank',8)),lora_alpha=int(settings.get('alpha',16)),
                lora_dropout=float(settings.get('dropout',0.0)),bias='none',
                target_modules=list(settings.get('target_modules') or (
                    'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')),
                task_type='CAUSAL_LM'))
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        if not names or any('lora_' not in n for n in names):
            raise ValueError('LoRA attached no adapter-only trainable parameters')
        return model,names
    if cfg.get('method')!='full':raise ValueError('EXP001/NICE require full-parameter models')
    if job['loader']=='AutoModelForImageTextToText' and cfg.get('require_optimized_linear_kernels',True):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from causal_conv1d import causal_conv1d_fn
        if not callable(chunk_gated_delta_rule) or not callable(causal_conv1d_fn):
            raise ValueError('Optimized Qwen3.5 kernels unavailable')
    cls=AutoModelForImageTextToText if job['loader']=='AutoModelForImageTextToText' else AutoModelForCausalLM
    # Full SFT keeps FP32 master parameters/Adam states; FSDP2 forward uses BF16.
    # Independent scoring/rollout workers load a BF16 view, never an optimizer.
    dtype=torch.float32 if cfg.get('method')=='full' and job.get('mode') not in ('gradient','rollout') else torch.bfloat16
    model=cls.from_pretrained(job['model_path'],local_files_only=True,dtype=dtype)
    model.config.use_cache=False
    if cfg.get('method')=='full':
        for p in model.parameters():p.requires_grad_(True)
        return model,[n for n,p in model.named_parameters() if p.requires_grad]
