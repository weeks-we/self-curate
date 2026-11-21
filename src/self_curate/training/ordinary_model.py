"""Full-parameter ordinary SFT model and immutable NICE scoring views."""
def build(job):
    import torch
    from transformers import AutoModelForCausalLM,AutoModelForImageTextToText
    cfg=job['training']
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
