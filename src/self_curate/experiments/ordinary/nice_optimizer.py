"""Immutable named Adam state receipts bound to warmup model/data/config identities."""
import math
from .common import sha,digest


def describe(state):
    import torch
    if not isinstance(state,dict) or not state or not all(isinstance(k,str) for k in state):
        raise ValueError('NICE requires nonempty canonical named Adam state')
    result={}
    for name,value in sorted(state.items()):
        if not isinstance(value,dict) or not all(k in value for k in ('exp_avg','exp_avg_sq','step')):
            raise ValueError('Incomplete Adam state: '+name)
        m,v=value['exp_avg'],value['exp_avg_sq'];step=value['step']
        if not isinstance(m,torch.Tensor) or not isinstance(v,torch.Tensor) or m.shape!=v.shape or m.dtype!=torch.float32 or v.dtype!=torch.float32:
            raise ValueError('Adam moments must have matching shapes and FP32 dtype: '+name)
        if isinstance(step,torch.Tensor):
            if step.numel()!=1:raise ValueError('Invalid Adam step: '+name)
            step=step.item()
        if isinstance(step,bool) or not isinstance(step,(int,float)) or not math.isfinite(step) or step<1 or int(step)!=step:
            raise ValueError('Invalid Adam step: '+name)
        result[name]={'shape':list(m.shape),'exp_avg_dtype':str(m.dtype),'exp_avg_sq_dtype':str(v.dtype),'step':int(step)}
    return result


def load(path):
    import torch
    value=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    if not isinstance(value,dict) or 'state' not in value:raise ValueError('Missing named optimizer state')
    return value['state']


def create(path,model_identity,data_sha256,config_hash):
    metadata=describe(load(path))
    value={'schema':'nice-named-adam-v1','path':str(path),'sha256':sha(path),
           'format':'fsdp2_full_named_state_dict','model_identity':model_identity,
           'warmup_data_sha256':data_sha256,'warmup_config_hash':config_hash,'parameters':metadata}
    value['identity']=digest(value)
    return value


def verify(receipt,model_identity,*,parameters=None,data_sha256=None,config_hash=None):
    if receipt.get('schema')!='nice-named-adam-v1' or receipt.get('format')!='fsdp2_full_named_state_dict' or any(not isinstance(receipt.get(k),str) or not receipt[k] for k in ('model_identity','warmup_data_sha256','warmup_config_hash')) or receipt.get('identity')!=digest({k:v for k,v in receipt.items() if k!='identity'}):
        raise ValueError('Invalid named Adam receipt identity')
    if receipt['model_identity']!=model_identity:raise ValueError('Adam belongs to another warmup model')
    for field,expected in (('warmup_data_sha256',data_sha256),('warmup_config_hash',config_hash)):
        if expected is not None and receipt[field]!=expected:raise ValueError('Adam warmup identity mismatch: '+field)
    if sha(receipt['path'])!=receipt['sha256']:raise ValueError('Warmup optimizer checksum mismatch')
    state=load(receipt['path'])
    if describe(state)!=receipt['parameters']:raise ValueError('Adam parameter metadata changed')
    if parameters is not None:
        actual={n:list(p.shape) for n,p in parameters}
        if actual!={n:m['shape'] for n,m in receipt['parameters'].items()}:
            raise ValueError('Adam named parameter coordinates do not match scoring model')
    return state
