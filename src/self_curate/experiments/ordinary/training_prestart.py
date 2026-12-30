"""Explicit proof of the observed argument-construction failure before Trainer."""
import os
from pathlib import Path
from .common import digest,read,sha

NAME='pretrain-retry.json'
CONSUMED='pretrain-retry-consumed.json'

def proof(round_dir, log):
    rd=Path(round_dir).resolve();native=rd/'training';log=Path(log).resolve()
    if not log.is_relative_to(rd/'logs') or log.name!='train.log':
        raise ValueError('Failure log must belong to this frozen round')
    if 'KeyError: \'logging_steps\'' not in log.read_text(encoding='utf8',errors='replace'):
        raise ValueError('Not the recognized pre-Trainer logging_steps failure')
    if (rd/CONSUMED).exists():raise ValueError('Pre-Trainer retry already consumed')
    attempt=read(log.parent/'attempt.json')
    pid=attempt.get('pid')
    if type(pid) is not int or pid<=0:raise ValueError('Failure attempt lacks process identity')
    if os.name=='nt':
        import ctypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x1000,False,pid)
        if handle:
            code=ctypes.c_ulong()
            kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
            ok=kernel.GetExitCodeProcess(handle,ctypes.byref(code))
            kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(handle)
            if not ok:raise ValueError('Cannot verify failed process exit')
            if code.value==259:raise ValueError('Recorded training process still exists; do not recover live work')
        elif ctypes.get_last_error()!=87:raise ValueError('Cannot verify failed process exit')
    else:
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        except OSError as exc:raise ValueError('Cannot verify failed process exit') from exc
        else:raise ValueError('Recorded training process still exists; do not recover live work')
    job=read(rd/'training-job.json');identity={k:v for k,v in job.items() if k!='output'}
    if job.get('approved') is not True or job.get('training',{}).get('parameterization')!='lora':
        raise ValueError('Recovery is restricted to approved LoRA jobs')
    if Path(job['output']).resolve()!=native or read(native/'job.json')!=identity:
        raise ValueError('Native job identity/output changed')
    if sha(job['data'])!=job['data_sha256']:raise ValueError('Selected training data changed')
    if attempt.get('job_hash')!=digest(identity):raise ValueError('Failure attempt belongs to another job')
    if (native/'complete.json').exists() or any(native.glob('checkpoint-*')):
        raise ValueError('Training/checkpoint exists; use strict optimizer resume')
    for name in ('trainer_state.json','optimizer.pt','scheduler.pt','training-cost.json'):
        if (native/name).exists():raise ValueError('Training-state evidence exists; refuse fresh retry')
    events=[native/'events.jsonl',*native.glob('ranks/*/events.jsonl')]
    forbidden={'train_session_start','train_progress_start','train_step_progress','checkpoint_cost','consumed_work','train_session_exit'}
    import json
    for p in events:
        if p.is_file():
            for line in p.read_text(encoding='utf8').splitlines():
                row=json.loads(line)
                if row.get('event') in forbidden or row.get('step',0)>0:
                    raise ValueError('Training consumption/update evidence exists')
    if any(native.glob('ranks/*/consumption/*.json')):
        raise ValueError('Consumption evidence exists; refuse fresh retry')
    return {'schema':'framework-pretrainer-retry-v1','round_dir':str(rd),
            'job_hash':digest(identity),'log':str(log),'log_sha256':sha(log),
            'attempt_sha256':sha(log.parent/'attempt.json'),'attempt_pid':pid,
            'reason':'logging_steps_argument_failure_before_Trainer',
            'preserve_all_existing_artifacts':True}

def validated_retry(spec):
    rd=Path(spec['output']).resolve().parent;path=rd/NAME
    if not path.exists():return None
    saved=read(path);body={k:v for k,v in saved.items() if k!='hash'}
    if saved.get('hash')!=digest(body):
        raise ValueError('Pre-Trainer recovery proof changed')
    if (rd/CONSUMED).exists():
        if read(rd/CONSUMED).get('proof_hash')!=saved['hash']:
            raise ValueError('Consumed pre-Trainer proof binding changed')
        return None  # ordinary checkpoint recovery, never another fresh retry
    if proof(rd,body['log'])!=body:raise ValueError('Pre-Trainer recovery proof changed')
    if body['job_hash']!=digest({k:v for k,v in spec.items() if k!='output'}):
        raise ValueError('Recovery spec differs from failed native job')
    return {'status':'pretrainer_failed','checkpoint':None,'proof_hash':saved['hash']}
