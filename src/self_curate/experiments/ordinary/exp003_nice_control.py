"""Explicit Llama/TACO NICE control; reuse EXP001 numerics, evaluate final only."""
from __future__ import annotations
import argparse
from pathlib import Path
from .common import read, write, digest, run_id
from .exp003_execute import load_plan, runtime_config, verify_initial, worker_gpu_lease
from .backend import ServerBackend
from .gpu_monitor import monitor
from . import nice_experiment


def prepare(matrix_plan, runtime, pool, output, *, control_config='configs/ordinary/exp003_llama_coding_nice_control.json', synthetic=False):
    matrix, config=load_plan(matrix_plan,require_approved=False)
    runtime=read(runtime) if not isinstance(runtime,dict) else runtime
    control_path=Path(control_config).resolve();control=read(control_path)
    if control.get('experiment')!='exp003_llama_old_coding_nice_control' or control.get('model')!='llama8b':
        raise ValueError('Explicit Llama NICE control profile required')
    main=runtime_config(config,runtime,'llama8b')
    if len(main['hardware'].get('gpu_uuids',[]))!=8 or main['training']['world_size']!=8:
        raise ValueError('NICE control needs eight authorized GPUs: warmup global32, two 4-GPU subset lanes global8')
    main.update(experiment=control['experiment'],nice={'config':str(control_path)},approved=config.get('approved') is True and control.get('approved') is True)
    main['training'].pop('recovery_save_steps',None)
    main['training'].update(save_strategy='epoch',save_total_limit=3,save_only_model=False)
    main['runtime'].setdefault('pipeline',{}).update(enabled=True,lanes=2,gpus_per_lane=4)
    main['hardware']['gpu_count']=8
    main['runtime']['pipeline'].pop('lane_gpu_counts',None)
    main['runtime'].setdefault('checkpoint_cleanup',{}).update(enabled=True,preserve_last=False,defer_to_control_complete=True,nice_final_lr_retention='retire_all_after_verified_evaluation')
    plan=nice_experiment.prepare(main,pool,output,synthetic=synthetic)
    plan.update(matrix_plan=str(Path(matrix_plan).resolve()),matrix_plan_hash=matrix['plan_hash'],matrix_runtime=runtime)
    plan['plan_hash']=digest({k:v for k,v in plan.items() if k!='plan_hash'})
    write(Path(output)/'plan.json',plan)
    return plan


def execute(plan_file, bindings, initial_root, output, *, resume=False, gradient_smoke=False, backend=None):
    plan=read(plan_file)
    matrix,config=load_plan(plan['matrix_plan'],require_approved=not plan['synthetic'])
    if matrix['plan_hash']!=plan['matrix_plan_hash']:
        raise ValueError('Parent matrix plan changed')
    backend=backend or ServerBackend(bindings)
    verify_initial(initial_root,matrix,config,plan['matrix_runtime'],bindings,backend)
    # Full plan/source checks must precede any GPU or scoring side effects.
    nice_experiment._check(plan,backend)
    try:
        with worker_gpu_lease(backend,plan['main'],bindings), monitor(backend,plan['main'],Path(output)/'telemetry'/run_id()):
            return nice_experiment.execute(plan_file,backend,output,resume=resume,gradient_smoke=gradient_smoke)
    finally:
        if hasattr(backend,'stop'):backend.stop()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare')
    for key in ('matrix-plan','runtime','pool','output'):q.add_argument('--'+key,required=True)
    q.add_argument('--control-config',default='configs/ordinary/exp003_llama_coding_nice_control.json')
    q.add_argument('--synthetic',action='store_true')
    q=sub.add_parser('run')
    for key in ('plan','bindings','initial-root','output'):q.add_argument('--'+key,required=True)
    q.add_argument('--resume',action='store_true');q.add_argument('--gradient-smoke',action='store_true')
    args=p.parse_args(argv)
    if args.command=='prepare':
        result=prepare(args.matrix_plan,args.runtime,args.pool,args.output,control_config=args.control_config,synthetic=args.synthetic)
        print(result['plan_hash'])
    else:print(execute(args.plan,args.bindings,args.initial_root,args.output,resume=args.resume,gradient_smoke=args.gradient_smoke))


if __name__=='__main__':main()
