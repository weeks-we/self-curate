"""Frozen matrix execution with a global Initial gate and branch-scoped leases."""
from __future__ import annotations
import argparse
import copy
import json
from contextlib import contextmanager, ExitStack
from pathlib import Path
from .backend import ServerBackend
from .common import digest, read, sha, write, run_id, event
from .sampling_metrics import evaluate as evaluate_samples
from .gpu_monitor import monitor
from self_curate.training.recovery import lease


@contextmanager
def worker_gpu_lease(backend, runtime, bindings):
    """Reserve each UUID across workers before the check-idle/startup race."""
    if backend.kind!='real':
        yield
        return
    source=read(bindings) if not isinstance(bindings,dict) else bindings
    ids=runtime['hardware']['gpu_uuids']
    if not ids or len(set(ids))!=len(ids) or any(not uid.startswith('GPU-') for uid in ids):
        raise ValueError('Distinct authorized worker GPU UUIDs required')
    root=Path(source['run_root'])/'gpu-leases'
    with ExitStack() as stack:
        for uid in sorted(ids):stack.enter_context(lease(root/(digest(uid)+'.lock')))
        yield


def load_plan(path, *, require_approved=True):
    plan = read(path)
    if plan.get("schema") != "ordinary-exp003-training-plan-v1" or plan.get("plan_hash") != digest({k:v for k,v in plan.items() if k != "plan_hash"}):
        raise ValueError("Training plan identity changed")
    config = read(plan["config"])
    if digest(config) != plan["config_hash"] or (require_approved and config.get("approved") is not True):
        raise ValueError("Frozen configuration changed or is not approved")
    if plan.get("missing_pools"):
        raise ValueError("Missing prepared pools: " + str(plan["missing_pools"]))
    from .workflow import code_hash
    if plan.get('source_code_hash')!=code_hash():
        raise ValueError('Source code differs from frozen matrix plan; preserve old run/code, never replace the receipt hash')
    return plan, config


def preflight(plan_path, bindings, runtime, output):
    """CPU-only validation; never load weights or allocate a cluster task."""
    plan, config=load_plan(plan_path,require_approved=False)
    runtime=read(runtime) if not isinstance(runtime,dict) else runtime
    binding=read(bindings) if not isinstance(bindings,dict) else bindings
    missing=[]
    for model in sorted({j['model'] for j in plan['branches']}):
        cfg=runtime_config(config,runtime,model)
        if model not in binding.get('models',{}):missing.append('models.'+model)
        else:
            asset=binding['models'][model]
            if not Path(asset.get('path','__missing__')).is_dir() or not asset.get('model_hash'):
                missing.append('model_asset.'+model)
            meta=config['models'][model]
            if asset.get('repo')!=meta['hf'] or asset.get('revision')!=meta['revision']:
                missing.append('model_revision.'+model)
    for bs in config['benchmarks'].values():
        for benchmark in bs:
            asset=binding.get('benchmarks',{}).get(benchmark,{})
            if not asset.get('path') or not Path(asset['path']).is_file() or sha(asset['path'])!=asset.get('sha256'):
                missing.append('benchmark.'+benchmark)
    for job in plan['branches']:
        if not job.get('data') or not Path(job['data']).is_file() or sha(job['data'])!=job.get('data_sha256'):
            missing.append('selection.'+job['job_id'])
    ids=runtime['hardware'].get('gpu_uuids',[])
    world=runtime['training'].get('world_size',1)
    if len(ids)!=world or len(set(ids))!=world or any(not x.startswith('GPU-') for x in ids):
        missing.append('gpu_uuid_geometry')
    if runtime['evaluation'].get('replicas')!=len(ids) or runtime['evaluation'].get('tensor_parallel_size')!=1:
        missing.append('single_gpu_replica_geometry')
    report={'schema':'ordinary-matrix-preflight-v1','plan_hash':plan['plan_hash'],
            'approved':config.get('approved') is True,'missing':sorted(set(missing)),
            'note':'CPU artifact checks only; no CUDA, official grader or cluster acceptance claimed'}
    Path(output).mkdir(parents=True,exist_ok=True);write(Path(output)/'preflight.json',report)
    if missing:raise ValueError('Preflight blocked: '+str(report['missing']))
    return report


def runtime_config(config, runtime, model, job=None):
    value = copy.deepcopy(config)
    required = ("hardware", "evaluation", "runtime")
    if any(k not in runtime for k in required):
        raise ValueError("Runtime needs hardware, evaluation and runtime settings")
    value.update({k:copy.deepcopy(runtime[k]) for k in required})
    if config.get('sampling_metrics',{}) != value['evaluation'].get('sampling_metrics',{}):
        raise ValueError('Runtime sampling protocol differs from frozen research config')
    value["model"] = model
    meta = config["models"][model]
    value["evaluation"].update(model_family=meta["family"], served_model_name="target-"+model)
    # Benchmark generation is plain chat, never agent tool execution.
    value['evaluation']['enable_tool_calling']=False
    value["training"].update(runtime.get("training", {}))
    if job:
        value["training"].update(epochs=job["epochs"], learning_rate=job["learning_rate"],
                                 retain_last_epoch_only=(job["data_kind"] == "old"))
    interval=int(runtime.get('recovery_save_steps',50))
    if interval<1:raise ValueError('Recovery save interval must be positive')
    value['training'].update(recovery_save_steps=interval,save_strategy='no',save_total_limit=None)
    value["training"]["method"] = "full"
    from self_curate.training.supervision import training_config
    value["training"] = training_config(value["training"])
    from self_curate.training.ordinary import validate_batch_geometry
    validate_batch_geometry(value["training"], value["training"].get("world_size", 1))
    # Research choices cannot be silently overridden by hardware bindings.
    for key in ("global_batch_size", "max_length", "weight_decay", "warmup_ratio", "supervision_policy", "lr_scheduler_type", "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm", "parameter_scope", "master_parameter_dtype", "forward_dtype"):
        if value["training"][key] != config["training"][key]:
            raise ValueError("Runtime changed frozen training setting: "+key)
    if any(b not in value["evaluation"].get("benchmark_budgets", {}) for bs in config["benchmarks"].values() for b in bs):
        raise ValueError("Runtime must bind every benchmark token budget")
    from .sampling_metrics import protocol
    for bs in config['benchmarks'].values():
        for benchmark in bs:protocol(value,benchmark)
    return value


def evaluation_identity(evaluation):
    """Decoding/scoring identity, independent of worker concurrency and GPU layout."""
    result=copy.deepcopy(evaluation)
    for key in ('replicas','tensor_parallel_size','max_num_seqs_per_replica','gpu_memory_utilization',
                'max_num_batched_tokens','enable_chunked_prefill','served_model_name'):
        result.pop(key,None)
    return result


def validate_model_bindings(config, bindings):
    for key,meta in config['models'].items():
        asset=bindings.get('models',{}).get(key,{})
        if asset.get('repo')!=meta['hf'] or asset.get('revision')!=meta['revision'] or asset.get('loader')!='AutoModelForCausalLM':
            raise ValueError('Model repo/revision binding differs: '+key+'; rebuild new-profile server bindings, never relabel an old receipt')


def gate_identity(plan, config, runtime, bindings):
    source = read(bindings) if not isinstance(bindings, dict) else bindings
    return digest({"plan":plan["plan_hash"], "models":source["models"],
                   "benchmarks":source["benchmarks"], "evaluation":evaluation_identity(runtime["evaluation"]),
                   "grader_images":source.get('grader_images'),"grader_image":source.get('grader_image'),
                   "asset_seal_hash":source.get('asset_seal_hash'),
                   "matrix":config["benchmarks"]})


def verify_result(backend, value):
    backend.verify_result(value)
    for child in value.get('components', []):
        verify_result(backend, child)


def initial(plan_path, bindings, output, *, runtime, resume=False, backend=None):
    plan, config = load_plan(plan_path)
    runtime = read(runtime) if not isinstance(runtime, dict) else runtime
    backend = backend or ServerBackend(bindings)
    if backend.kind=='real':validate_model_bindings(config,read(bindings) if not isinstance(bindings,dict) else bindings)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    identity = gate_identity(plan, config, runtime, bindings)
    with worker_gpu_lease(backend,runtime,bindings), lease(output/"initial.lock"), monitor(backend, runtime_config(config,runtime,sorted(config["models"])[0]), output/"telemetry"/run_id()):
        marker = output/"initial-state.json"
        state = read(marker) if marker.exists() else {"identity":identity,"run_id":run_id(),"backend_kind":backend.kind,"results":{}}
        if state["identity"] != identity or state.get('backend_kind')!=backend.kind or (marker.exists() and not resume):
            raise ValueError("Initial changed or output exists; use matching resume")
        session = output/"sessions"/run_id(); event(session,"initial_start",run_id=state["run_id"])
        write(marker,state)
        try:
            for model in sorted({j["model"] for j in plan["branches"]}):
                cfg = runtime_config(config,runtime,model)
                base = backend.initial(cfg)
                for domain, benchmarks in config["benchmarks"].items():
                    job = next(j for j in plan["branches"] if j["model"]==model and j["domain"]==domain)
                    for benchmark in benchmarks:
                        key=model+"/"+benchmark
                        if key in state["results"]:
                            verify_result(backend,state["results"][key]); continue
                        result=evaluate_samples(backend,job,cfg,base,benchmark,output/model/domain,resume=resume)
                        verify_result(backend,result); state["results"][key]=result;write(marker,state)
            write(output/"complete.json",{**state,"schema":"ordinary-matrix-initial-v2","complete":True})
        finally:
            backend.stop(); event(session,"initial_exit",run_id=state["run_id"])
    return state


def verify_initial(path, plan, config, runtime, bindings, backend):
    saved=read(Path(path)/"complete.json")
    expected={m+"/"+b for m in {j["model"] for j in plan["branches"]} for bs in config["benchmarks"].values() for b in bs}
    if saved.get("identity")!=gate_identity(plan,config,runtime,bindings) or saved.get('backend_kind')!=backend.kind or saved.get("complete") is not True or set(saved.get("results",{}))!=expected:
        raise ValueError("All three-model Initial results must be verified before SFT")
    for result in saved["results"].values():verify_result(backend,result)


def execute(plan_path, bindings, output, *, runtime, initial_root, resume=False,
            models=(), domains=(), data=None, job_ids=(), shard_index=0, shard_count=1,
            backend=None):
    plan,config=load_plan(plan_path)
    runtime=read(runtime) if not isinstance(runtime,dict) else runtime
    backend=backend or ServerBackend(bindings)
    if backend.kind=='real':validate_model_bindings(config,read(bindings) if not isinstance(bindings,dict) else bindings)
    verify_initial(initial_root,plan,config,runtime,bindings,backend)
    if not 0<=shard_index<shard_count:raise ValueError("Invalid worker shard")
    selected=[j for j in plan["branches"] if (not models or j["model"] in models)
              and (not domains or j["domain"] in domains) and (not data or j["data_kind"]==data)
              and (not job_ids or j["job_id"] in job_ids)]
    selected=[j for j in selected if int(j["job_id"],16)%shard_count==shard_index]
    if not selected:raise ValueError("Worker has no assigned jobs")
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    results={}
    telemetry=monitor(backend,runtime_config(config,runtime,selected[0]["model"]),root/"telemetry"/run_id())
    with worker_gpu_lease(backend,runtime,bindings), telemetry:
      try:
        for job in selected:
            key=job["job_id"]; folder=root/(plan['run_id']+'-'+key);folder.mkdir(exist_ok=True)
            with lease(folder/"branch.lock"):
                cfg=runtime_config(config,runtime,job["model"],job)
                binding=read(bindings) if not isinstance(bindings,dict) else bindings
                frozen=digest({"plan":plan["plan_hash"],"job":job,"config":cfg,"bindings":binding,'backend_kind':backend.kind})
                marker=folder/"state.json"
                state=read(marker) if marker.exists() else {"identity":frozen,"run_id":run_id(),"evaluations":{},"model":None,"complete":False}
                if state["identity"]!=frozen or (marker.exists() and not resume):raise ValueError("Branch identity changed or resume not requested")
                session=folder/"sessions"/run_id();event(session,"branch_start",run_id=state["run_id"],job_id=key)
                write(marker,state)
                if sha(job["data"])!=job["data_sha256"]:raise ValueError("Selection bytes changed")
                if not state["complete"]:
                    if state["model"] is None:
                        native=folder/"training"/"job.json"
                        model=backend.train(job,cfg,folder,resume=bool(native.exists()))
                        state["model"]=model;write(marker,state)
                    model=state["model"]
                    if not (folder/'checkpoint-retirement.json').exists() and hasattr(backend,"verify_model"):
                        backend.verify_model(model)
                    stages={s["epoch"]:s for s in model["epoch_checkpoints"]}
                    for epoch in job["eval_epochs"]:
                        if epoch not in stages:raise ValueError("Missing checkpoint epoch")
                        for benchmark in job["benchmarks"]:
                            node=str(epoch)+"/"+benchmark
                            if node not in state["evaluations"]:
                                value=evaluate_samples(backend,job,cfg,stages[epoch]["model"],benchmark,folder/("epoch-"+str(epoch)),resume=resume)
                                verify_result(backend,value);state["evaluations"][node]=value;write(marker,state)
                    expected=[str(e)+"/"+b for e in job["eval_epochs"] for b in job["benchmarks"]]
                    if set(state["evaluations"])!=set(expected):raise ValueError("Incomplete branch evaluations")
                    for value in state["evaluations"].values():verify_result(backend,value)
                    backend.stop()
                    if runtime.get("retire_checkpoints",False):
                        from .checkpoint_lifecycle import retire
                        state["retirement"]=retire(folder,{"model":model,"evaluations":state["evaluations"]},backend,expected)
                    state["complete"]=True;write(marker,state)
                else:
                    expected={str(e)+'/'+b for e in job['eval_epochs'] for b in job['benchmarks']}
                    if set(state['evaluations'])!=expected:raise ValueError('Completed branch is missing required evaluations')
                    for value in state["evaluations"].values():verify_result(backend,value)
                    if state.get("retirement"):
                        receipt=state["retirement"]
                        if sha(receipt["path"])!=receipt["sha256"]:raise ValueError("Retirement receipt changed")
                        retired=read(receipt['path'])
                        if retired.get('status')!='retired' or retired.get('model_identity')!=state['model']['identity'] or retired.get('evaluation_hash')!=digest(state['evaluations']):
                            raise ValueError('Retirement receipt is not bound to this completed branch')
                    elif hasattr(backend,"verify_model"):backend.verify_model(state["model"])
                results[key]=str(marker.resolve());event(session,"branch_complete",run_id=state["run_id"],job_id=key)
      finally:backend.stop()
    return {"plan_hash":plan["plan_hash"],"branches":results}


def main(argv=None):
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest="command",required=True)
    for name in ("initial","run","preflight"):
        p=subs.add_parser(name)
        for flag in ("plan","bindings","output","runtime"):p.add_argument("--"+flag,required=True)
        if name!='preflight':p.add_argument("--resume",action="store_true")
        if name=="run":
            p.add_argument("--initial-root",required=True)
            for flag in ("models","domains","job-ids"):p.add_argument("--"+flag,action="append",default=[])
            p.add_argument("--data",choices=("old","new"))
            p.add_argument("--shard-index",type=int,default=0);p.add_argument("--shard-count",type=int,default=1)
    args=vars(parser.parse_args(argv));command=args.pop("command"); args["plan_path"]=args.pop("plan")
    fn={'initial':initial,'run':execute,'preflight':preflight}[command]
    print(json.dumps(fn(**{k.replace("-","_"):v for k,v in args.items()}),ensure_ascii=False))


if __name__=="__main__":main()
