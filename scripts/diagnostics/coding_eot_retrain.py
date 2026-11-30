"""Run only the authorized Coding Random5 EOS-supervision retraining branch.

Two invocations (one per LR) use disjoint four-GPU groups. No retirement path.
"""
import argparse
import copy
from pathlib import Path

from self_curate.experiments.ordinary.backend import ServerBackend
from self_curate.experiments.ordinary.common import read, sha, digest, rows, run_id
from self_curate.experiments.ordinary.workflow import code_hash
from self_curate.training.recovery import atomic_json, lease
from self_curate.training.supervision import training_config

BENCHMARKS = ['livecodebench', 'humaneval_plus', 'mbpp_plus', 'bigcodebench']


def prepare(plan_file, bindings_file, output, lr, gpu_uuids):
    plan_file, output = Path(plan_file).resolve(), Path(output).resolve()
    old = read(plan_file)
    if old.get('plan_hash') != digest({k: v for k, v in old.items() if k != 'plan_hash'}):
        raise ValueError('Original plan checksum mismatch')
    if old.get('synthetic') or not old['config'].get('approved'):
        raise ValueError('Require the original approved real EXP001 plan')
    if output.is_relative_to(plan_file.parent) or plan_file.parent.is_relative_to(output):
        raise ValueError('Use an independent output directory outside the original plan tree')
    if lr not in (5e-6, 1e-5):
        raise ValueError('Only LR 5e-6 / 1e-5 are authorized')
    if len(gpu_uuids) != 4 or len(set(gpu_uuids)) != 4 or not all(x.startswith('GPU-') for x in gpu_uuids):
        raise ValueError('Supply four distinct authorized GPU UUIDs per branch')
    jobs = [j for j in old['jobs'] if j['domain'] == 'coding' and j['method'] == 'random05']
    if len(jobs) != 2 or {j['learning_rate'] for j in jobs} != {5e-6, 1e-5}:
        raise ValueError('Original plan must contain both Coding Random5 branches')
    if len({(j['data_sha256'], j['count'], j['seed'], j['pool_sha256']) for j in jobs}) != 1:
        raise ValueError('Original dual-LR Random5 subsets differ')
    job = copy.deepcopy(next(j for j in jobs if j['learning_rate'] == lr))
    if sha(job['data']) != job['data_sha256'] or job['seed'] != 42 or job.get('preview') or not job.get('tokenized'):
        raise ValueError('Frozen Random5 data/seed/admission identity mismatch')
    data = list(rows(job['data']))
    if len(data) != job['count'] or len({r['id'] for r in data}) != len(data) or [r['id'] for r in data] != job['ids']:
        raise ValueError('Frozen Random5 count/order mismatch')
    cfg = copy.deepcopy(old['config'])
    if cfg['model'] != 'qwen9b' or cfg['training']['method'] != 'full':
        raise ValueError('Require Qwen3.5-9B full-parameter SFT')
    if cfg['seed'] != 42 or cfg['training'].get('max_length') != 8192:
        raise ValueError('Require original seed42 and max_length8192')
    cfg['training'] = training_config(cfg['training'])
    cfg['training'].update(learning_rate=lr, epochs=3, world_size=4,
        micro_batch_size=2, gradient_accumulation_steps=4, global_batch_size=32,
        save_strategy='epoch', save_total_limit=3, save_only_model=False)
    if cfg['training'].get('uds') or cfg['training'].get('save_at_fractions') or cfg['training'].get('retain_last_epoch_only'):
        raise ValueError('Online/progress/last-only training is outside this task')
    cfg['hardware'].update(gpu_uuids=gpu_uuids, gpu_count=4)
    cfg['evaluation']['replicas'] = 4
    if cfg['evaluation']['thinking']:
        raise ValueError('Thinking must remain disabled')
    cfg['runtime']['checkpoint_cleanup']['enabled'] = False
    binding = read(bindings_file)
    if not output.is_relative_to(Path(binding['run_root']).resolve()):
        raise ValueError('Output must be under the existing grader run_root mount')
    for name in BENCHMARKS:
        b = binding['benchmarks'][name]
        if sha(b['path']) != b['sha256']:
            raise ValueError('Frozen benchmark changed: ' + name)
    # Never initialize from the old job checkpoint or reuse its completion state.
    job.pop('init_model', None)
    return {'schema': 'coding-eot-retrain-v1', 'original_plan_sha256': sha(plan_file),
        'bindings_sha256': sha(bindings_file), 'source_code_hash': code_hash(),
        'driver_sha256': sha(__file__), 'job': job, 'config': cfg, 'benchmarks': BENCHMARKS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True)
    p.add_argument('--bindings', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--lr', required=True, type=float, choices=[5e-6, 1e-5])
    p.add_argument('--gpu-uuids', required=True, nargs=4)
    p.add_argument('--port-base', required=True, type=int)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    spec = prepare(a.plan, a.bindings, a.output, a.lr, a.gpu_uuids)
    spec['port_base'] = a.port_base
    output = Path(a.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with lease(output/'lease.lock'):
        frozen = output/'request.json'
        if frozen.exists():
            if read(frozen) != spec:
                raise ValueError('Saved request differs; do not overwrite or reuse old training')
            if not a.prepare_only and not a.resume:
                raise ValueError('Existing request requires --resume (also after prepare-only)')
        else:
            if any(x.name != 'lease.lock' for x in output.iterdir()):
                raise ValueError('Refuse an existing unrelated output directory')
            atomic_json(frozen, spec)
        if a.prepare_only:
            print('Prepared only; no GPU, model load, generation or grading executed.')
            return
        backend = ServerBackend(a.bindings)
        backend.port_base = a.port_base
        session = run_id()
        atomic_json(output/'sessions'/session/'start.json', {'session_id': session, 'request_hash': digest(spec)})
        cfg, job = spec['config'], spec['job']
        try:
            job = {**job, 'init_model': backend.initial(cfg)}
            backend.verify_model(job['init_model'])
            native = output/'branch'/'training'
            saved = backend.train(job, cfg, output/'branch', resume=(native/'job.json').exists())
            stages = saved['epoch_checkpoints']
            if len(stages) != 3 or [s['epoch'] for s in stages] != [1, 2, 3]:
                raise ValueError('Require all three epoch checkpoints')
            atomic_json(output/'stages.json', saved)
            for stage in stages:
                backend.verify_model(stage['model'])
                for benchmark in BENCHMARKS:
                    cell = output/'evaluation'/('epoch-'+str(stage['epoch']))/benchmark
                    receipt = cell/'verified-result.json'
                    if receipt.exists():
                        backend.verify_result(read(receipt))
                        continue
                    result = backend.evaluate(job, cfg, stage['model'], benchmark, cell, resume=a.resume)
                    backend.verify_result(result)
                    atomic_json(receipt, result)
            atomic_json(output/'complete.json', {'request_hash': digest(spec), 'epochs': [1, 2, 3],
                'benchmark_groups': 12, 'checkpoints_retained': True, 'synthetic': False})
        finally:
            backend.stop()


if __name__ == '__main__':
    main()
