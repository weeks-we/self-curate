"""Offline grading worker. Generated Python is evaluated only inside the CPU grader image."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from .common import digest, read, write, rows


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value
    spec.loader.exec_module(value)
    return value


def code(answer):
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',answer,re.DOTALL)
    return blocks[-1].strip() if blocks else answer.strip()


def math_grade(reference,answer,*,timeout_seconds=5):
    from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
    # Prefer explicit final boxes, with expression fallback. Never ask a paid judge.
    if isinstance(reference,list):
        if len(reference)!=1:
            raise ValueError('Multi-answer Olympiad requires its official judging protocol')
        reference=reference[0]
    gold_text=str(reference).strip()
    if '\\boxed' not in gold_text:gold_text='\\boxed{'+gold_text+'}'
    gold=parse(gold_text,extraction_config=[LatexExtractionConfig()], parsing_timeout=timeout_seconds,raise_on_error=True)
    if not gold:
        raise ValueError('Reference answer is not parseable under the frozen math grading protocol')
    predicted=parse(answer,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()], parsing_timeout=timeout_seconds,raise_on_error=True)
    return {'correct':bool(gold and predicted and verify(gold,predicted,timeout_seconds=timeout_seconds,raise_on_error=True)),
            'gold_parseable':bool(gold),'prediction_parseable':bool(predicted)}


def if_grade(key,task,answers,grader_root):
    from .benchmarks import multi_if_constraints
    if key=='multi_if':
        sys.path.insert(0,str(grader_root))
        metrics=module(Path(grader_root)/'metrics.py','ordinary_multi_if_metrics')
        values=[]
        for i,answer in enumerate(answers,1):
            ids, kwargs = multi_if_constraints(task['raw'], i)
            strict=metrics.gen_acc_strict({'response':answer,'instruction_id_list':ids,'kwargs':kwargs})
            loose=metrics.gen_acc_loose({'response':answer,'instruction_id_list':ids,'kwargs':kwargs})
            values.append({'strict':all(strict['follow_instruction_list']),
                           'loose':all(loose['follow_instruction_list']),
                           'strict_instructions':strict['follow_instruction_list'],
                           'loose_instructions':loose['follow_instruction_list']})
        return {'correct':all(v['strict'] for v in values),'turns':values,'last_turn_strict':values[-1]['strict']}
    if key=='ifeval':
        sys.path.insert(0,str(grader_root))
        from instruction_following_eval import evaluation_lib
    else:
        # Use the commit-pinned installed package: its import-time cache directory
        # is prepared at image build, not written under read-only source mounts.
        evaluation_lib=module(Path(grader_root)/'evaluation_lib.py','ordinary_ifbench_evaluation')
    raw=task['raw']
    kwargs=[{k:v for k,v in kw.items() if v is not None} for kw in raw['kwargs']]
    example=evaluation_lib.InputExample(key=raw['key'],instruction_id_list=raw['instruction_id_list'],
                                       prompt=raw['prompt'],kwargs=kwargs)
    strict=evaluation_lib.test_instruction_following_strict(example,{raw['prompt']:answers[0]})
    loose=evaluation_lib.test_instruction_following_loose(example,{raw['prompt']:answers[0]})
    return {'correct':strict.follow_all_instructions,'strict':strict.follow_all_instructions,'loose':loose.follow_all_instructions,
            'strict_instructions':strict.follow_instruction_list,'loose_instructions':loose.follow_instruction_list}


def bcb_grade(tasks,predictions,output):
    import importlib
    from .common import jsonl,run_id
    native=importlib.import_module('bigcodebench.evaluate')
    problems={t['raw']['task_id']:t['raw'] for t in tasks}
    folder=Path(output).parent/('bcb-native-'+run_id());folder.mkdir()
    samples=folder/'samples.jsonl'
    jsonl(samples,({'task_id':t['raw']['task_id'],
                   'solution':code(read(Path(predictions)/(digest(t['id'])+'.json'))['answers'][0])} for t in tasks))
    original=(native.get_bigcodebench,native.get_bigcodebench_hash)
    native.get_bigcodebench=lambda **kwargs:problems
    native.get_bigcodebench_hash=lambda **kwargs:digest(problems)
    try:
        native.evaluate(split='instruct',subset='full',samples=str(samples),execution='local',
                        pass_k='1',calibrated=True,parallel=8,no_gt=False)
    finally:
        native.get_bigcodebench,native.get_bigcodebench_hash=original
    evaluated=read(folder/'samples_eval_results.json')['eval']
    rates=read(folder/'samples_pass_at_k.json')
    if rates.get('failed_tasks'):
        raise RuntimeError('BCB canonical solutions failed environment verification: '+str(rates['failed_tasks']))
    if set(evaluated)!=set(problems):raise ValueError('Incomplete official BCB evaluation')
    return [{'id':t['id'],'correct':evaluated[t['raw']['task_id']][0]['status']=='pass'} for t in tasks]


def summarize(key,results):
    n=len(results)
    summary={'benchmark':key,'metric':'strict_prompt_accuracy' if key in ('ifeval','ifbench','multi_if') else
             'pass@1' if key in ('livecodebench','humaneval_plus','mbpp_plus','bigcodebench','taco_dev') else 'math_verify_accuracy',
             'count':n,'correct':sum(bool(r['correct']) for r in results),
             'score':sum(bool(r['correct']) for r in results)/n,'per_task':results}
    if key=='olympiad':summary['metric']='official_mathjudger_accuracy'
    if key=='ifscale':
        from .ifscale import summarize as ifscale_summary
        summary.update(ifscale_summary(results))
    if key in ('ifeval','ifbench'):
        summary['strict_prompt_accuracy']=sum(r.get('strict',r['correct']) for r in results)/n
        summary['loose_prompt_accuracy']=sum(r['loose'] for r in results)/n
        for mode in ('strict','loose'):
            values=[x for r in results for x in r[mode+'_instructions']]
            summary[mode+'_instruction_accuracy']=sum(values)/len(values)
        if key=='ifbench':
            summary.update(metric='loose_prompt_accuracy',correct=sum(r['loose'] for r in results),
                           score=summary['loose_prompt_accuracy'])
    if key=='multi_if':
        if any(len(r['turns'])!=3 for r in results):raise ValueError('Multi-IF requires three turns')
        turns=[v for r in results for v in r['turns']]
        summary['all_turns_strict_accuracy']=summary['score']
        summary['conversation_count']=n
        for mode in ('strict','loose'):
            summary[mode+'_prompt_accuracy']=sum(v[mode] for v in turns)/len(turns)
            values=[x for v in turns for x in v[mode+'_instructions']]
            summary[mode+'_instruction_accuracy']=sum(values)/len(values)
            summary[mode+'_prompt_accuracy_per_turn']=[sum(r['turns'][i][mode] for r in results)/n for i in range(3)]
        for mode in ('strict','loose'):
            summary[mode+'_instruction_accuracy_per_turn']=[
                sum(x for r in results for x in r['turns'][i][mode+'_instructions']) /
                sum(len(r['turns'][i][mode+'_instructions']) for r in results) for i in range(3)]
        four=[sum(summary[mode+'_'+level+'_accuracy_per_turn'][i]
                  for mode in ('strict','loose') for level in ('prompt','instruction'))/4 for i in range(3)]
        summary['four_metric_mean_per_turn']=four
        summary.update(metric='english_four_metric_mean_across_turns',correct=None,
                       score=sum(four)/3,scope='English subset, not the multilingual paper average')
    return summary


def lcb_parallel(tasks,predictions,grader_root):
    sys.path.insert(0,str(grader_root))
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations
    samples=[CodeGenerationProblem(**t['raw']).get_evaluation_sample() for t in tasks]
    generated=[[code(read(Path(predictions)/(digest(t['id'])+'.json'))['answers'][0])] for t in tasks]
    results,metadata=evaluate_generations(samples,generated,debug=False,num_process_evaluate=8,timeout=6)
    output=[]
    for i,t in enumerate(tasks):
        tests=results[i][0];info=metadata[i][0]
        if info.get('error_code')==-5:raise RuntimeError('Official LCB grader infrastructure failed: '+str(info))
        output.append({'id':t['id'],'correct':bool(tests) and all(v is True or v==1 for v in tests),
                       'tests':[bool(v is True or v==1) for v in tests],'metadata':info})
    return output


def _read_json_safe(path, default=None):
    try:
        return read(path)
    except Exception:
        return default


def _write_part(cache_dir, name, body):
    body = {**body, 'part_hash': digest({k: v for k, v in body.items() if k != 'part_hash'})}
    write(Path(cache_dir) / name, body)
    return body


def _part_valid(path, expected_key, expected_ids):
    if not Path(path).is_file():
        return None
    body = _read_json_safe(path)
    if not isinstance(body, dict) or body.get('schema') != 'grading-part-v1':
        return None
    if body.get('part_hash') != digest({k: v for k, v in body.items() if k != 'part_hash'}):
        return None
    if body.get('identity_key') != expected_key:
        return None
    results = body.get('results')
    if not isinstance(results, list) or sorted(r.get('id') for r in results) != sorted(expected_ids):
        return None
    return body


def _prediction_digest(predictions, task):
    p = Path(predictions) / (digest(task['id']) + '.json')
    if not p.is_file():
        return None
    from .common import sha as _sha
    return _sha(p)


def grade(key,tasks_file,predictions,output,*,grader_root=None,evalplus_data=None):
    tasks=list(rows(tasks_file))
    predictions=Path(predictions)
    if key in ('livecodebench','humaneval_plus','mbpp_plus','bigcodebench','taco_dev'):
        if not Path('/.dockerenv').exists() or os.environ.get('SELF_CURATE_GRADER_SANDBOX')!='1':
            raise ValueError('Generated code requires the isolated, network-disabled grader container')
    for task in tasks:
        prediction=read(predictions/(digest(task['id'])+'.json'))
        if prediction.get('proxy_test') or prediction.get('task_id')!=task['id']:
            raise ValueError('Proxy or mismatched prediction cannot enter formal metrics')
    from self_curate.experiments.ordinary.observability import progress as _progress
    progress_task = _progress("benchmark ????", len(tasks), unit="?", skipped=0)
    output = Path(output)
    cache_dir = output.parent / ('grading-parts-' + output.stem)
    cache_dir.mkdir(parents=True, exist_ok=True)
    grader_identity = {'benchmark': key,
                       'grader_root': str(Path(grader_root).resolve()) if grader_root else None,
                       'evalplus_data': str(Path(evalplus_data).resolve()) if evalplus_data else None}
    results = []
    failures = []
    reused_parts = 0
    completed_parts = 0

    def _task_identity(task):
        return digest({**grader_identity, 'task_id': task['id'], 'task': task,
                       'prediction_sha256': _prediction_digest(predictions, task)})

    def _save_partial():
        body = {
            'schema': 'grading-partial-v1',
            'benchmark': key,
            'tasks_total': len(tasks),
            'completed_count': len(results),
            'failed_count': len(failures),
            'results': sorted(results, key=lambda r: str(r.get('id'))),
            'failures': failures,
            'complete': not failures and len(results) == len(tasks),
            'note': 'Partial grading is never a complete benchmark score; resume reuses only content-bound completed parts.',
        }
        _write_part(cache_dir, 'partial-state.json', body)

    if key in ('livecodebench','bigcodebench','humaneval_plus','mbpp_plus'):
        shard_size = int(os.environ.get('SELF_CURATE_GRADER_SHARD_SIZE', '32'))
        if shard_size < 1:
            raise ValueError('SELF_CURATE_GRADER_SHARD_SIZE must be positive')
        for shard_index in range(0, len(tasks), shard_size):
            shard = tasks[shard_index:shard_index + shard_size]
            shard_key = digest({**grader_identity,
                                'tasks': [{'task': t, 'prediction_sha256': _prediction_digest(predictions, t)} for t in shard]})
            part_name = 'shard-' + digest(shard_key)[:16] + '.json'
            cached = _part_valid(cache_dir / part_name, shard_key, [t['id'] for t in shard])
            if cached is not None:
                results.extend(cached['results']); reused_parts += 1
                progress_task.advance_to(len(results))
                continue
            try:
                if key == 'livecodebench':
                    shard_results = lcb_parallel(shard, predictions, grader_root)
                elif key == 'bigcodebench':
                    shard_results = bcb_grade(shard, predictions, output.parent / ('bcb-shard-' + shard_key[:10]))
                else:
                    if not evalplus_data:
                        raise ValueError('Pinned complete EvalPlus data path required')
                    os.environ['HUMANEVAL_OVERRIDE_PATH' if key == 'humaneval_plus' else 'MBPP_OVERRIDE_PATH'] = str(evalplus_data)
                    from evalplus.evaluate import evaluate
                    from .common import jsonl
                    shard_out = output.parent / ('evalplus-shard-' + shard_key[:10])
                    shard_out.mkdir(parents=True, exist_ok=True)
                    samples = shard_out / 'evalplus-samples.jsonl'
                    jsonl(samples, ({'task_id': t['raw']['task_id'],
                                     'solution': code(read(predictions / (digest(t['id']) + '.json'))['answers'][0])}
                                    for t in shard))
                    native = shard_out / 'evalplus-native.json'
                    evaluate(dataset='humaneval' if key == 'humaneval_plus' else 'mbpp',
                             samples=str(samples), parallel=8, output_file=str(native))
                    result = read(native)
                    shard_results = []
                    for t in shard:
                        item = result['eval'][t['raw']['task_id']][0]
                        shard_results.append({'id': t['id'],
                                              'correct': item['base_status'] == 'pass' and item['plus_status'] == 'pass'})
                _write_part(cache_dir, part_name, {
                    'schema': 'grading-part-v1', 'identity_key': shard_key,
                    'benchmark': key, 'task_ids': [t['id'] for t in shard],
                    'results': shard_results, 'complete': True})
                results.extend(shard_results); completed_parts += 1
                progress_task.advance_to(len(results))
            except Exception as exc:
                failures.append({'shard': shard_index // shard_size,
                                 'task_ids': [t['id'] for t in shard],
                                 'error_type': type(exc).__name__, 'error': str(exc)[:1000],
                                 'status': 'failed', 'resumable': True})
                _save_partial()
                continue
        if len(results) != len(tasks) or failures:
            if not failures:
                failures.append({'error_type': 'IncompleteShards', 'error': 'some task shards missing',
                                 'status': 'failed', 'resumable': True})
            _save_partial()
            progress_task.finish('failed')
            raise RuntimeError('Grading incomplete for ' + key + ': completed=' + str(len(results)) +
                               '/' + str(len(tasks)) + ' failed_shards=' + str(len(failures)) +
                               '; completed parts are durable and will be reused on resume; partial result is not a formal score')
    else:
        from self_curate.experiments.ordinary.observability import progress as _task_progress
        for task in tasks:
            ident = _task_identity(task)
            part_name = 'task-' + ident[:24] + '.json'
            cached = _part_valid(cache_dir / part_name, ident, [task['id']])
            if cached is not None:
                results.append(cached['results'][0]); reused_parts += 1; progress_task.advance(); continue
            try:
                prediction = read(predictions / (digest(task['id']) + '.json'))
                if prediction.get('proxy_test'):
                    raise ValueError('Proxy API generations cannot enter formal benchmark results')
                answers = prediction['answers']
                if key == 'ifscale':
                    from .ifscale import grade as ifscale_grade
                    value = ifscale_grade(task, answers[0], grader_root)
                elif key in ('ifeval','ifbench','multi_if'):
                    value = if_grade(key, task, answers, grader_root)
                elif key == 'taco_dev':
                    from .taco_grade import check
                    value = check(task, code(answers[0]), grader_root)
                elif key == 'olympiad':
                    judger = module(Path(grader_root) / 'inference/code/math_judger.py', 'ordinary_olympiad_judger').MathJudger()
                    reference = task['reference']
                    gold = ','.join(reference) if isinstance(reference, list) else str(reference)
                    precision = task['raw'].get('error')
                    if precision is None or precision == '':
                        precision = 1e-8
                    elif isinstance(precision, str):
                        precision = float(precision)
                    value = {'correct': bool(judger.judge(gold, answers[0], precision=precision))}
                else:
                    value = math_grade(task['reference'], answers[0])
                row = {'id': task['id'], **value}
                _write_part(cache_dir, part_name, {
                    'schema': 'grading-part-v1', 'identity_key': ident,
                    'benchmark': key, 'task_ids': [task['id']],
                    'results': [row], 'complete': True})
                results.append(row); completed_parts += 1
                progress_task.advance()
            except Exception as exc:
                failures.append({'task_id': task['id'], 'error_type': type(exc).__name__,
                                 'error': str(exc)[:1000], 'status': 'failed', 'resumable': True})
                _save_partial()
                progress_task.advance(status='failed')
                continue
        if failures or len(results) != len(tasks):
            _save_partial()
            progress_task.finish('failed')
            raise RuntimeError('Grading incomplete for ' + key + ': completed=' + str(len(results)) +
                               '/' + str(len(tasks)) + ' failed_tasks=' + str(len(failures)) +
                               '; completed task parts are durable and will be reused on resume; partial result is not a formal score')
    if len(results) != len(tasks) or not tasks:
        progress_task.finish("failed")
        raise ValueError('Incomplete grading')
    progress_task.finish("completed")
    summary = summarize(key, results)
    summary['grading_partial_reuse'] = {
        'schema': 'grading-reuse-summary-v1',
        'reused_parts': reused_parts,
        'newly_completed_parts': completed_parts,
        'unique_results': len(results),
        'failure_count': 0,
        'part_cache_dir': str(cache_dir.resolve()),
        'note': 'completed task/shard parts reused by content identity; no duplicate successful samples or double grading',
    }
    write(output, summary)
    # Mark final publication explicitly after all parts complete.
    write(cache_dir / 'complete.json', {
        'schema': 'grading-complete-v1', 'benchmark': key,
        'output': str(output.resolve()), 'output_sha256': __import__('self_curate.experiments.ordinary.common', fromlist=['sha']).sha(output),
        'results': len(results), 'reused_parts': reused_parts, 'newly_completed_parts': completed_parts,
        'complete': True})
    return summary


def main():
    parser=argparse.ArgumentParser()
    for name in ('benchmark','tasks','predictions','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--grader-root')
    parser.add_argument('--evalplus-data')
    args=parser.parse_args()
    grade(args.benchmark,args.tasks,args.predictions,args.output,grader_root=args.grader_root,evalplus_data=args.evalplus_data)


if __name__=='__main__':
    main()
