"""Concurrent direct generation: no agent harness, isolated answers and resumable per-task files."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import time
from threading import BoundedSemaphore
from .common import digest, read, write, rows, sha, event


def _await_results(futures,output,progress_task=None,skipped_ids=()):
    """Consume every future; persist per-task failure before re-raising later."""
    results=[];failures=[]
    total=len(futures)
    skipped_ids=set(skipped_ids or ())
    for index,future in enumerate(as_completed(futures),1):
        task=futures[future][1]
        succeeded=True
        try:
            results.append(future.result())
        except Exception as exc:
            succeeded=False
            record={'task_id':task.get('id'),'benchmark':task.get('benchmark'),
                    'error_type':type(exc).__name__,'error':str(exc),
                    'identity_hash':digest(task),'status':'failed'}
            path=output/'failures'/(digest(task.get('id') or index)+'.json')
            write(path,record)
            failures.append({'task_id':record['task_id'],'path':str(path.resolve()),
                             'error_type':record['error_type']})
        if progress_task is not None and task.get('id') not in skipped_ids:
            progress_task.advance(status="completed" if succeeded else "failed")
        if index%25==0 or index==total:
            print(f'  generation {index}/{total}',flush=True)
    return results,failures


def _generation_summary(identity,results,failures,started):
    return {'identity':identity,'count':len(results),'failed_count':len(failures),
            'failures':list(failures),'status':'failed' if failures else 'completed',
            'input_tokens':sum(u['input_tokens'] for r in results for u in r['usage']),
            'output_tokens':sum(u['output_tokens'] for r in results for u in r['usage']),
            'summed_request_seconds':sum(r['wall_seconds'] for r in results),
            'wall_seconds':time.monotonic()-started,
            'truncated_answers':sum(u['finish_reason']=='length' for r in results for u in r['usage'])}


def generate(tasks_file,output,*,endpoints,model_id,model_hash,protocol,api_key_env='VLLM_API_KEY',proxy_test=False,tokenizer=None):
    from openai import OpenAI
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    values=list(rows(tasks_file))
    if not values or not endpoints:
        raise ValueError('Generation requires nonempty tasks and endpoints')
    keys={v['benchmark'] for v in values}
    if len(keys)!=1:raise ValueError('Mixed benchmark budgets in one generation batch')
    protocol=resolve_protocol(protocol,next(iter(keys)))
    batch_started=time.monotonic()
    identity={'tasks_sha256':sha(tasks_file),'model_hash':model_hash,'model_id':model_id,
              'protocol':protocol,'proxy_test':proxy_test,'context_verified_locally':tokenizer is not None}
    if (output/'identity.json').exists() and read(output/'identity.json')!=identity:
        raise ValueError('Generation resume identity mismatch')
    write(output/'identity.json',identity)
    max_tokens=protocol['resolved_max_tokens']
    clients=[OpenAI(base_url=url,api_key=os.environ.get(api_key_env,'local-unused'),max_retries=0,timeout=300) for url in endpoints]
    slots=[BoundedSemaphore(protocol['max_num_seqs_per_replica']) for _ in endpoints]
    def one(item):
        index,task=item
        path=output/'predictions'/(digest(task['id'])+'.json')
        if path.exists():
            value=read(path)
            if value['identity_hash']!=digest(identity) or value['task_id']!=task['id']:
                raise ValueError('Cached prediction mismatch')
            return value
        started=time.monotonic()
        messages=[]; answers=[]; usage=[]
        turns=task['turns'] or [{'role':'user','content':task['prompt']}]
        for turn_index,turn in enumerate(turns):
            messages.append(turn)
            family=protocol.get('model_family')
            if family not in ('qwen3','qwen3_5','llama3','llama','mistral'):
                raise ValueError('Evaluation protocol requires an explicit supported model_family')
            body={'thinking':{'type':'disabled'}} if proxy_test else ({'chat_template_kwargs':{'enable_thinking':False}} if family in ('qwen3_5','qwen3') else {})
            local_template_kwargs=({} if proxy_test else
                                   ({'enable_thinking':False} if family in ('qwen3_5','qwen3') else {}))
            local_prompt_tokens=None
            if tokenizer is not None:
                tokenized=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                        **local_template_kwargs)
                local_prompt_tokens=len(tokenized['input_ids'] if hasattr(tokenized,'keys') else tokenized)
                if local_prompt_tokens+max_tokens>protocol['request_context_limit']:
                    raise ValueError('Benchmark context capacity exceeded for '+task['id']+': '+str(local_prompt_tokens)+' input + '+str(max_tokens)+' output > '+str(protocol['request_context_limit'])+'; do not truncate or drop test tasks')
            turn_file=output/'turns'/(digest(task['id'])+'-'+str(turn_index)+'.json')
            if turn_file.exists():
                cached=read(turn_file)
                if cached['identity_hash']!=digest(identity):
                    raise ValueError('Turn identity mismatch')
                if cached['status']!='completed':
                    raise ValueError('Uncertain in-flight generation; reconcile explicitly before retrying')
                answer=cached['answer'];one_usage=cached['usage']
            else:
                write(turn_file,{'status':'pending','identity_hash':digest(identity),'task_id':task['id']})
                with slots[index%len(clients)]:
                    sampling={}
                    if 'seed' in protocol:
                        sampling['seed']=(int(protocol['seed'])+int(digest(task['id'])[:8],16)+turn_index)%(2**31)
                    response=clients[index%len(clients)].chat.completions.create(
                        model=model_id,messages=messages,temperature=protocol.get('temperature',0),
                        top_p=protocol.get('top_p',1),max_tokens=max_tokens,extra_body=body,**sampling)
                answer=response.choices[0].message.content or ''
                one_usage={'input_tokens':response.usage.prompt_tokens,'output_tokens':response.usage.completion_tokens,
                           'finish_reason':response.choices[0].finish_reason,
                           'requested_max_output_tokens':max_tokens,'request_context_limit':protocol['request_context_limit'],
                           'local_prompt_tokens':local_prompt_tokens,'output_budget_basis':protocol.get('resolved_budget',{}).get('output_basis','project_default')}
                write(turn_file,{'status':'completed','identity_hash':digest(identity),'task_id':task['id'],
                                 'answer':answer,'usage':one_usage})
            answers.append(answer)
            usage.append(one_usage)
            messages.append({'role':'assistant','content':answer})
        result={'task_id':task['id'],'identity_hash':digest(identity),'answers':answers,'usage':usage,
                'wall_seconds':time.monotonic()-started,'model_hash':model_hash,'proxy_test':proxy_test}
        write(path,result)
        return result
    # A worker slot maps deterministically to a replica. Actual engine concurrency is bounded separately.
    from self_curate.experiments.ordinary.observability import progress as _progress
    skipped_ids={task['id'] for task in values
                 if (output/'predictions'/(digest(task['id'])+'.json')).exists()}
    progress_task=_progress("benchmark 逐题生成",len(values),unit="题",skipped=len(skipped_ids))
    try:
        with ThreadPoolExecutor(max_workers=len(clients)*protocol['max_num_seqs_per_replica']) as executor:
            futures={executor.submit(one,item): item for item in enumerate(values)}
            results,failures=_await_results(futures,output,progress_task,skipped_ids)
            if failures:
                # Every successful task is already durable; preserve the failures and
                # stop the batch explicitly instead of silently dropping progress.
                write(output/'generation.json',_generation_summary(
                    identity,results,failures,batch_started))
                progress_task.finish("failed")
                raise RuntimeError('Generation failed for '+str(len(failures))+' task(s); '
                                   'see generation.json and failures/')
        write(output/'generation.json',_generation_summary(identity,results,(),batch_started))
        progress_task.finish("completed")
    except BaseException:
        progress_task.finish("failed")
        raise
    return output


def resolve_protocol(protocol,benchmark):
    """Resolve a logical per-benchmark window independently of the larger vLLM service window."""
    import copy
    result=copy.deepcopy(protocol)
    budgets=result.pop('benchmark_budgets',{})
    chosen=budgets.get(benchmark)
    if chosen is None:
        if budgets and benchmark!='taco_dev':raise ValueError('Missing benchmark budget: '+benchmark)
        output=result['math_max_tokens'] if benchmark in ('math500','aime25','aime26','gsm_plus','olympiad') else result['max_tokens']
        context=result['max_model_len']
    else:
        output=chosen['max_output_tokens'];context=chosen['context_tokens']
        result['resolved_budget']=chosen
    for value in (output,context):
        if isinstance(value,bool) or not isinstance(value,int) or value<=0:raise ValueError('Invalid benchmark token budget')
    if output>=context or context>result['max_model_len']:raise ValueError('Benchmark budget exceeds service window')
    result['resolved_max_tokens']=output;result['request_context_limit']=context;result['resolved_benchmark']=benchmark
    return result
