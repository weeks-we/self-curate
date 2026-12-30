"""Prepare sealed ordinary-task sets, preserving official raw rows for graders."""
import csv
import json
from pathlib import Path
from .common import digest, jsonl, rows, write, sha, read
from self_curate.preparation.ordinary import normalize_question


def decode(value):
    """Decode JSON-valued CSV cells, including one nested string layer."""
    for _ in range(2):
        if not isinstance(value, str):
            return value
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # Multi-IF CSV stores escaped quotes inside JSON-valued cells.
            value = json.loads(value.replace('\\"', '"'))
    return value


def multi_if_constraints(row, turn):
    """Decode both the CSV list and each JSON-encoded kwargs object."""
    ids = decode(row.get(f'turn_{turn}_instruction_id_list'))
    raw = decode(row.get(f'turn_{turn}_kwargs'))
    if not isinstance(ids, list) or not isinstance(raw, list) or len(ids) != len(raw):
        raise ValueError("Multi-IF constraint lists missing or misaligned")
    kwargs = [decode(item) for item in raw]
    if any(not isinstance(v, str) for v in ids) or any(not isinstance(v, dict) for v in kwargs):
        raise ValueError("Invalid Multi-IF constraint types")
    return ids, kwargs


def missing_turn_fields(row):
    # Official three-turn metric needs every prompt, constraint ID and kwargs cell.
    missing=[]
    for turn in (1,2,3):
        for field in ('prompt','instruction_id_list','kwargs'):
            key=f'turn_{turn}_{field}'
            value=row.get(key)
            if value is None or (isinstance(value,str) and not value.strip()):
                missing.append(key);continue
            try: value=decode(value)
            except (ValueError,TypeError):
                missing.append(key+':invalid_json');continue
            if field=='prompt':
                if not isinstance(value,dict) or value.get('role')!='user' or not isinstance(value.get('content'),str) or not value['content'].strip():
                    missing.append(key+':invalid_user_prompt')
            elif not isinstance(value,list):missing.append(key+':not_list')
        if not any(reason.startswith(f'turn_{turn}_') for reason in missing):
            try:
                multi_if_constraints(row, turn)
            except (ValueError, TypeError):
                missing.append(f'turn_{turn}:invalid_constraints')
    return missing


def task(key, row, *, source_revision=None, row_index=None):
    turns=None
    if key in ('math500','aime25','aime26','hmmt_feb_2026'):
        question=row['problem']; gold=row['answer']
    elif key=='gsm_plus':
        question=row['question']; gold=row['answer']
    elif key=='olympiad':
        if row.get('modality') not in (None,'Text-only','text-only','TO') and any(row.get('image_'+str(i)) for i in range(1,9)):
            raise ValueError('Image task in text-only Olympiad configuration')
        question=row['question']; gold=row['final_answer']
    elif key in ('ifeval','ifbench'):
        question=row['prompt']; gold=None
        if len(row['instruction_id_list'])!=len(row['kwargs']):
            raise ValueError('IF checker mismatch')
    elif key=='multi_if':
        if row.get('language')!='English':
            return None
        if missing_turn_fields(row):return None
        turns=[decode(row[f'turn_{i}_prompt']) for i in (1,2,3)]
        if any(t.get('role')!='user' for t in turns):
            raise ValueError('Invalid Multi-IF user turn')
        question=turns[0]['content']; gold=None
    elif key in ('humaneval_plus','mbpp_plus'):
        question=row['prompt']; gold=None
    elif key=='livecodebench':
        question=row['question_content']; gold=None
    elif key=='bigcodebench':
        question=row['instruct_prompt']; gold=None
    else:
        raise ValueError('Unknown benchmark: '+key)
    prompt=question
    if key in ('math500','aime25','aime26','hmmt_feb_2026','gsm_plus','olympiad'):
        prompt+='\n\nShow your solution and put the final answer in \\boxed{}.'
    if key in ('humaneval_plus','mbpp_plus','livecodebench','bigcodebench'):
        if key=='livecodebench' and row.get('starter_code'):
            prompt+='\n\nStarter code:\n'+row['starter_code']
        prompt+='\n\nReturn the complete Python code in a fenced code block.'
    identifier=str(row.get('task_id',row.get('unique_id',row.get('id',row.get('key',row.get('question_id',digest(question)))))))
    if key=='hmmt_feb_2026':identifier=str(row['problem_idx'])
    if key=='gsm_plus':
        identifier=digest({'revision':source_revision,'row_index':row_index,'record':row})
    if key=='livecodebench':
        identifier=str(row['platform'])+':'+identifier
    return {'id':key+':'+identifier,'benchmark':key,'question_hash':digest(normalize_question(question)),
            'prompt':prompt,'turns':turns,'reference':gold,'raw':row}


def nonfinite_fields(value, prefix=""):
    import math
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            found.extend(nonfinite_fields(item, prefix + "/" + str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(nonfinite_fields(item, prefix + "/" + str(index)))
    elif isinstance(value, float) and not math.isfinite(value):
        found.append(prefix.lstrip("/"))
    return found


def evalplus_raw_reference(key, asset, row_index, row):
    """Versioned reference to the untouched native EvalPlus cache row.

    The grader only needs the native task_id from this cache; the actual tests
    remain in the pinned EvalPlus data file and are never rewritten.
    """
    return {
        "schema": "evalplus-raw-ref-v1",
        "benchmark": key,
        "cache_path": str(Path(asset["path"]).resolve()),
        "cache_sha256": asset["sha256"],
        "row_index": int(row_index),
        "task_id": row.get("task_id"),
        "nonfinite_fields": nonfinite_fields(row),
        "note": "Original cache row is referenced, not serialized; tests are not changed.",
    }


def load_local(root, spec):
    root=Path(root)
    if spec.get('jsonl_files'):
        for file in spec['jsonl_files']:
            yield from rows(root/file)
    elif spec.get('csv_file'):
        with (root/spec['csv_file']).open(encoding='utf-8') as stream:
            yield from csv.DictReader(stream)
    else:
        import pyarrow.parquet as pq
        files=sorted(root.glob(spec['parquet_glob']))
        if not files:
            raise ValueError('Pinned benchmark split missing: '+spec['parquet_glob'])
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
                yield from batch.to_pylist()


def prepare_benchmarks(lock, bindings, output):
    from .sources import verify_lock
    verify_lock(lock)
    if bindings['lock_hash']!=lock['lock_hash']:
        raise ValueError('Source bindings mismatch')
    output=Path(output)
    if output.exists():
        raise FileExistsError('Benchmark manifests are immutable')
    output.mkdir(parents=True)
    result={}
    for key,spec in lock['sources'].items():
        if spec.get('purpose')!='final_test':
            continue
        values=[];excluded=[];source_count=0;english_count=0
        evalplus=None
        if key in ('humaneval_plus','mbpp_plus'):
            asset=read(Path(bindings['evalplus_root'])/'manifest.json')[key]
            if sha(asset['path'])!=asset['sha256']:raise ValueError('EvalPlus cache checksum mismatch')
            source_rows=rows(asset['path']);evalplus=asset['path']
        elif key=='ifscale':
            from .ifscale import tasks as ifscale_tasks
            source_rows=ifscale_tasks(bindings['paths'][key])
        else:source_rows=load_local(bindings['paths'][key],spec)
        for index,row in enumerate(source_rows):
            source_count+=1
            if key=='multi_if' and row.get('language')=='English':
                english_count+=1
                missing=missing_turn_fields(row)
                if missing:
                    excluded.append({'row_index':index,'reason':'incomplete_three_turn_conversation','missing_fields':missing,'record_hash':digest(row),'raw':row})
                    continue
            value=row if key=='ifscale' else task(key,row,source_revision=spec.get('revision'),row_index=index)
            if value is not None:
                if key=='multi_if' and spec.get('identity_policy')=='revision_row_record_v1':
                    value['id']='multi_if:'+digest({'revision':spec['revision'],
                                                    'row_index':index,'record':row})
                    value['source_row_index']=index
                if key in ('humaneval_plus','mbpp_plus'):
                    value = {**value,
                             "raw": evalplus_raw_reference(key, asset, index, row),
                             "raw_encoding": "evalplus-raw-ref-v1"}
                values.append(value)
        if key=='multi_if' and not values:
            raise ValueError(f'Multi-IF empty: source={source_count}, English={english_count}, '
                             f'excluded={len(excluded)}, columns={list(row) if source_count else []}, '
                             f'first_missing={excluded[0]["missing_fields"] if excluded else []}')
        if not values or len({v['id'] for v in values})!=len(values):
            raise ValueError('Empty/duplicate benchmark IDs: '+key)
        expected=spec.get('expected_count')
        if spec.get('require_expected_count') and (type(expected) is not int or expected<1):raise ValueError('Missing frozen benchmark denominator: '+key)
        if expected is not None and len(values)!=expected:raise ValueError('Pinned benchmark denominator changed: '+key)
        if key=='multi_if' and spec.get('expected_english_records') is not None and (english_count!=spec['expected_english_records'] or len(excluded)!=spec['expected_excluded_records']):raise ValueError('Multi-IF complete-turn exclusion scope changed')
        file=output/(key+'.jsonl')
        jsonl(file,values)
        result[key]={'path':str(file.resolve()),'sha256':sha(file),'count':len(values),
                     'source':spec,'ids':[v['id'] for v in values]}
        if key=='multi_if':
            excluded_file=output/'multi_if-exclusions.jsonl';jsonl(excluded_file,excluded)
            result[key].update(scope='English_complete_three_turns',source_records=source_count,english_records=english_count,excluded_count=len(excluded),excluded_path=str(excluded_file.resolve()),excluded_sha256=sha(excluded_file),denominator=len(values))
        if key=='gsm_plus':result[key].update(identity_policy='revision_row_and_full_record',denominator=len(values),question_identity='shared_normalized_question_hash_for_isolation')
        if evalplus:
            result[key]['evalplus_data']=evalplus
            result[key]['evalplus_sha256']=sha(evalplus)
    write(output/'manifest.json',{'schema':'ordinary-benchmarks-v1','lock_hash':lock['lock_hash'],'benchmarks':result})
    return result
