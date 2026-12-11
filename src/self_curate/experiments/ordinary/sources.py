"""Workstation-only source resolution/download; compute jobs never use the network."""
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from .common import digest, read, write, jsonl, sha, run_id


def check_access(lock, output, *, include_models=False, storage=None):
    """Preparation-only HEAD checks; no weight/data bodies or credentials in reports."""
    from huggingface_hub import HfApi, get_token, hf_hub_url, get_hf_file_metadata, snapshot_download
    verify_lock(lock)
    token=get_token();api=HfApi(token=token);results={}
    for name,spec in lock['sources'].items():
        if spec['kind']=='git' or (spec['kind']=='model' and not include_models):continue
        row={'repo':spec['repo'],'revision':spec['revision'],'kind':spec['kind']}
        if storage:
            try:
                cached=snapshot_download(spec['repo'],repo_type=spec['kind'],revision=spec['revision'],cache_dir=Path(storage)/'hf',allow_patterns=spec.get('allow_patterns'),local_files_only=True)
                from .preparation_check import source_problem
                # Presence of one Parquet shard does NOT prove a wildcard dataset
                # snapshot is complete. Let snapshot_download reconcile its remote
                # inventory; it reuses existing bytes rather than redownloading.
                patterns=spec.get('allow_patterns',[])
                if isinstance(patterns,str):patterns=[patterns]
                wildcard_dataset=spec['kind']=='dataset' and (not patterns or any(any(c in p for c in '*?[') for p in patterns))
                standard_model=spec['kind']!='model' or bool(list(Path(cached).glob('*.safetensors.index.json'))) or (Path(cached)/'model.safetensors').is_file()
                if not wildcard_dataset and standard_model and source_problem(spec,cached) is None:
                    results[name]={**row,'status':'local_ready','path':str(Path(cached).resolve())};continue
            except Exception:
                pass  # Missing/incomplete local snapshot needs an actual remote permission check.
        try:
            info=api.repo_info(spec['repo'],repo_type=spec['kind'],revision=spec['revision'])
            if info.sha!=spec['revision']:raise ValueError('Pinned revision differs')
            import fnmatch
            files=[s.rfilename for s in info.siblings]
            patterns=spec.get('allow_patterns')
            if patterns:
                if isinstance(patterns,str):patterns=[patterns]
                files=[f for f in files if any(fnmatch.fnmatch(f,p) for p in patterns)]
            # Repository metadata may be public even when the model weights are gated.
            priority=('.safetensors','.bin') if spec['kind']=='model' else ('.parquet','.jsonl','.json','.csv')
            probe=next((f for suffix in priority for f in sorted(files) if f.endswith(suffix)),None)
            if not probe:raise ValueError('No required downloadable payload found')
            get_hf_file_metadata(hf_hub_url(spec['repo'],probe,repo_type=spec['kind'],revision=spec['revision']),token=token)
            results[name]={**row,'status':'remote_accessible','gated':getattr(info,'gated',None),'probe_file':probe}
        except Exception as exc:
            status=getattr(getattr(exc,'response',None),'status_code',None)
            # Do not serialize exception text, headers, tokens, or signed redirect URLs.
            results[name]={**row,'status':'blocked','error_type':type(exc).__name__,'http_status':status,
                           'remedy':'For gated models request access on HF with the token owner account; use HF_TOKEN with read/gated-repo permission. Check pinned revision, network and file availability otherwise.'}
    report={'schema':'ordinary-source-access-v1','lock_hash':lock['lock_hash'],'token_present':bool(token),
            'ready':all(r['status']!='blocked' for r in results.values()),'sources':results,
            'scope':'HEAD/read permissions or complete local snapshot; not a complete download seal'}
    write(output,report)
    return report


def resolve(registry, output):
    from huggingface_hub import HfApi
    api = HfApi()
    def one(item):
        name, spec = item
        if spec['kind']=='git' and re.fullmatch('[0-9a-f]{40}',spec.get('revision','')):
            # ls-remote does not advertise arbitrary SHA object IDs. Fetch verifies
            # availability at download time; do not accidentally replace a pin by HEAD.
            commit=spec['revision']
        elif spec['kind'] == 'git':
            result = subprocess.run(['git', 'ls-remote', spec['url'], spec.get('revision', 'HEAD')],
                                    capture_output=True, text=True, check=True, timeout=90)
            commit = result.stdout.split()[0]
        else:
            try:
                info = api.repo_info(spec['repo'], repo_type=spec['kind'], revision=spec.get('revision', 'main'))
            except Exception as exc:
                status=getattr(getattr(exc,'response',None),'status_code',None)
                raise ValueError('HF source resolution failed: '+name+' ('+type(exc).__name__+', HTTP '+str(status)+'). Check revision/network; gated Llama needs approved HF account and HF_TOKEN read permission.') from None
            commit = info.sha
        if not re.fullmatch('[0-9a-f]{40}', commit):
            raise ValueError('Source did not resolve to a commit: ' + name)
        return name, {**spec, 'revision': commit}
    sources = dict(ThreadPoolExecutor(6).map(one, registry['sources'].items()))
    lock = {'schema': 'ordinary-source-lock-v1', 'sources': sources, 'registry_hash': digest(registry)}
    lock['lock_hash'] = digest(lock)
    if Path(output).exists() and read(output) != lock:
        raise ValueError('Never overwrite an existing source lock; use a new path')
    write(output, lock)
    return lock


def verify_lock(lock):
    if lock.get('lock_hash') != digest({k:v for k,v in lock.items() if k != 'lock_hash'}):
        raise ValueError('Source lock hash mismatch')


def download(lock, storage, *, include_models=False, bindings_output=None):
    from huggingface_hub import snapshot_download
    verify_lock(lock)
    root = Path(storage)
    root.mkdir(parents=True, exist_ok=True)
    access=check_access(lock,root/('source-access-'+run_id()+'-'+lock['lock_hash'][:12]+'.json'),include_models=include_models,storage=root)
    if not access['ready']:
        blocked=[key for key,value in access['sources'].items() if value['status']=='blocked']
        raise ValueError('Source access blocked before download: '+', '.join(blocked)+'; see source-access report. Llama requires HF account approval and a read-permitted HF_TOKEN, not an inference API key.')
    results = {}
    for name, spec in lock['sources'].items():
        if spec['kind'] == 'model' and not include_models:
            continue
        if spec['kind'] == 'git':
            folder = root/'graders'/name
            from .preparation_check import source_problem
            if folder.exists() and source_problem(spec,folder):
                # Never repair/checkout over the previous experiment's working tree.
                folder=root/'graders'/(name+'-'+spec['revision'])
                if folder.exists() and source_problem(spec,folder):raise ValueError('Incomplete recovery checkout; preserve it and choose new storage: '+str(folder))
            if not folder.exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                folder.mkdir()
                subprocess.run(['git','-C',str(folder),'init'],check=True)
                subprocess.run(['git','-C',str(folder),'fetch','--depth','1',spec['url'],spec['revision']],check=True)
                if spec.get('sparse_paths'):
                    subprocess.run(['git','-C',str(folder),'sparse-checkout','init','--cone'],check=True)
                    subprocess.run(['git','-C',str(folder),'sparse-checkout','set',*spec['sparse_paths']],check=True)
                subprocess.run(['git','-C',str(folder),'checkout','--detach',spec['revision']],check=True)
            commit = subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
            if commit != spec['revision']:
                raise ValueError('Grader checkout mismatch: '+name)
            if source_problem(spec,folder):raise ValueError('Incomplete grader checkout: '+name)
            results[name] = str(folder.resolve())
        else:
            if access['sources'][name]['status']=='local_ready':
                results[name]=access['sources'][name]['path']
                continue
            path = snapshot_download(spec['repo'], repo_type=spec['kind'], revision=spec['revision'],
                                     cache_dir=root/'hf', allow_patterns=spec.get('allow_patterns'))
            from .preparation_check import source_problem
            problem=source_problem(spec,path)
            if problem:raise ValueError('Incomplete HF snapshot '+name+': '+problem+'; source='+spec.get('url',spec['repo']))
            results[name] = str(Path(path).resolve())
    target=Path(bindings_output) if bindings_output else root/'source-bindings.json'
    value={'lock_hash':lock['lock_hash'],'paths':results}
    if target.exists() and read(target)!=value:raise ValueError('Never replace existing source bindings; choose a new output')
    write(target,value)
    return results


def preview(lock, key, output, *, count=3):
    """Viewer API is a preview only: verify SHA before/after, never authorize formal training."""
    from huggingface_hub import HfApi
    verify_lock(lock)
    source = lock['sources'][key]
    api = HfApi()
    if not 1 <= count <= 100:
        raise ValueError('Preview limited to 100 records')
    before = api.dataset_info(source['repo']).sha
    if before != source['revision']:
        raise ValueError('Viewer latest no longer matches lock; use pinned snapshot')
    url = 'https://datasets-server.huggingface.co/rows?' + urlencode({
        'dataset':source['repo'],'config':source['config'],'split':source['split'],
        'offset':0,'length':count})
    with urlopen(url, timeout=90) as response:
        value = json.load(response)
    if api.dataset_info(source['repo']).sha != before:
        raise ValueError('Source changed during preview')
    jsonl(output, (r['row'] for r in value['rows']))
    write(str(output)+'.source.json', {'source':source,'preview':True,'count':len(value['rows']),
                                     'sha256':sha(output)})


def export_training(lock, bindings, key, output):
    """Read actual local Parquet from the pinned repository; never load a remote dataset script."""
    import pyarrow.parquet as pq
    import fnmatch
    verify_lock(lock)
    if bindings['lock_hash'] != lock['lock_hash']:
        raise ValueError('Bindings belong to a different source lock')
    spec = lock['sources'][key]
    root = Path(bindings['paths'][key])
    files = sorted(p for p in root.rglob('*.parquet')
                   if fnmatch.fnmatch(p.relative_to(root).as_posix(),spec['parquet_glob']))
    if not files:
        raise ValueError('No files matched pinned split: '+key)
    def records():
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
                yield from batch.to_pylist()
    jsonl(output, records())
    write(str(output)+'.source.json', {'source':spec,'preview':False,'lock_hash':lock['lock_hash'],
                                      'sha256':sha(output),'files':[{ 'name':p.name,'sha256':sha(p)} for p in files]})
