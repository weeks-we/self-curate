"""Read-only local asset/dependency inventory before and after network preparation."""
from pathlib import Path
import importlib.util
import importlib.metadata
from .common import read,write
from .sources import verify_lock


def source_problem(spec,path):
    path=Path(path)
    if not path.is_dir():return 'missing_directory'
    if spec['kind']=='git':
        import subprocess
        try:
            commit=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
            if commit!=spec['revision']:return 'revision_mismatch'
            # Includes modified, deleted and untracked files, but ignores normal ignored caches.
            if subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True).strip():return 'dirty_or_incomplete_checkout'
        except subprocess.CalledProcessError:return 'invalid_checkout'
    elif spec['kind']=='model':
        for name in ('config.json','tokenizer_config.json','tokenizer.json'):
            if not (path/name).is_file():return 'missing_'+name
        indexes=list(path.glob('*.safetensors.index.json'))
        if indexes:
            for shard in set(read(indexes[0])['weight_map'].values()):
                if not (path/shard).is_file():return 'missing_weight_shard:'+shard
        elif not list(path.glob('*.safetensors')):return 'missing_weights'
    else:
        pattern=spec.get('parquet_glob')
        if pattern and not any(p.is_file() for p in path.glob(pattern)):return 'missing_dataset_files:'+pattern
        for pattern in spec.get('allow_patterns',[]):
            if not any(p.is_file() for p in path.glob(pattern)):return 'missing_declared_files:'+pattern
    return None


def inspect(lock,bindings,environment,target):
    verify_lock(lock)
    if bindings.get('lock_hash')!=lock['lock_hash']:raise ValueError('Inventory source lock mismatch')
    assets=[]
    for key,spec in lock['sources'].items():
        path=bindings.get('paths',{}).get(key)
        problem=source_problem(spec,path) if path else 'missing_binding'
        assets.append({'key':key,'kind':spec['kind'],'revision':spec['revision'],'path':path,
                       'url':spec.get('url') or ('https://huggingface.co/'+('datasets/' if spec['kind']=='dataset' else '')+spec['repo']),
                       'status':'ready' if problem is None else 'needs_preparation','problem':problem})
    modules=[]
    for name in environment['required_modules_by_target'][target]:
        try:present=importlib.util.find_spec(name) is not None
        except (ImportError,ValueError,ModuleNotFoundError):present=False
        modules.append({'module':name,'available':present})
    expected=environment['required_inherited_transformers']
    try:actual=importlib.metadata.version('transformers')
    except importlib.metadata.PackageNotFoundError:actual=None
    ready=all(v['status']=='ready' for v in assets) and all(v['available'] for v in modules) and actual==expected
    return {'schema':'ordinary-preparation-check-v1','target':target,'ready':ready,'lock_hash':lock['lock_hash'],
            'assets':assets,'modules':modules,'transformers':{'expected':expected,'actual':actual},
            'scope':'file presence/revision and Python dependency discovery only; seal checksums, actual imports, model/tokenizer, graders and GPU smoke remain required'}


def check(lock_file,bindings_file,environment_file,target,output):
    value=inspect(read(lock_file),read(bindings_file),read(environment_file),target)
    write(output,value)
    return value
