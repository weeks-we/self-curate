"""Retire only complete, evaluated branch checkpoints; keep durable audit receipts."""
from pathlib import Path
import shutil
from .common import read,write,sha,digest


def retire(folder,record,backend,expected):
    root=Path(folder).resolve()
    if not expected or set(record.get('evaluations',{}))!=set(expected):
        raise ValueError('Cannot retire a branch with incomplete/unexpected evaluations')
    for result in record['evaluations'].values():backend.verify_result(result)
    marker=root/'checkpoint-retirement.json'
    if marker.exists():
        receipt=read(marker)
        if receipt['model_identity']!=record['model']['identity']:raise ValueError('Retirement identity mismatch')
        if receipt['evaluation_hash']!=digest(record['evaluations']):raise ValueError('Retirement results changed')
    else:
        paths=[];metadata={}
        for item in record['model'].get('epoch_checkpoints',[]):
            model=item['model']
            if hasattr(backend,'verify_model'):backend.verify_model(model)
            path=model.get('base_path') if model.get('full_checkpoint') else model.get('adapter')
            if not path:continue
            path=Path(path)
            # Never accept base paths, directory links, or a neighboring run.
            if path.is_symlink() or not path.resolve().is_relative_to(root/'training') or not path.name.startswith('checkpoint-'):
                raise ValueError('Unsafe checkpoint retirement target')
            if not path.is_dir():raise ValueError('Checkpoint missing before retirement authorization')
            paths.append(str(path.resolve()))
            metadata[path.name]={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}
            for name in ('training-cost.json','trainer_state.json','config.json','adapter_config.json'):
                if (path/name).exists():write(root/'checkpoint-receipts'/path.name/name,read(path/name))
        receipt={'schema':'checkpoint-retirement-v1','model_identity':record['model']['identity'],
            'evaluation_hash':digest(record['evaluations']),'paths':paths,'files':metadata,'status':'authorized',
            'synthetic':backend.kind=='mock','note':'Weights/optimizer/RNG removed; results, logs, cost and checksums retained. Explicit new run required to retrain.'}
        write(marker,receipt)  # Durable authorization precedes mutation; restart finishes deletion.
    for name in receipt['paths']:
        path=Path(name)
        if path.is_symlink() or not path.resolve().is_relative_to(root/'training') or not path.name.startswith('checkpoint-'):
            raise ValueError('Unsafe resumed retirement target')
        if path.exists():shutil.rmtree(path)
    receipt['status']='retired';write(marker,receipt)
    return {'path':str(marker),'sha256':sha(marker),'status':'retired'}


def verify_retired(folder,record,backend,expected):
    marker=Path(folder)/'checkpoint-retirement.json'
    if not marker.exists():return False
    retire(folder,record,backend,expected)
    return True
