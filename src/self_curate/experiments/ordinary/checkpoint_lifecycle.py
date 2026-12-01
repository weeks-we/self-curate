"""Retire only complete, evaluated branch checkpoints; keep durable audit receipts."""
from pathlib import Path
import shutil
from .common import read,write,sha,digest


def retire(folder,record,backend,expected,*,preserve_last=False):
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
        paths=[];metadata={};retained=[]
        checkpoints=record['model'].get('epoch_checkpoints',[])
        last=checkpoints[-1]['model'] if preserve_last and checkpoints else None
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
            if model is last:retained.append({'path':str(path.resolve()),'model':model})
            else:paths.append(str(path.resolve()))
            metadata[path.name]={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}
            for name in ('training-cost.json','trainer_state.json','config.json','adapter_config.json'):
                if (path/name).exists():write(root/'checkpoint-receipts'/path.name/name,read(path/name))
        receipt={'schema':'checkpoint-retirement-v1','model_identity':record['model']['identity'],
            'evaluation_hash':digest(record['evaluations']),'retained':retained,'paths':paths,'files':metadata,'status':'authorized',
            'synthetic':backend.kind=='mock','note':'Only listed paths retired; retained final checkpoints remain intact. Results, logs, cost and checksums retained.'}
        write(marker,receipt)  # Durable authorization precedes mutation; restart finishes deletion.
    for item in receipt.get('retained',[]):
        path=Path(item['path'])
        if not path.is_dir() or path.is_symlink() or not path.resolve().is_relative_to(root/'training'):
            raise ValueError('Retained final checkpoint missing/unsafe')
        if hasattr(backend,'verify_model'):backend.verify_model(item['model'])
        if {str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}!=receipt['files'][path.name]:
            raise ValueError('Retained final checkpoint changed')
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
