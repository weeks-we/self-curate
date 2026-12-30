"""Explicit per-run authorization without editing frozen experiment configs."""
from pathlib import Path
from .common import digest, read

SCHEMA = 'framework-training-authorization-v1'
NAME = 'framework-training-authorization.json'

def authorized(config, round_dir):
    if config.get('approved') is True:
        return True
    if config.get('profile') != 'framework_lora_dual4090':
        return False
    run = Path(round_dir).resolve().parent
    path = run / NAME
    if not path.is_file():
        return False
    receipt = read(path)
    body = {k:v for k,v in receipt.items() if k != 'hash'}
    if receipt.get('hash') != digest(body):
        raise ValueError('Training authorization checksum changed')
    if body != {
            'schema':SCHEMA, 'run':str(run), 'config_hash':digest(config),
            'approved':True, 'scope':'outer_training_frozen_config'}:
        expected = {'schema':SCHEMA, 'run':str(run), 'config_hash':body.get('config_hash'),
                    'approved':True, 'scope':'outer_training_frozen_config'}
        if body != expected:
            raise ValueError('Training authorization differs from frozen config/run')
        from .training_device_identity import device_only_authorized
        if not device_only_authorized(config, run, receipt):
            raise ValueError('Training authorization differs from frozen config/run')
    return True

def never_started(config, round_dir):
    """Only a frozen invocation with no native launch artifacts may start fresh."""
    path = Path(round_dir)
    if (config.get('profile') != 'framework_lora_dual4090'
            or not (path.resolve().parent/NAME).is_file()):
        return False
    if not authorized(config, path):
        return False
    if (path/'training-job.json').exists():
        return False
    native = path/'training'
    if native.exists() and (not native.is_dir() or any(native.iterdir())):
        return False
    request = path/'v1-training-request.json'
    return request.is_file() and read(request).get('config') == digest(config)
