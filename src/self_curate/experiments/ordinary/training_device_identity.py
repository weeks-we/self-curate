"""Run-scoped serial device relocation without rewriting frozen invocations."""
import copy
import os
import re
from pathlib import Path

from .common import digest, read
from self_curate.training.recovery import atomic_json

NAME = 'training-device-bindings.json'
UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


def _device(config):
    hardware = config.get('hardware') or {}
    ids = hardware.get('gpu_uuids')
    if (config.get('profile') != 'framework_lora_dual4090'
            or config.get('training', {}).get('world_size') != 1
            or config.get('training', {}).get('dual4090_ddp')
            or set(hardware) != {'gpu_uuids'} or not isinstance(ids, list)
            or len(ids) != 1 or not isinstance(ids[0], str) or not UUID.fullmatch(ids[0])):
        raise ValueError('Device relocation requires the exact single-GPU LoRA config')
    return ids[0]


def _on(config, uuid):
    result = copy.deepcopy(config)
    result['hardware'] = {'gpu_uuids': [uuid]}
    return result


def _load(config, run, authorization):
    path = run / NAME
    if not path.is_file():
        return None
    saved = read(path)
    body = {k: v for k, v in saved.items() if k != 'hash'}
    if (saved.get('hash') != digest(body)
            or set(body) != {'schema', 'run', 'authorization_hash', 'origin_gpu', 'variants'}
            or body.get('schema') != 'serial-training-device-bindings-v1'
            or body.get('run') != str(run)
            or body.get('authorization_hash') != digest(authorization)
            or not isinstance(body.get('origin_gpu'), str) or not UUID.fullmatch(body['origin_gpu'])
            or not isinstance(body.get('variants'), dict)):
        raise ValueError('Training device binding identity changed')
    origin = _on(config, body['origin_gpu'])
    if digest(origin) != authorization.get('config_hash'):
        raise ValueError('Training recipe differs beyond the physical GPU mapping')
    for config_hash, uuid in body['variants'].items():
        if not isinstance(uuid, str) or not UUID.fullmatch(uuid) or digest(_on(origin, uuid)) != config_hash:
            raise ValueError('Training device variant differs beyond the GPU mapping')
    return body


def device_only_authorized(config, run, authorization):
    _device(config)
    body = _load(config, Path(run).resolve(), authorization)
    return bool(body and body['variants'].get(digest(config)) == _device(config))


def pin_training_config(config, *, run, round_index, origin_gpu):
    """Preserve old request hash; new rounds use original authorized config."""
    from .training_authorization import NAME as AUTH_NAME, SCHEMA
    run = Path(run).resolve()
    current = _device(config)
    auth_path = run / AUTH_NAME
    if not auth_path.is_file():
        return config
    auth = read(auth_path)
    auth_body = {k: v for k, v in auth.items() if k != 'hash'}
    expected = {'schema': SCHEMA, 'run': str(run), 'config_hash': auth.get('config_hash'),
                'approved': True, 'scope': 'outer_training_frozen_config'}
    if auth.get('hash') != digest(auth_body) or auth_body != expected:
        raise ValueError('Original training authorization is invalid')
    if not isinstance(origin_gpu, str) or not UUID.fullmatch(origin_gpu):
        raise ValueError('Missing frozen origin GPU')
    origin = _on(config, origin_gpu)
    if digest(origin) != auth_body['config_hash']:
        raise ValueError('Training config differs beyond a device-only relocation')
    scope = os.environ.get('DUAL4090_DEVICE_RUN')
    target = os.environ.get('DUAL4090_RESUME_UUID')
    if (not scope or Path(scope).resolve() != run or target != current
            or not (run / 'v3-state.json').is_file()):
        if current != origin_gpu:
            raise ValueError('Training device relocation is not bound to this saved run')
    body = _load(config, run, auth) or {
        'schema': 'serial-training-device-bindings-v1', 'run': str(run),
        'authorization_hash': digest(auth), 'origin_gpu': origin_gpu, 'variants': {}}
    if body['origin_gpu'] != origin_gpu:
        raise ValueError('Frozen origin GPU changed')
    body['variants'].update({digest(origin): origin_gpu, digest(config): current})
    request = run / f'round-{round_index}' / 'v1-training-request.json'
    wanted = read(request).get('config') if request.is_file() else digest(origin)
    if wanted not in body['variants']:
        raise ValueError('Saved training request has an unverified historical device config')
    selected = _on(origin, body['variants'][wanted])
    path = run / NAME
    receipt = {**body, 'hash': digest(body)}
    if not path.is_file() or read(path) != receipt:
        atomic_json(path, receipt)
    return selected


def execution_devices(config, round_dir):
    """Use an explicit validated run override only for physical execution."""
    run = Path(round_dir).resolve().parent
    target = os.environ.get('DUAL4090_RESUME_UUID')
    scope = os.environ.get('DUAL4090_DEVICE_RUN')
    if not target or not scope or Path(scope).resolve() != run:
        return None
    if not (run / NAME).is_file():
        return None
    if not UUID.fullmatch(target) or not (run / 'v3-state.json').is_file():
        raise ValueError('Invalid training device resume scope')
    from .training_authorization import authorized, NAME as AUTH_NAME
    if not authorized(config, round_dir):
        raise ValueError('Training device execution has no matching authorization')
    body = _load(config, run, read(run / AUTH_NAME))
    if not body or body['variants'].get(digest(_on(config, target))) != target:
        raise ValueError('Physical training GPU has no validated device binding')
    return [target]
