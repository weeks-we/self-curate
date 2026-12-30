"""Verify device-only training config variants before expensive GPU recovery."""
import argparse
import copy
import json
from pathlib import Path

from self_curate.experiments.ordinary.common import digest, read
from self_curate.experiments.ordinary.training_authorization import NAME as AUTH_NAME, SCHEMA
from self_curate.experiments.ordinary.training_device_identity import NAME, UUID, _device, _load, _on
from self_curate.training.recovery import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--historical-gpu-uuid', action='append', default=[])
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    run = Path(args.run).resolve()
    if not (run / 'v3-state.json').is_file():
        raise ValueError('An existing saved run is required')
    bundle = read(run.parent / 'bundle' / 'bundle.json')
    config = bundle['config']
    config = read(config) if isinstance(config, str) else copy.deepcopy(config)
    hardware = config.get('hardware') or {}
    origin = hardware.get('role_gpu_uuid')
    if origin != hardware.get('compute_gpu_uuid') or not origin or not UUID.fullmatch(origin):
        raise ValueError('Frozen bundle must have the same single role/compute GPU')
    config['hardware'] = {'gpu_uuids': [origin]}
    config['resources'] = {**config.get('resources', {}), 'gpus': 1}
    _device(config)
    auth = read(run / AUTH_NAME)
    expected = {'schema': SCHEMA, 'run': str(run), 'config_hash': digest(config),
                'approved': True, 'scope': 'outer_training_frozen_config'}
    if auth != {**expected, 'hash': digest(expected)}:
        raise ValueError('Frozen source config does not exactly match original training approval')
    body = _load(config, run, auth) or {
        'schema': 'serial-training-device-bindings-v1', 'run': str(run),
        'authorization_hash': digest(auth), 'origin_gpu': origin, 'variants': {}}
    for uuid in [origin, args.gpu_uuid, *args.historical_gpu_uuid]:
        if not UUID.fullmatch(uuid):
            raise ValueError('Expected full physical GPU UUID')
        body['variants'][digest(_on(config, uuid))] = uuid
    requests = sorted(run.glob('round-*/v1-training-request.json'))
    if not requests:
        raise ValueError('No frozen training invocation; no metadata changed')
    for path in requests:
        h = read(path).get('config')
        if h not in body['variants']:
            raise ValueError('Unproven config difference in ' + str(path) +
                             '; supply its historical device UUID only if known')
        print(path.parent.name, 'verified device-only config', h, 'GPU', body['variants'][h])
    if args.apply:
        atomic_json(run / NAME, {**body, 'hash': digest(body)})
        print('Published device binding only; original authorization/requests/bundle unchanged')
    else:
        print('CHECK ONLY; no files changed')
    print('No model, GPU training, selection or NICE work performed')


if __name__ == '__main__':
    main()
