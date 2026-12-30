"""Authorize the existing run's frozen training config; performs no training."""
import argparse
from pathlib import Path
from self_curate.experiments.ordinary.common import read, digest
from self_curate.experiments.ordinary.training_authorization import SCHEMA, NAME
from self_curate.training.recovery import atomic_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--approve',action='store_true',required=True)
    args=parser.parse_args()
    run=Path(args.run).resolve()
    requests=list(run.glob('round-*/v1-training-request.json'))
    if not requests:
        raise ValueError('No frozen training invocation; this command cannot create a new run')
    hashes={read(p).get('config') for p in requests}
    if len(hashes)!=1 or not all(isinstance(h,str) and len(h)==64 for h in hashes):
        raise ValueError('Frozen invocation config identities disagree')
    # Bundle contains the original config; the serial trainer replaces hardware
    # deterministically. The request hash is authoritative for that effective copy.
    body={'schema':SCHEMA,'run':str(run),'config_hash':next(iter(hashes)),
          'approved':True,'scope':'outer_training_frozen_config'}
    receipt={**body,'hash':digest(body)}
    target=run/NAME
    if target.exists():
        if read(target)!=receipt:raise ValueError('Existing authorization differs; refusing overwrite')
    else:
        atomic_json(target,receipt)
    print('APPROVED frozen outer-training config for',run)
    print('No model/GPU started; config, selected manifest and NICE assets unchanged')

if __name__=='__main__':main()
