"""Preserve failed pre-Trainer work and authorize one identity-bound retry."""
import argparse
from pathlib import Path
from self_curate.experiments.ordinary.common import digest,read
from self_curate.experiments.ordinary.training_prestart import proof,NAME
from self_curate.training.recovery import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-dir',required=True);p.add_argument('--log',required=True)
    args=p.parse_args();rd=Path(args.round_dir).resolve()
    body=proof(rd,args.log);receipt={**body,'hash':digest(body)};target=rd/NAME
    if target.exists():
        if read(target)!=receipt:raise ValueError('Existing retry proof differs; refusing overwrite')
    else:atomic_json(target,receipt)
    print('PASS one pre-Trainer retry authorized; no files removed, caches preserved, no GPU started')
if __name__=='__main__':main()
