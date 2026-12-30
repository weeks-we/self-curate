"""Archive one exhausted initial-program correction after the LengthSelect fix.

Explicit operator action. Accepted form state and compute artifacts remain intact.
"""
import argparse
import datetime
import json
from pathlib import Path

from self_curate.contracts import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--stage', choices=['initial_program','inner_revision'], default='initial_program')
    args = parser.parse_args()
    root = Path(args.run).resolve()
    matches = []
    for path in root.rglob('*.correction.json'):
        saved = json.loads(path.read_text(encoding='utf8'))
        body = {k:v for k,v in saved.items() if k != 'hash'}
        if saved.get('hash') != digest(body):
            raise ValueError('Correction checksum mismatch '+str(path))
        errors = body.get('rejected_policy') or []
        print('Correction',path.relative_to(root),'stage',body.get('stage'),
              'substep',body.get('substep'),'rejections',len(errors),
              'last_error',str(errors[-1] if errors else '')[:600])
        last = errors[-1] if errors else ''
        targeted = (('EMPTY_RANGE' in last and 'None, None' in last)
                    or ('NO_EFFECTIVE_OPERATION' in last and 'LengthSelect' in last))
        if args.stage == 'inner_revision':
            targeted = 'NOOP_EDIT' in last
        if (body.get('role') == 'lopt' and body.get('stage') == args.stage
                and len(errors) >= 2
                and targeted):
            matches.append((path,body))
    print('Matching exhausted LengthSelect corrections',len(matches))
    for path,body in matches:
        print(path, 'substep',body.get('substep'),'identity',body.get('identity'))
    if not args.apply:
        return
    if len(matches) != 1:
        print('No files changed. Expected exactly one match; inspect the correction diagnostics above.')
        return
    path,body = matches[0]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archived = path.with_name(path.name+'.manual-retry-'+stamp)
    path.rename(archived)
    receipt = dict(schema='fixed-length-manual-retry-v1', identity=body['identity'],
                   substep=body.get('substep'), archived=str(archived),
                   correction_hash=digest(body), reason='Explicit retry after inactive-range fix',
                   accepted_state_modified=False)
    archived.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print('Archived correction only. Resume original run.')


if __name__ == '__main__':
    main()
