"""Rebuild merged, identity-bound labels from receipts and print real bundle sizes.

No API calls. Never relies on partially overwritten summary or labels files.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

from label_exp002_pool import digest, rows, save
from label_exp002_parallel import validate


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=('coding', 'if'), required=True)
    p.add_argument('--index', required=True)
    p.add_argument('--records', required=True)
    p.add_argument('--labels-dir', required=True)
    p.add_argument('--prior-label-dir')
    p.add_argument('--task-archive', help='Optional prepared IF empty-task directory; task labels stay separate')
    p.add_argument('--output', required=True)
    p.add_argument('--merge-config', default='configs/ordinary/exp002_merged_skills_v1.json')
    p.add_argument('--source-taxonomy', default='configs/ordinary/exp002_label_taxonomy.json')
    args = p.parse_args()
    output = Path(args.output)
    if output.exists() or output.with_suffix('.zip').exists():
        raise ValueError('Use a new output directory; published bundles are immutable')
    index, records = rows(args.index), rows(args.records)
    if len(index) != len(records) or len({x['id'] for x in index}) != len(index):
        raise ValueError('Pool length/unique IDs mismatch')
    index_hash, records_hash = digest(index), digest(records)
    taxonomy = json.loads(Path(args.source_taxonomy).read_text(encoding='utf8'))
    config = json.loads(Path(args.merge_config).read_text(encoding='utf8'))
    domain = config['domains'][args.domain]
    mapping, definitions = domain['mapping'], domain['definitions']
    if (config['source_taxonomy_version'] != taxonomy['version']
            or set(mapping) != set(taxonomy['domains'][args.domain]['allowed_skills'])
            or set(mapping.values()) != set(definitions)):
        raise ValueError('Merge/source taxonomy mismatch')
    sources = []
    for dirname in [args.labels_dir] + ([args.prior_label_dir] if args.prior_label_dir else []):
        directory = Path(dirname)
        if (directory / 'active.lock').exists():
            raise ValueError('Stop original labeler before export: ' + str(directory))
        binding = json.loads((directory / 'binding.json').read_text(encoding='utf8'))
        if (binding['domain'] != args.domain or binding['index_hash'] != index_hash
                or binding['records_hash'] != records_hash or binding['taxonomy_hash'] != digest(taxonomy)):
            raise ValueError('Original identity binding mismatch: ' + str(directory))
        sources.append((directory, digest(binding)))
    task_ids, task_provenance, task_binding, task_taxonomy = set(), {}, None, None
    task_rows, task_exclusions = [], []
    if args.task_archive:
        if args.domain != 'if':
            raise ValueError('Task archive is only supported for IF')
        task_root = Path(args.task_archive)
        task_receipts = task_root / 'task-annotation-receipts'
        if (task_receipts / 'active.lock').exists():
            raise ValueError('Stop supplemental labeler before exporting')
        preparation = json.loads((task_root / 'manifest.json').read_text(encoding='utf8'))
        task_index = rows(task_root / 'pool-index.jsonl.gz')
        task_records = rows(task_root / 'canonical-records.jsonl.gz')
        provenance_rows = rows(task_root / 'original-label-provenance.jsonl.gz')
        task_taxonomy = json.loads((task_root / 'taxonomy.json').read_text(encoding='utf8'))
        task_binding = json.loads((task_receipts / 'binding.json').read_text(encoding='utf8'))
        if (preparation['source_index_hash'] != index_hash or preparation['source_records_hash'] != records_hash
                or preparation['selected_index_hash'] != digest(task_index)
                or preparation['selected_records_hash'] != digest(task_records)
                or preparation['provenance_hash'] != digest(provenance_rows)
                or preparation['taxonomy_hash'] != digest(task_taxonomy)
                or task_binding['index_hash'] != digest(task_index)
                or task_binding['records_hash'] != digest(task_records)
                or task_binding['taxonomy_hash'] != digest(task_taxonomy) or task_binding['domain'] != 'if'):
            raise ValueError('Supplemental archive binding mismatch')
        full_rows = {r['id']:(x,r) for x,r in zip(index,records)}
        task_ids = {x['id'] for x in task_index}
        if (len(task_ids) != len(task_index) or len(task_index) != len(task_records)
                or [x['id'] for x in task_index] != [x['id'] for x in provenance_rows]):
            raise ValueError('Supplemental duplicate/order mismatch')
        for entry, record in zip(task_index,task_records):
            if full_rows.get(entry['id']) != (entry,record):
                raise ValueError('Supplemental row differs from original pool')
        task_provenance = {x['id']:x for x in provenance_rows}
    exported, exclusions = [], []
    counts, old_counts, origins, tokens = Counter(), Counter(), Counter(), Counter()
    unknown_usage = 0
    for n, (entry, record) in enumerate(zip(index, records), 1):
        if any(entry[k] != record.get(k) for k in ('id', 'content_hash', 'source')):
            raise ValueError('Canonical identity mismatch')
        messages = record['messages']
        if (len(messages) < 2 or messages[-1]['role'] != 'assistant'
                or messages[-2]['role'] != 'user'
                or any(set(m) != {'role', 'content'} or m['role'] not in ('system','user','assistant')
                       or not isinstance(m['content'], str) for m in messages)):
            raise ValueError('Invalid canonical dialogue')
        identity = dict(id=entry['id'], content_hash=entry['content_hash'], source=entry['source'],
                        context_hash=digest(messages[:-1]))
        accepted, attempts = None, []
        for directory, binding_hash in sources:
            path = directory / (digest(entry['id']) + '.json')
            if not path.exists():
                continue
            saved = json.loads(path.read_text(encoding='utf8'))
            if saved['identity'] != dict(identity, binding_hash=binding_hash):
                raise ValueError('Receipt identity mismatch: ' + str(path))
            try:
                raw = saved['response']
                choice = raw['choices'][0]
                if choice['finish_reason'] != 'stop':
                    raise ValueError('Incomplete response: ' + str(choice['finish_reason']))
                value = validate(json.loads(choice['message']['content']), taxonomy['domains'][args.domain], args.domain)
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                attempts.append(dict(directory=str(directory), error=str(exc), receipt_hash=digest(saved)))
                continue
            accepted = value, raw, saved, directory, binding_hash
            break
        if accepted is None:
            exclusions.append(dict(**identity, reason='no_valid_original_label', attempts=attempts))
        else:
            value, raw, saved, directory, binding_hash = accepted
            skills = sorted({mapping[s] for s in value['skills']})
            status = 'needs_review' if value['needs_review'] else 'labeled' if skills else 'unlabelable'
            exported.append(dict(**identity, domain=args.domain, skills=skills,
                original_skills=value['skills'], label_version=config['version'],
                needs_review=value['needs_review'], status=status,
                training_eligible=status == 'labeled', task_intent=value.get('task_intent'),
                provenance=dict(original_binding_hash=binding_hash, original_receipt_hash=digest(saved),
                                actual_model=raw.get('model'), source_taxonomy_hash=digest(taxonomy),
                                merge_config_hash=digest(config))))
            counts.update(skills)
            old_counts.update(value['skills'])
            origins[str(directory)] += 1
            usage = raw.get('usage')
            if isinstance(usage, dict):
                for key in ('prompt_tokens','completion_tokens','total_tokens'):
                    if type(usage.get(key)) is int:
                        tokens[key] += usage[key]
            else:
                unknown_usage += 1
            if entry['id'] in task_ids:
                prior = task_provenance[entry['id']]
                if value['skills'] or prior['original_receipt_hash'] != digest(saved):
                    raise ValueError('Supplemental origin is not this empty original label')
                path = task_receipts / (digest(entry['id']) + '.json')
                if not path.exists():
                    task_exclusions.append(dict(**identity, reason='missing_task_receipt'))
                else:
                    task_saved = json.loads(path.read_text(encoding='utf8'))
                    if task_saved['identity'] != dict(identity, binding_hash=digest(task_binding)):
                        raise ValueError('Supplemental receipt identity mismatch')
                    try:
                        task_raw = task_saved['response']
                        choice = task_raw['choices'][0]
                        if choice['finish_reason'] != 'stop':
                            raise ValueError('Incomplete task response')
                        task_value = validate(json.loads(choice['message']['content']), task_taxonomy['domains']['if'], 'if')
                    except (KeyError,ValueError,TypeError,IndexError) as exc:
                        task_exclusions.append(dict(**identity, reason=str(exc)))
                    else:
                        task_rows.append(dict(**identity, domain='if', skills=task_value['skills'],
                            label_version=task_taxonomy['version'], needs_review=task_value['needs_review'],
                            original_needs_review=value['needs_review'], task_intent=task_value.get('task_intent'),
                            training_eligible=False, selection_eligible=False,
                            provenance=dict(original_receipt_hash=digest(saved),
                                task_receipt_hash=digest(task_saved), task_binding_hash=digest(task_binding),
                                actual_model=task_raw.get('model'))))
        if n % 1000 == 0 or n == len(index):
            print(f'Scanned {n}/{len(index)}; exported={len(exported)}; excluded={len(exclusions)}', flush=True)
    if args.task_archive and len(task_rows) + len(task_exclusions) != len(task_ids):
        raise ValueError('Some supplemental IDs have no valid original empty label')
    output.mkdir(parents=True)
    with (output / 'labels.jsonl.gz').open('wb') as binary:
        with gzip.GzipFile(filename='', fileobj=binary, mode='wb', mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf8') as stream:
                for row in exported:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(',',':')) + '\n')
    save(output / 'skills.json', dict(schema='exp002-merged-skill-catalog-v1', version=config['version'],
         domain=args.domain, definitions=definitions, multi_label=True))
    save(output / 'merge-config.json', config)
    save(output / 'source-taxonomy.json', taxonomy)
    save(output / 'source-bindings.json', [dict(directory=str(d), binding=json.loads(
         (d / 'binding.json').read_text(encoding='utf8'))) for d, _ in sources])
    save(output / 'exclusions.json', exclusions)
    if args.task_archive:
        with gzip.open(output / 'if-task-labels.jsonl.gz','wt',encoding='utf8') as stream:
            for row in task_rows:
                stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':')) + '\n')
        save(output / 'if-task-taxonomy.json',task_taxonomy)
        save(output / 'if-task-exclusions.json',task_exclusions)
        save(output / 'if-task-binding.json',task_binding)
        task_counts = Counter(s for r in task_rows for s in r['skills'])
        save(output / 'if-task-summary.json',dict(total=len(task_ids), labeled=len(task_rows),
            complete=len(task_rows)==len(task_ids), excluded=len(task_exclusions),
            review=sum(r['needs_review'] for r in task_rows), empty=sum(not r['skills'] for r in task_rows),
            skill_counts=dict(task_counts), training_eligible=False,selection_eligible=False))
    save(output / 'summary.json', dict(total=len(index), labeled=len(exported),
        complete=len(exported) == len(index), excluded=len(exclusions),
        empty=sum(not x['skills'] for x in exported), review=sum(x['needs_review'] for x in exported),
        training_eligible=sum(x['training_eligible'] for x in exported),
        skill_counts={s:counts[s] for s in definitions}, original_skill_counts=dict(old_counts),
        origins=dict(origins), historical_selected_response_tokens=dict(tokens), unknown_usage=unknown_usage))
    (output / 'README.txt').write_text(
        'Versioned merged annotation bundle. Join by ID, verify content_hash/source/context identity.\n'
        'Read skills.json and merge-config.json before use; do not use legacy skills.json.\n'
        'Multi-label remaps are deduplicated within each ID. Original labels/provenance are retained.\n'
        'needs_review and empty rows are not accepted training annotations. training_eligible is only\n'
        'an annotation gate, not proof of quality, train split membership or training authorization.\n'
        'exclusions.json records rows with no valid response; complete=false requires explicit handling.\n'
        'IF task_* supplemental labels remain separate; exclude those task-only rows in training.\n'
        'Do not feed this new schema directly into legacy labels_apply without adapting its contract.\n'
        'Original datasets/responses remain on the executing site; no reference answers are included.\n', encoding='utf8')
    files = {p.name:dict(bytes=p.stat().st_size, sha256=file_hash(p)) for p in sorted(output.iterdir())}
    save(output / 'manifest.json', dict(schema='exp002-merged-label-bundle-v1', version=config['version'],
        domain=args.domain, source_index_hash=index_hash, source_records_hash=records_hash,
        merge_config_hash=digest(config), total=len(index), exported=len(exported),
        complete=len(exported) == len(index),
        task_annotation_complete=(len(task_rows) == len(task_ids)) if args.task_archive else None,
        files=files))
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.iterdir()):
            bundle.write(path, arcname=output.name + '/' + path.name)
    print('\nBundle complete (CPU only, no API). Sizes:', flush=True)
    for path in sorted(output.iterdir()) + [archive]:
        size = path.stat().st_size
        print(f'{path.name}: {size:,} bytes ({size / 1024 / 1024:.2f} MiB)', flush=True)
    print('ZIP SHA256:', file_hash(archive), flush=True)


if __name__ == '__main__':
    main()
