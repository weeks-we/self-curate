"""Read-only summary of saved label API receipts; no network requests."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    args = p.parse_args()
    root = Path(args.directory)
    finish, tokens, skills = Counter(), Counter(), Counter()
    count = unknown = 0
    for path in root.glob('*.json'):
        if len(path.stem) != 64:
            continue
        d = json.loads(path.read_text(encoding='utf8'))
        if 'response' not in d:
            continue
        r = d['response']
        count += 1
        finish.update([r['choices'][0].get('finish_reason')])
        usage = r.get('usage')
        if not isinstance(usage, dict):
            unknown += 1
            continue
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            if type(usage.get(k)) is int:
                tokens[k] += usage[k]
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        if type(reasoning) is int:
            tokens['reasoning_tokens'] += reasoning
    labels = []
    if (root/'labels.jsonl.gz').exists():
        with gzip.open(root/'labels.jsonl.gz','rt',encoding='utf8') as f:
            labels = [json.loads(x) for x in f]
        skills.update(s for row in labels for s in row['skills'])
    print(json.dumps(dict(receipts=count, finish_reasons=dict(finish), tokens=dict(tokens),
        unknown_usage=unknown, skill_counts=dict(skills), accepted=len(labels),
        needs_review=sum(x['needs_review'] for x in labels),
        empty=sum(not x['skills'] for x in labels)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
