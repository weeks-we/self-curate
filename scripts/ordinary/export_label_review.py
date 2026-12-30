"""Export completed pilot labels with full source dialogue for human review."""
import argparse
import gzip
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--labels', required=True)
p.add_argument('--records', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
with gzip.open(a.labels, 'rt', encoding='utf8') as f:
    labels = {r['id']:r for r in map(json.loads, f)}
result = []
with open(a.records, encoding='utf8') as f:
    for row in map(json.loads, f):
        if row['id'] in labels:
            label = labels[row['id']]
            if row['content_hash'] != label['content_hash'] or row['source'] != label['source']:
                raise ValueError('Review source identity mismatch')
            result.append(dict(id=row['id'], messages=row['messages'], label=label))
if len(result) != len(labels):
    raise ValueError('Some labeled IDs were not recovered')
Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print('Exported',len(result),'review cases to',a.output)
