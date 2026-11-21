"""Durable native-label snapshots, coverage/length reports and future split publication."""
from pathlib import Path
from .common import read,write,sha,run_id
from .finalize_labels import finalize,LabelCoverageError


def publish_labels(plan,completion,output):
    root=Path(output).resolve();base=root/'data-labels';base.mkdir(exist_ok=True);publications={};distributions={}
    for domain in plan['config']['domains']:
        pool=Path(plan['pools'][domain]);source=read(pool/'manifest.json')
        if sha(pool/'pool.jsonl')!=source['pool_sha256'] or any(j['pool_sha256']!=source['pool_sha256'] for j in plan['jobs'] if j['domain']==domain):
            raise ValueError('Label publication source differs from frozen training pool')
        identity={'plan_hash':plan['plan_hash'],'source_pool_sha256':source['pool_sha256'],'domain':domain,
            'per_skill':plan['config']['postprocessing']['task_split_per_skill'],'seed':plan['config']['seed']}
        target=base/domain
        if target.exists():
            receipt=read(target/'publication.json')
            if receipt['identity']!=identity:raise ValueError('Label publication identity changed')
            for name,checksum in receipt['files'].items():
                file=target/name
                if not file.resolve().is_relative_to(target.resolve()) or sha(file)!=checksum:raise ValueError('Published labels changed')
        else:
            stage=base/('pending-'+domain+'-'+run_id());status='published';issue=None
            try:
                finalize(pool,stage,completed_run=root,per_skill=identity['per_skill'],seed=identity['seed'],coding=domain=='coding',_completion=completion,_frozen=plan)
            except LabelCoverageError as exc:
                status='labels_saved_development_coverage_pending';issue=str(exc)
            receipt={'schema':'ordinary-native-label-publication-v1','identity':identity,'status':status,
                'coverage_issue':issue,'synthetic':completion['backend']=='mock','source_pool':str(pool.resolve()),
                'files':{p.name:sha(p) for p in sorted(stage.iterdir()) if p.is_file()}}
            write(stage/'publication.json',receipt)
            # Atomic publication only within this run's label root; incomplete stages remain as evidence.
            if not stage.resolve().is_relative_to(base) or not target.resolve().is_relative_to(base):raise ValueError('Unsafe label publication path')
            stage.rename(target)
        publications[domain]={'status':receipt['status'],'path':str(target),'publication_sha256':sha(target/'publication.json'),
            'labels_path':str(target/'labels.jsonl'),'labels_sha256':sha(target/'labels.jsonl'),
            'distribution_path':str(target/'distribution.json'),'distribution_sha256':sha(target/'distribution.json')}
        distributions[domain]=read(target/'distribution.json')
    write(root/'label-summary.json',{'schema':'ordinary-label-summary-v1','plan_hash':plan['plan_hash'],
        'policy':'native-only; unmapped deferred; no paid teacher; all original IDs and source/tokenizer identities preserved',
        'domains':publications,'distributions':distributions})
    lines=['# Dataset labels and coverage','',
        'Native labels only; missing labels are deferred. Multi-label percentages need not sum to100%.',
        'Development shortage does not fabricate labels or duplicate tasks; snapshots and distributions are retained.',
        '', '| Domain | Examples | Unmapped | Multi-label | Development status |', '|---|---:|---:|---:|---|']
    for domain,d in distributions.items():
        lines.append('| '+str(domain)+' | '+str(d['unique_examples'])+' | '+str(len(d['missing_label_ids']))+' | '+str(d['multi_label_examples'])+' | '+publications[domain]['status']+' |')
    lines+=['','| Domain | Skill | Training pool count | Development-eligible count | Target | Shortfall |','|---|---|---:|---:|---:|---:|']
    target_count=plan['config']['postprocessing']['task_split_per_skill']
    for domain,d in distributions.items():
        for skill,count in d['skill_memberships'].items():
            eligible=d['development_skill_memberships'].get(skill,0)
            lines.append(f'| {domain} | {skill} | {count} | {eligible} | {target_count} | {max(0,target_count-eligible)} |')
    lines+=['','| Domain | Length field | Count | Missing | Median | P95 | Max |','|---|---|---:|---:|---:|---:|---:|']
    for domain,d in distributions.items():
        for field,stat in d['lengths'].items():
            lines.append('| '+' | '.join(str(v) if v is not None else '' for v in (domain,field,stat['count'],stat['missing'],stat.get('median'),stat.get('p95'),stat.get('max')))+' |')
    (root/'LABEL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'summary_path':str(root/'label-summary.json'),'summary_sha256':sha(root/'label-summary.json'),
        'report_path':str(root/'LABEL_REPORT.md'),'report_sha256':sha(root/'LABEL_REPORT.md'),'domains':publications}
