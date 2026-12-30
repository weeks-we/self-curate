"""Frozen V1 per-data/per-scope metric mappings; original scoring identities survive refresh."""
from dataclasses import dataclass
from types import MappingProxyType
import math
from self_curate.contracts import digest

METRICS = ("nll", "entropy")

def metric_key(metric, spec):
    return metric if spec.scope == "assistant" else f"{metric}@{spec.scope}:{spec.skill}"

def definition_hash(spec):
    return digest({k:v for k,v in spec.to_dict().items() if k != "computation_hash"})

@dataclass(frozen=True)
class MetricEntry:
    value: float
    model_hash: str
    spec_hash: str
    produced_round: int
    evidence: str
    content_hash: str
    tokenization_hash: str
    definition_hash: str

@dataclass(frozen=True)
class MetricSnapshot:
    round_index: int
    model_hash: str
    program_hash: str
    exposure_hash: str
    mapping: object
    snapshot_hash: str = ""

    def __post_init__(self):
        copied = {}
        for data_id, row in self.mapping.items():
            for key, entry in row.items():
                if not isinstance(entry, MetricEntry) or not math.isfinite(entry.value):
                    raise ValueError("Historical metrics require finite, traced values")
            copied[data_id] = MappingProxyType(dict(row))
        object.__setattr__(self, "mapping", MappingProxyType(copied))
        expected = digest({k:v for k,v in self.to_dict().items() if k != "snapshot_hash"})
        if self.snapshot_hash and self.snapshot_hash != expected:
            raise ValueError("Metric snapshot checksum changed")
        object.__setattr__(self, "snapshot_hash", expected)

    def value(self, data_id, metric):
        entry = self.mapping.get(data_id, {}).get(metric)
        return None if entry is None else entry.value

    def summary(self):
        counts = {}
        for row in self.mapping.values():
            for metric, entry in row.items():
                key = (metric,entry.model_hash,entry.produced_round)
                counts[key] = counts.get(key,0)+1
        return [{"metric":k[0],"model_hash":k[1],"round":k[2],"rows":n} for k,n in sorted(counts.items())]

    def to_dict(self):
        return {"schema":"v1-metric-snapshot-v1","round":self.round_index,
                "model_hash":self.model_hash,"program_hash":self.program_hash,
                "exposure_hash":self.exposure_hash,"snapshot_hash":self.snapshot_hash,
                "mapping":{i:{k:{"value":e.value,"model_hash":e.model_hash,
                                    "spec_hash":e.spec_hash,"round":e.produced_round,
                                    "evidence":e.evidence,"content_hash":e.content_hash,
                                    "tokenization_hash":e.tokenization_hash,"definition_hash":e.definition_hash}
                                for k,e in row.items()} for i,row in self.mapping.items()}}

    @classmethod
    def from_dict(cls,payload):
        if payload.get("schema") != "v1-metric-snapshot-v1" or not payload.get("snapshot_hash"):
            raise ValueError("Missing or unsupported metric snapshot identity")
        mapping = {i:{k:MetricEntry(e["value"],e["model_hash"],e["spec_hash"],e["round"],
                                   e["evidence"],e["content_hash"],e["tokenization_hash"],e["definition_hash"])
                      for k,e in row.items()} for i,row in payload["mapping"].items()}
        return cls(payload["round"],payload["model_hash"],payload["program_hash"],payload["exposure_hash"],mapping,payload["snapshot_hash"])

def build_snapshot(records, *, round_index, model_hash, program_hash, exposure_hash, previous=None):
    records = tuple(records)
    if previous is not None:
        validate_snapshot(previous,records)
    mapping = {}
    for record in records:
        row = dict(previous.mapping.get(record.data_id,{}) if previous else {})
        # Prefer the actual current scorer, retaining previously frozen values otherwise.
        signals = sorted(record.signals,key=lambda s:s.model_ref.model_hash == model_hash)
        for signal in signals:
            for metric in METRICS:
                value = getattr(signal,metric,None)
                if value is None:continue
                key = metric_key(metric,signal.spec)
                if key in row and signal.model_ref.model_hash != model_hash:continue
                old = row.get(key)
                if old and old.model_hash == signal.model_ref.model_hash and old.spec_hash == signal.spec.spec_hash:continue
                row[key] = MetricEntry(float(value),signal.model_ref.model_hash,signal.spec.spec_hash,
                                       round_index if signal.model_ref.model_hash == model_hash else 0,
                                       signal.provenance[0].uri,record.content_hash,
                                       digest(record.tokenization.to_dict()),definition_hash(signal.spec))
        mapping[record.data_id] = row
    return MetricSnapshot(round_index,model_hash,program_hash,exposure_hash,mapping)

def validate_snapshot(snapshot, records):
    by_id = {r.data_id:r for r in records}
    if set(snapshot.mapping) != set(by_id):
        missing = sorted(set(snapshot.mapping) - set(by_id))[:5]
        extra = sorted(set(by_id) - set(snapshot.mapping))[:5]
        raise ValueError(f"Metric snapshot pool changed missing={missing} extra={extra}")
    for i,row in snapshot.mapping.items():
        for metric,entry in row.items():
            if entry.content_hash != by_id[i].content_hash:raise ValueError(f"Content changed for {i}/{metric}")
            if entry.tokenization_hash != digest(by_id[i].tokenization.to_dict()):raise ValueError(f"Tokenization changed for {i}/{metric}")
    return True
