"""Deterministic signal enrichment fixture for V1 data-flow checks.

Uses the existing M1 ``make_signal``/``attach_signals`` contracts.  Values are
derived from the model version, so a model update changes both the ModelRef and
the metric values; this is a fixture producer, not a real forward pass.
"""

from __future__ import annotations

from self_curate.contracts import ArtifactRef, ModelRef, SignalSpec, digest
from self_curate.data.enrichment import attach_signals, make_signal
from self_curate.data.view import MetricView


def fixture_model_ref(tokenizer, *, version):
    return ModelRef(
        base_model_id="fixture-model",
        revision=str(version),
        weights_hash=digest({"version": str(version)}),
        tokenizer=tokenizer,
        parameterization="full",
    )


def fixture_signal_spec(model_ref):
    return SignalSpec(
        scope="assistant",
        reduction="token_mean",
        log_base="e",
        computation_id="fixture-forward-v1",
        computation_hash=digest({"model": model_ref.model_hash, "rule": "fixture"}),
    )


def enrich_records(records, model_ref):
    spec = fixture_signal_spec(model_ref)
    enriched = []
    for record in records:
        seed = int(digest({"id": record.data_id, "model": model_ref.model_hash})[:8], 16)
        signal = make_signal(
            record,
            model_ref,
            spec,
            provenance=(ArtifactRef("fixture://signal/" + model_ref.revision, digest({"revision": model_ref.revision})),),
            nll=(seed % 1000) / 1000.0,
            entropy=((seed >> 10) % 1000) / 1000.0,
        )
        enriched.append(attach_signals(record, (signal,)))
    return tuple(enriched)


def build_view(records, model_ref):
    enriched = enrich_records(records, model_ref)
    return MetricView(enriched), fixture_signal_spec(model_ref)
