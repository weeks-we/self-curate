"""Method registry: the single place that says what exists and what is blocked.

A row is a claim about this repository, not about the paper.  ``status`` follows
the protocol's ladder and nothing may jump from ``implemented`` to a completed
experiment: only a run receipt with real logs changes ``smoke_passed``.
"""

from __future__ import annotations

from .errors import BaselineError, Codes
from .interfaces import MethodSpec

UPSTREAM = {
    "superfiltering": (
        "https://github.com/tianyi-lab/Superfiltering",
        "f0764afa536ec910b994d1d6aa2b883354505f4f",
    ),
    "less": (
        "https://github.com/princeton-nlp/LESS",
        "8abf9628b9a814ac3045445eebc8ba3c908fdc78",
    ),
    "nice": (
        "https://github.com/JTWang2000/NICE",
        "9516c140158299e5d5c3ba82e235ed2d69132ed0",
    ),
    "uds": (
        "https://github.com/gfyddha/UDS",
        "ca7fd019ecfd1d3cacccfef6bebce84787e68343",
    ),
    "autoselection": (
        "https://github.com/w253/AutoSelection",
        "28be1ffb84fa7d1870de18c66d170ba279cdd80a",
    ),
    "claude_code": ("https://code.claude.com/docs/en/cli-reference", None),
}

METHODS: dict[str, MethodSpec] = {
    "base": MethodSpec(
        name="base",
        family="reference",
        track="none",
        status="implemented",
        adapter=None,
        notes="Evaluate M0 unchanged; never call a selector, never train.",
    ),
    "full": MethodSpec(
        name="full",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.simple.full:FullSelector",
        notes="All N pool rows; budget exception recorded in the manifest.",
    ),
    "random_static": MethodSpec(
        name="random_static",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.simple.random_static:RandomStaticSelector",
        notes="Seeded uniform sample without replacement over sorted IDs.",
    ),
    "length": MethodSpec(
        name="length",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.simple.length:LengthSelector",
        notes="Longest supervised answer tokens first; control group only.",
    ),
    "ppl_static": MethodSpec(
        name="ppl_static",
        family="static",
        track="A",
        status="blocked",
        adapter="self_curate.baselines.simple.ppl:PPLSelector",
        requires=("nll_cache",),
        notes="Static max response NLL; optional, needs a complete NLL cache.",
        table="extension",
    ),
    "gip_sc": MethodSpec(
        name="gip_sc",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.gip_sc.selector:GIPSCSelector",
        upstream="https://aclanthology.org/2026.emnlp-main.1814/",
        commit=None,
        requires=("encoder_vectors",),
        notes="GIP+SC: self-compression row-sum initial scores + residual greedy coverage; shared across target models.",
        table="static",
    ),
    "superfiltering": MethodSpec(
        name="superfiltering",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.superfiltering.adapter:SuperfilteringSelector",
        upstream=UPSTREAM["superfiltering"][0],
        commit=UPSTREAM["superfiltering"][1],
        requires=("proxy_model",),
        notes="Weak-model IFD with threshold filter then descending IFD; absolute K.",
    ),
    "less": MethodSpec(
        name="less",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.less.adapter:LESSSelector",
        upstream=UPSTREAM["less"][0],
        commit=UPSTREAM["less"][1],
        requires=("warmup_optimizer_state", "training_gradients", "dev_gradients"),
        notes="Adam-direction gradient features, Rademacher projection, weighted matching.",
    ),
    "nice": MethodSpec(
        name="nice",
        family="static",
        track="A",
        status="implemented",
        adapter="self_curate.baselines.nice.adapter:NICESelector",
        upstream=UPSTREAM["nice"][0],
        commit=UPSTREAM["nice"][1],
        requires=("warmup_optimizer_state", "rollouts", "reward_executor", "dev_gradients"),
        notes="Reward-weighted sequence-NLL policy gradient matched against training features.",
    ),
    "uds": MethodSpec(
        name="uds",
        family="online",
        track="B",
        status="implemented",
        adapter="self_curate.baselines.uds.trainer_adapter:UDSSelector",
        upstream=UPSTREAM["uds"][0],
        commit=UPSTREAM["uds"][1],
        requires=("logits",),
        notes="Nuclear-norm utility + FastJL queue diversity; selection-only updates.",
        table="dynamic",
    ),
    "random_dynamic": MethodSpec(
        name="random_dynamic",
        family="online",
        track="B",
        status="implemented",
        adapter="self_curate.baselines.controls.random_dynamic:RandomDynamicSelector",
        notes="Same stage/batch/budget as the online reference, random indices.",
        table="dynamic",
    ),
    "fixed_policy_refresh": MethodSpec(
        name="fixed_policy_refresh",
        family="online",
        track="B",
        status="implemented",
        adapter="self_curate.baselines.controls.fixed_policy:FixedPolicySelector",
        notes="One frozen scoring rule, signals refreshed from the current checkpoint.",
        table="dynamic",
    ),
    "frozen_controller": MethodSpec(
        name="frozen_controller",
        family="online",
        track="B",
        status="implemented",
        adapter="self_curate.baselines.controls.frozen_controller:FrozenControllerSelector",
        notes="Controller proposals always come from M0; the student still trains.",
        table="dynamic",
    ),
    "autoselection_k": MethodSpec(
        name="autoselection_k",
        family="search",
        track="A",
        status="blocked",
        adapter="self_curate.baselines.autoselection.bridge:AutoSelectionBridge",
        upstream=UPSTREAM["autoselection"][0],
        commit=UPSTREAM["autoselection"][1],
        requires=("controller_model", "broker"),
        notes="Recipe search with exact-K terminal cap; SAE is needed only for MONA/semdedup operators, which are rejected here.",
        table="search",
    ),
    "claude_code_fixed_pool": MethodSpec(
        name="claude_code_fixed_pool",
        family="agent",
        track="A",
        status="blocked",
        adapter="self_curate.baselines.claude_code.launcher:ClaudeCodeAgent",
        upstream=UPSTREAM["claude_code"][0],
        requires=("claude_cli", "api_credentials", "broker"),
        notes="Real CLI agent or mock; final test never mounted; broker enforces budget.",
        table="search",
    ),
    "ours": MethodSpec(
        name="ours",
        family="reference",
        track="B",
        status="not_implemented_here",
        adapter=None,
        notes="The project's own framework; this package must not replace or wrap it.",
        table="dynamic",
    ),
}


def get(name: str) -> MethodSpec:
    try:
        return METHODS[name]
    except KeyError as exc:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown baseline method", method=name) from exc


def resolve_adapter(spec: MethodSpec):
    if not spec.adapter:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Method has no selector adapter", method=spec.name)
    module_name, _, attribute = spec.adapter.partition(":")
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attribute)


def build(name: str, **kwargs):
    spec = get(name)
    factory = resolve_adapter(spec)
    return factory(**kwargs)


def table() -> list[dict]:
    return [METHODS[name].to_dict() for name in sorted(METHODS)]


def blocked() -> dict[str, list[str]]:
    return {
        spec.name: list(spec.requires)
        for spec in METHODS.values()
        if spec.status == "blocked"
    }
