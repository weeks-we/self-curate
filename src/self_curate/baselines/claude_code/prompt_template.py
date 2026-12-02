"""Task prompt for the external agent.  Template only; the broker enforces limits."""

from __future__ import annotations

TASK_TEMPLATE = """\
You select training samples for a supervised fine-tuning run.

Domain: {domain}
Student initial checkpoint: {student_id}
Candidate pool: {pool_rows} rows, IDs are opaque strings. Read them with the tools.
Output: exactly {k} unique sample_id values that all exist in the pool.

Allowed: read training samples, inspect allowed statistics, run filtering code in
your workspace, request development feedback through the broker tools.
Forbidden: generating or rewriting training samples, changing the trainer,
evaluator or budget, reading the final test set, using data outside the pool.

Budget: at most {max_evaluations} full training evaluations, {max_reads} sample reads,
and a hard controller budget of {max_cost_usd} USD. Selection is model-independent:
this dataset is searched once and the resulting IDs are reused by every student
model. Do not annotate or pay to label the whole pool; inspect only the bounded
samples the broker returns, and stop when the selection is final.

Final test is not mounted.

Objective: improve {dev_metric} on the frozen development split. Ties break on
the pre-registered cost rule.

Before every submission, verify IDs, count, uniqueness and availability. Keep
the code, parameters and explanation you used. Base every claim on feedback the
broker actually returned; never invent a training result.

When the budget is exhausted, finalize the best legal candidate you materialized.
If there is no legal candidate, fail explicitly.

Record your result in {output_file} as JSON:
{{"selection_hash": "...", "ids": ["..."], "recipe": {{...}}, "explanation": "..."}}
"""


def render_task(
    *,
    domain,
    student_id,
    pool_rows,
    k,
    max_evaluations,
    max_reads,
    dev_metric,
    output_file="output/selection.json",
    max_cost_usd=None,
    extra="",
):
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if max_cost_usd is None or float(max_cost_usd) <= 0:
        raise ValueError("max_cost_usd is a required hard budget")
    if int(max_evaluations) == 0:
        return (
            f"Select exactly {k} unique sample_id values from the {pool_rows} {domain} training rows.\n"
            "This is one model-independent selection, with no training or development feedback.\n"
            "Read data/pool_index.jsonl and manifests/pool.json using the CLI file tools; "
            "the bounded index contains the supplied prompts and answers. "
            "No describe_pool/read_samples/evaluate_recipe broker is connected in this mode.\n"
            "Do not rewrite, annotate, generate or add samples. Do not access paths outside this workspace. "
            "Do not launch training, evaluation, downloads, external searches or subagents.\n"
            f"Use at most {max_reads} sample inspections and {max_cost_usd} USD; stop after this selection.\n"
            f'Write {output_file} as JSON with keys ids (unique strings), recipe, explanation. '
            "Check count and membership against the index. Do not claim any measured quality improvement.\n"
            + extra
        )
    text = TASK_TEMPLATE.format(
        domain=domain,
        student_id=student_id,
        pool_rows=pool_rows,
        k=k,
        max_evaluations=max_evaluations,
        max_reads=max_reads,
        dev_metric=dev_metric,
        max_cost_usd=max_cost_usd,
        output_file=output_file,
    )
    if extra:
        text += "\n" + extra.strip() + "\n"
    # A prompt is not a security boundary, but it must also never carry test data.
    for forbidden in ("final_test", "ground_truth", "expected_output"):
        if forbidden in text:
            raise ValueError(f"Task text must not mention {forbidden}")
    return text
