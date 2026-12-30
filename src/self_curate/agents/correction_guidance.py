"""Bounded, typed repair facts shared by role-form correction producers."""
import json
import math


NUMERIC_FIELDS = frozenset({'interval','value','keep_fraction','threshold','size',
    'minimum_size','max_per_task','context_token_range','supervised_token_range',
    'assistant_turn_range','tool_call_range'})


def repair_facts(*, code, path, actual, expected):
    """Preserve safe policy numbers, never arbitrary samples, paths or payloads."""
    leaf = str(path or '').rsplit('.',1)[-1]
    def numeric(v):
        return v is None or (type(v) in (int,float) and math.isfinite(v))
    safe_scalar_text = (isinstance(actual, str) and 0 < len(actual) <= 80
                        and "/" not in actual and "\\" not in actual
                        and not actual.startswith(("http://", "https://")))
    visible = ((leaf in NUMERIC_FIELDS and (numeric(actual) or (
        isinstance(actual,list) and len(actual)<=4 and all(numeric(v) for v in actual))))
        or safe_scalar_text)
    result = dict(version='repair-facts-v1',code=str(code or 'VALIDATION'),
                  field=str(path or 'answer'),expected=str(expected or 'current declared schema')[:1200])
    if visible:
        result['rejected_value']=actual
    actions = {
        'NOOP_EDIT':'Choose a different evidence-supported parameter. Numeric formatting is not a change.',
        'EMPTY_RANGE':'Supply at least one supported bound. For an optional initial-program filter, omit the whole filter when no restriction is intended.',
        'NO_EFFECTIVE_OPERATION':'Remove the ineffective optional initial-program step or supply a supported effective condition.',
        'REVERSED_RANGE':'Use lower <= upper; preserve units and use evidence-supported bounds.',
        'REF_SUPPORT':'Choose an allowed reference that supports this claim and skill; otherwise report insufficient evidence.',
        'MISSING_SKILL_INTENT':'Supply exactly one row per selected skill; preserve already valid rows.',
        'EXTRA_FIELD':'Remove only undeclared fields. Do not rename them into new unsupported fields.',
    }
    result['next_action']=actions.get(str(code),'Repair the named field using the current schema and visible choices.')
    result['cannot_repair']='Do not invent evidence or bypass checks. If the current form offers stop/no-change/insufficient-evidence, select it at its action step; otherwise report that replanning is required.'
    return result


def render_repair(facts):
    text='REPAIR FIELD '+facts['field']+'. EXPECTED '+facts['expected']+'. '
    if 'rejected_value' in facts:
        text+='REJECTED VALUE '+json.dumps(facts['rejected_value'],allow_nan=False)+'. '
        text+='FORBIDDEN VALUE: resubmitting this exact value or a numerically equal spelling; choose a different evidence-supported value. '
    return text+facts['next_action']+' '+facts['cannot_repair']
