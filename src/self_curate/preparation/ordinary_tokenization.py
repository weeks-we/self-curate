"""Use existing M1 payload alignment and identical response masks for SFT/signals."""
from self_curate.contracts import TokenizerRef,digest
from .rendering import ChatTemplateTokenizer


class RequestTemplateTokenizer:
    """Native tokenizer adapter for full-request-shape token accounting.

    Unlike the supervision ``ChatTemplateTokenizer`` (whose ``encode`` consumes
    aligned messages and returns a signed conversation), this adapter exposes
    the native text-tokenizer interface: ``apply_chat_template(...tokenize=True)``
    for one complete request render including tools, and
    ``encode(text, add_special_tokens=False)`` for plain text.  Profile-specific
    request chat-template kwargs (for example Qwen3 ``enable_thinking=false``)
    are injected once here so the counting path follows the actual request.
    """
    is_request_template_tokenizer = True

    def __init__(self, tokenizer, *, chat_template_kwargs=None, identity=None):
        self.tokenizer = tokenizer
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.identity = identity
        self.tokenizer_identity = identity

    def apply_chat_template(self, messages, tools=None, tokenize=True,
                            add_generation_prompt=True, **kwargs):
        options = {"tokenize": tokenize,
                   "add_generation_prompt": add_generation_prompt}
        if tools is not None:
            options["tools"] = tools
        merged = {**self.chat_template_kwargs, **kwargs}
        options.update(merged)
        value = self.tokenizer.apply_chat_template(messages, **options)
        if tokenize and hasattr(value, "keys"):
            return value["input_ids"]
        return value

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def __getattr__(self, name):
        tokenizer = object.__getattribute__(self, "tokenizer")
        return getattr(tokenizer, name)


class NativeAssistantTrimTokenizer(ChatTemplateTokenizer):
    """Align native Mistral assistant trim without changing source conversations."""
    def align(self,messages):
        from dataclasses import replace
        from .rendering import hf_messages
        normalized=tuple(replace(m,content=m.content.strip()) if m.role=='assistant' and not m.tool_calls else m for m in messages)
        result=super().align(normalized)
        native=self.tokenizer.apply_chat_template(hf_messages(messages),tokenize=False,add_generation_prompt=False)
        if result[1]!=native:
            raise ValueError('Assistant trim adapter differs from native chat template')
        return result


class NonThinkingTokenizer:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer
    def __getattr__(self,name):
        # Avoid recursive lookup while an instance is being unpickled or before
        # ``tokenizer`` has been restored.
        if name == "tokenizer":
            raise AttributeError("NonThinkingTokenizer.tokenizer is not initialized")
        tokenizer = object.__getattribute__(self, "tokenizer")
        return getattr(tokenizer, name)

    def __getstate__(self):
        return {"tokenizer": object.__getattribute__(self, "tokenizer")}

    def __setstate__(self, state):
        object.__setattr__(self, "tokenizer", state["tokenizer"])
    def __call__(self,*args,**kwargs):
        return self.tokenizer(*args,**kwargs)
    def apply_chat_template(self,*args,**kwargs):
        # Local mount names need not contain the model family. Extra Jinja kwargs
        # are ignored by templates which do not expose this option.
        kwargs['enable_thinking']=False
        value=self.tokenizer.apply_chat_template(*args,**kwargs)
        # Transformers 5 defaults to BatchEncoding for tokenize=True; the M1
        # alignment protocol intentionally consumes the flat input_ids list.
        if kwargs.get('tokenize',True) and hasattr(value,'keys'):
            return value['input_ids']
        return value


def renderer(tokenizer):
    cached=getattr(tokenizer,'_ordinary_renderer',None)
    if cached is not None:return cached
    template=tokenizer.chat_template
    # The pinned Mistral v0.3 template strips assistant whitespace. Marker-based
    # alignment otherwise suppresses that strip and rejects valid native rows.
    import re
    trim=bool(isinstance(template,str) and '[INST]' in template and tokenizer.eos_token=='</s>'
              and re.search(r"message\[['\"]content['\"]\]\s*\|\s*trim",template))
    template_identity={'template':template,'enable_thinking':False}
    if trim:template_identity['payload_alignment']='native-assistant-trim-v1'
    identity=TokenizerRef(tokenizer_id=str(tokenizer.name_or_path),revision='local-content-addressed',
          tokenizer_hash=digest(tokenizer.backend_tokenizer.to_str()),
          template_id='ordinary-nonthinking-payload-v1',
          template_hash=digest(template_identity),backend='huggingface')
    cls=NativeAssistantTrimTokenizer if trim else ChatTemplateTokenizer
    cached=cls(NonThinkingTokenizer(tokenizer),identity)
    tokenizer._ordinary_renderer=cached
    return cached
