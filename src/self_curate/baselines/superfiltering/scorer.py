"""IFD scorer backends.

``TorchCausalLMScorer`` is the faithful path: one sample at a time, no padding,
response-only labels for the conditioned branch, whole-text labels for the
direct branch, exactly like the upstream ``data_analysis.py`` calls.

``SyntheticScorer`` exists so the pipeline can be CPU-smoked without weights.
It is never a fallback: its provenance says ``synthetic: true`` and the
production gate refuses it.
"""

from __future__ import annotations

import hashlib
import math
import platform

from ..errors import BaselineError, Codes


class TorchCausalLMScorer:
    """Proxy LM scorer bound to one local checkpoint revision."""

    synthetic = False

    def __init__(
        self,
        model_path,
        *,
        revision=None,
        max_length=1024,
        dtype="bfloat16",
        device="cpu",
        local_files_only=True,
        over_length_policy="reject",
        tokenizer_path=None,
    ):
        if over_length_policy not in ("reject", "proxy_truncate"):
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown over_length_policy", value=over_length_policy)
        self.model_path = str(model_path)
        self.revision = revision
        self.max_length = int(max_length)
        self.dtype = dtype
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.over_length_policy = over_length_policy
        self.tokenizer_path = str(tokenizer_path or model_path)
        self._model = None
        self._tokenizer = None

    # -- lazy load -----------------------------------------------------
    def _load(self):
        if self._model is not None:
            return
        from ..offline import apply as apply_offline

        # The cluster has no network; set HF's offline switches before import so a
        # missing local file fails loudly instead of attempting a download.
        apply_offline()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "IFD needs torch+transformers; install the server extra on the executing site",
                error=str(exc),
            ) from exc
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path, local_files_only=self.local_files_only, revision=self.revision
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                local_files_only=self.local_files_only,
                revision=self.revision,
                torch_dtype=getattr(torch, self.dtype),
            )
        except Exception as exc:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Cannot load the IFD proxy checkpoint locally; no silent substitute",
                model_path=self.model_path,
                error=f"{type(exc).__name__}: {exc}",
            ) from exc
        self._model.to(self.device)
        self._model.eval()
        self._torch = torch

    @property
    def identity(self):
        import hashlib as _h

        return {
            "scorer": "TorchCausalLMScorer",
            "model_path": self.model_path,
            "revision": self.revision,
            "tokenizer_path": self.tokenizer_path,
            "max_length": self.max_length,
            "dtype": self.dtype,
            "over_length_policy": self.over_length_policy,
            "torch": getattr(__import__("torch"), "__version__", None) if self._loaded else None,
            "python": platform.python_version(),
            "synthetic": False,
        }

    @property
    def _loaded(self):
        return self._model is not None

    # -- scoring -------------------------------------------------------
    def count_tokens(self, text):
        self._load()
        return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    def nll(self, prompt, response, *, conditioned=True, max_length=None):
        self._load()
        torch = self._torch
        tokenizer = self._tokenizer
        limit = int(max_length or self.max_length)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"] if conditioned else []
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        if not response_ids:
            raise BaselineError(Codes.INVALID_SCORE, "Empty response span", reason="empty_answer")
        ids = list(prompt_ids) + list(response_ids)
        labels = [-100] * len(prompt_ids) + list(response_ids)
        truncated = False
        if len(ids) > limit:
            if self.over_length_policy == "reject":
                raise BaselineError(
                    Codes.INVALID_SCORE,
                    "Sample exceeds the proxy window; refusing to truncate the scored answer",
                    tokens=len(ids),
                    max_length=limit,
                    conditioned=conditioned,
                    reason="over_proxy_window",
                )
            # Upstream tokenizer(truncation=True) drops the tail of the answer.
            ids, labels = ids[:limit], labels[:limit]
            truncated = True
        if not any(label != -100 for label in labels[1:]):
            raise BaselineError(Codes.INVALID_SCORE, "No supervised token after causal shift", reason="empty_target_span")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        label_tensor = torch.tensor([labels], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self._model(input_ids=input_ids).logits
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            shift_logprobs = logprobs[:, :-1, :]
            shift_labels = label_tensor[:, 1:]
            mask = shift_labels != -100
            gather_labels = shift_labels.clone()
            gather_labels[~mask] = 0
            gathered = shift_logprobs.gather(-1, gather_labels.unsqueeze(-1)).squeeze(-1)
            total = float(-(gathered[mask]).sum().item())
            count = int(mask.sum().item())
        if not math.isfinite(total) or count < 1:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Non-finite proxy NLL",
                total=total,
                tokens=count,
                reason="non_finite" if not math.isfinite(total) else "empty_target_span",
            )
        return {"sum_nll": total, "tokens": count, "truncated": truncated}


class SyntheticScorer:
    """Deterministic fake scorer for CPU dry-runs.  ``synthetic`` is in every row."""

    synthetic = True

    def __init__(self, *, difficulty_gain=1.0, token_rule="whitespace", mismatch=False):
        if token_rule not in ("whitespace",):
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown synthetic token rule", value=token_rule)
        self.difficulty_gain = float(difficulty_gain)
        self.token_rule = token_rule
        self.mismatch = bool(mismatch)

    @property
    def identity(self):
        return {
            "scorer": "SyntheticScorer",
            "synthetic": True,
            "difficulty_gain": self.difficulty_gain,
            "token_rule": self.token_rule,
            "token_count_mismatch_demo": self.mismatch,
        }

    def _tokens(self, text):
        return max(1, len(text.split()))

    def count_tokens(self, text):
        return self._tokens(text)

    def _mean_nll(self, text, conditioned):
        # Deterministic in [0.2, 3.0]; conditioning raises the mean NLL so that
        # IFD = exp(Lc - Lu) > 1 tends to trigger the upstream threshold filter.
        raw = hashlib.sha256(text.encode("utf-8")).digest()
        base = 0.2 + 2.8 * (int.from_bytes(raw[:4], "big") / 2**32)
        return base + (self.difficulty_gain if conditioned else 0.0)

    def nll(self, prompt, response, *, conditioned=True, max_length=None):
        n = self._tokens(response)
        if conditioned and self.mismatch:
            n = max(1, n - 3)
        mean = self._mean_nll(prompt + "\x00" + response if conditioned else response, conditioned)
        return {"sum_nll": mean * n, "tokens": n, "truncated": False}
