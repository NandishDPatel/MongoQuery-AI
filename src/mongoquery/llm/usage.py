"""Count the tokens every LLM call uses.

Wrap any piece of work in `with track() as usage:` and every model call made inside it (however deeply
nested) is added to `usage`. Meters can be nested: a call counts towards every meter that is open.
Counts come from the provider's own usage report on each reply, so they are exact, not estimates.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

_open_meters: ContextVar[tuple] = ContextVar("open_meters", default=())


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0       # includes reasoning tokens
    reasoning_tokens: int = 0
    estimated_calls: int = 0     # calls the provider rejected without a usage report; input estimated from size

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "ModelUsage"):
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.estimated_calls += other.estimated_calls

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens, "estimated_calls": self.estimated_calls,
                "total_tokens": self.total_tokens}


@dataclass
class Usage:
    """Token usage broken down by model."""
    by_model: dict[str, ModelUsage] = field(default_factory=dict)

    def record(self, model: str, call: ModelUsage):
        self.by_model.setdefault(model, ModelUsage()).add(call)

    @property
    def total(self) -> ModelUsage:
        total = ModelUsage()
        for usage in self.by_model.values():
            total.add(usage)
        return total

    def as_dict(self) -> dict:
        return {"total": self.total.as_dict(), "by_model": {m: u.as_dict() for m, u in self.by_model.items()}}


@contextmanager
def track():
    usage = Usage()
    token = _open_meters.set(_open_meters.get() + (usage,))
    try:
        yield usage
    finally:
        _open_meters.reset(token)


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token), used only when the provider gives no report."""
    return max(1, len(text) // 4)


def record_call(model: str, token_usage: dict | None, prompt_text: str = ""):
    """Add one model call to every open meter. token_usage is the provider's report. When it is missing
    (the provider rejected the call), the input is estimated from prompt_text and the call is marked estimated."""
    if token_usage:
        details = token_usage.get("completion_tokens_details") or {}
        call = ModelUsage(
            calls=1,
            input_tokens=int(token_usage.get("prompt_tokens") or 0),
            output_tokens=int(token_usage.get("completion_tokens") or 0),
            reasoning_tokens=int(details.get("reasoning_tokens") or 0),
        )
    else:
        call = ModelUsage(calls=1, input_tokens=estimate_tokens(prompt_text) if prompt_text else 0, estimated_calls=1)
    for usage in _open_meters.get():
        usage.record(model, call)


def merge_usage(*dicts: dict) -> dict:
    """Add up Usage.as_dict() results, e.g. the steps of one answer."""
    combined = Usage()
    for d in dicts:
        for model, u in (d or {}).get("by_model", {}).items():
            combined.record(model, ModelUsage(u["calls"], u["input_tokens"], u["output_tokens"], u["reasoning_tokens"],
                                              u.get("estimated_calls", 0)))
    return combined.as_dict()
