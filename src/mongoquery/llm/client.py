"""The chat model and a helper that asks it for a JSON object."""

import math
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from mongoquery.config import Settings
from mongoquery.query import PlanError, extract_json

from .usage import record_call


class LLMError(RuntimeError):
    """The model could not be reached (network, quota, rate limit). The message is safe to show users."""


def build_llm(settings: Settings) -> ChatGroq:
    """The chat model used by every step."""
    model = settings.groq_model
    return ChatGroq(
        groq_api_key=settings.groq_api_key,
        model_name=model,
        temperature=0,
        max_retries=1,
        model_kwargs=_model_kwargs(model),
    )


def _model_kwargs(model: str) -> dict:
    kwargs = {"response_format": {"type": "json_object"}}
    if model.startswith("openai/gpt-oss"):
        # Reasoning models: keep hidden reasoning short; it counts against the tokens-per-minute limit.
        kwargs["reasoning_effort"] = "low"
    return kwargs


INVALID_JSON_HINT = ("Your previous reply was not valid JSON. Check that every { and [ is closed exactly once, "
                     "then reply again with only the JSON object.")


def model_name(llm) -> str:
    return getattr(llm, "model_name", None) or type(llm).__name__


def _invoke(llm, system: str, user: str) -> str:
    try:
        reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    except Exception as e:  # network / API errors from the provider
        text = str(e)
        if "json_validate_failed" in text:
            # The model ran and produced output, so the call cost tokens, but the provider rejected the output
            # and sent no usage report: estimate it. (Rate-limit and network errors never reach the model: free.)
            record_call(model_name(llm), None, prompt_text=system + user)
            raise _InvalidJSON(_failed_generation(e)) from e
        if "rate limit" in text.lower() or "429" in text:
            raise LLMError(rate_limit_message(text, model_name(llm))) from e
        raise LLMError(f"The language model request failed: {text}") from e
    metadata = getattr(reply, "response_metadata", None) or {}
    record_call(metadata.get("model_name") or model_name(llm), metadata.get("token_usage"))
    return reply.content if hasattr(reply, "content") else str(reply)


def rate_limit_message(error_text: str, model: str) -> str:
    """Tell the user which limit was hit and how long to wait: a daily cap is not fixed by 'wait a few seconds'."""
    wait = re.search(r"try again in ([\dhms.]+)", error_text)
    when = f" Try again in about {_round_wait(wait.group(1))}." if wait else ""
    if "per day" in error_text or "(TPD)" in error_text or "(RPD)" in error_text:
        return (f"Groq's daily limit for {model} is used up.{when or ' Try again later.'} "
                "Meanwhile, questions answered from memory in Hybrid mode still work, "
                "or set GROQ_MODEL to another model in .env.")
    return f"The language model is busy (Groq rate limit).{when or ' Wait a few seconds and try again.'}"


def _round_wait(text: str) -> str:
    """Groq's '9m31.536s' -> '9m 32s', '1h2m3s' -> '1h 2m 3s', '577ms' -> '1s'."""
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    parts = re.findall(r"([\d.]+)(ms|h|m|s)", text)
    if not parts:
        return text
    total = math.ceil(sum(float(n) * units[u] for n, u in parts))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    shown = [f"{v}{u}" for v, u in ((hours, "h"), (minutes, "m"), (seconds, "s")) if v]
    return " ".join(shown) or "1s"


def _failed_generation(error: Exception) -> str:
    """Groq returns the rejected output in the error body; it is often one bracket away from valid."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        details = body.get("error", body)
        if isinstance(details, dict):
            return str(details.get("failed_generation") or "")
    return ""


class _InvalidJSON(Exception):
    """The provider's JSON mode rejected the model's output (e.g. an unbalanced brace in a long pipeline)."""


def ask_json(llm, system: str, user: str) -> tuple[dict, str]:
    """Send one system + user message and parse the reply as a JSON object. Returns (data, raw_text).
    Invalid JSON is retried once with a hint. Raises LLMError if the call fails and PlanError if the
    reply still isn't JSON."""
    try:
        raw = _invoke(llm, system, user)
        return extract_json(raw), raw
    except _InvalidJSON as e:
        # Try to repair what the provider rejected before spending another call.
        if failed := e.args[0]:
            try:
                return extract_json(failed), failed
            except PlanError:
                pass
    except PlanError:
        pass
    try:
        raw = _invoke(llm, system, f"{user}\n\n{INVALID_JSON_HINT}")
    except _InvalidJSON as e:
        raise PlanError("The model returned invalid JSON twice.", str(e)) from e
    return extract_json(raw), raw


__all__ = ["LLMError", "PlanError", "ask_json", "build_llm", "model_name"]
