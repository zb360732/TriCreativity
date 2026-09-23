"""LLM adapters and JSON parsing utilities for TriSkill."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLM(Protocol):
    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        ...


class TrackedLLM:
    """Count real generate calls, including routing and terminal repair calls.

    API attempts and provider usage are recorded only when the backend exposes
    them. Missing usage is not replaced with fabricated zero-token records.
    """

    def __init__(self, backend: LLM):
        self.backend = backend
        self.records: list[dict[str, Any]] = []
        self.phase = "execution"

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        before = getattr(self.backend, "api_attempt_count", None)
        record: dict[str, Any] = {
            "phase": self.phase, "temperature": temperature, "max_tokens": max_tokens,
            "input_characters": len(prompt), "status": "failed",
        }
        try:
            result = self.backend.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
            record.update(status="success", output_characters=len(result))
            return result
        finally:
            after = getattr(self.backend, "api_attempt_count", None)
            record["api_attempts"] = (
                after - before if isinstance(before, int) and isinstance(after, int) else None
            )
            usage = getattr(self.backend, "last_usage", None)
            if isinstance(usage, dict) and record["status"] == "success":
                record["provider_usage"] = dict(usage)
            self.records.append(record)

    def accounting(self, start: int = 0) -> dict[str, Any]:
        records = [dict(row) for row in self.records[start:]]
        attempts = [row["api_attempts"] for row in records]
        return {
            "version": "generate_boundary_v1",
            "logical_calls": len(records),
            "successful_calls": sum(row["status"] == "success" for row in records),
            "failed_calls": sum(row["status"] == "failed" for row in records),
            "api_attempts": sum(attempts) if all(value is not None for value in attempts) else None,
            "calls": records,
        }


def track_llm(llm: LLM) -> TrackedLLM:
    return llm if isinstance(llm, TrackedLLM) else TrackedLLM(llm)


@contextmanager
def tracking_phase(llm: TrackedLLM, phase: str):
    previous = llm.phase
    llm.phase = phase
    try:
        yield
    finally:
        llm.phase = previous


def _clamp_prompt(prompt: str, max_tokens: int, context_tokens: int) -> str:
    """Defensive guard against context-length overflow (HTTP 400 input_tokens > context).

    With the lenient JSON parser now retaining previously-truncated operator output and a large
    9192-token completion budget, the accumulated artifacts fed into synthesis/repair prompts can
    push input_tokens + max_tokens past the model's context window. We estimate input tokens
    CONSERVATIVELY (assume dense ~2.4 chars/token so we OVER-estimate the token count and trim
    early) and cap the input so input_tokens + max_tokens stays under the window with margin.
    The instruction HEAD and the format-spec TAIL are kept; the middle is dropped."""
    chars_per_token = 2.4  # conservative (real text is usually 3-4); over-counts tokens -> safer
    margin = 768
    allowed_input_tokens = context_tokens - max_tokens - margin
    if allowed_input_tokens <= 0:
        allowed_input_tokens = max(256, context_tokens // 4)
    budget_chars = int(allowed_input_tokens * chars_per_token)
    if len(prompt) <= budget_chars:
        return prompt
    head = int(budget_chars * 0.6)
    tail = budget_chars - head
    return prompt[:head] + "\n...[context trimmed to fit model window]...\n" + prompt[-tail:]


@dataclass
class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat completions client using stdlib only."""

    api_url: str
    model: str
    api_key: str = "EMPTY"
    timeout: int = 120
    retries: int = 2
    retry_interval: float = 5.0
    disable_thinking: bool = True
    # Model context window in tokens (Qwen3.5-9b = 52768). _clamp_prompt keeps
    # input_tokens + max_tokens under this with a safety margin.
    context_tokens: int = 52768
    api_attempt_count: int = field(default=0, init=False, repr=False)
    last_usage: dict[str, Any] | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_env(cls) -> "OpenAICompatibleLLM":
        api_url = os.getenv("TRISKILL_API_URL") or os.getenv("OPENAI_BASE_URL") or ""
        model = os.getenv("TRISKILL_MODEL") or os.getenv("OPENAI_MODEL") or ""
        api_key = os.getenv("TRISKILL_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
        if not api_url or not model:
            raise ValueError("Set TRISKILL_API_URL and TRISKILL_MODEL to use OpenAI-compatible generation")
        return cls(api_url=api_url, model=model, api_key=api_key)

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        self.last_usage = None
        prompt = _clamp_prompt(prompt, max_tokens, self.context_tokens)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.api_url.rstrip("/") + "/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(max(1, self.retries + 1)):
            try:
                self.api_attempt_count += 1
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                if isinstance(body.get("usage"), dict):
                    self.last_usage = dict(body["usage"])
                return str(body["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"LLM HTTP error {exc.code}: {details[:500]}")
                if 400 <= exc.code < 500 and exc.code not in {408, 409, 425, 429}:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
            if attempt < self.retries:
                time.sleep(self.retry_interval * (attempt + 1))
        if last_error is not None:
            raise RuntimeError(f"LLM request failed after {self.retries + 1} attempts: {last_error}") from last_error
        raise RuntimeError("LLM request failed without an exception")


def extract_json_text(text: str) -> str | None:
    source = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", source, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    answer = re.search(r"<answer>\s*(.*?)\s*</answer>", source, flags=re.DOTALL | re.IGNORECASE)
    if answer:
        source = answer.group(1).strip()
    for left, right in (("{", "}"), ("[", "]")):
        start = source.find(left)
        end = source.rfind(right)
        if start != -1 and end > start:
            return source[start:end + 1]
    return None


def _close_truncated(candidate: str) -> str | None:
    """Best-effort repair of a JSON object/array cut off by a token-budget limit.

    Models frequently emit long-but-valid JSON whose tail is truncated mid-structure
    (e.g. a huge affordances map). We salvage the longest valid prefix: drop any
    trailing partial token, strip a dangling key/colon, then append the closing
    brackets implied by the still-open ``{``/``[`` stack (respecting string state)."""
    s = candidate.strip()
    if not s or s[0] not in "{[":
        return None
    stack: list[str] = []
    in_str = False
    escape = False
    last_safe = 0  # index just past the last structurally-complete value/comma
    for i, ch in enumerate(s):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            if not in_str:
                last_safe = i + 1
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            last_safe = i + 1
        elif ch in ",":
            last_safe = i + 1
        elif ch.isdigit() or ch in "]}eEtruefalsn.+-":
            last_safe = i + 1
    if not stack:
        return None
    head = s[:last_safe].rstrip().rstrip(",")
    # Drop a dangling object key with no value: ...,"foo"  or  ...,"foo":
    head = re.sub(r',\s*"[^"]*"\s*:?\s*$', "", head)
    head = re.sub(r'\{\s*"[^"]*"\s*:?\s*$', "{", head)
    closing = "".join(reversed(stack))
    return head + closing


def _json_safe(obj: Any) -> Any:
    """Coerce an ast.literal_eval result into JSON-serializable types.

    literal_eval can yield Python-only objects (Ellipsis from a literal ``...`` placeholder,
    tuples, sets, bytes) that crash json.dumps when the artifact row is later cached. Convert
    them: Ellipsis -> None, tuple/set -> list, bytes -> str, dict keys -> str, anything else
    unknown -> str. Keeps the recovered structure usable without poisoning downstream JSON I/O."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if obj is Ellipsis:
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8", errors="replace")
        except Exception:
            return str(obj)
    return str(obj)


def parse_json_lenient(text: str) -> Any | None:
    import ast

    candidates = [text, extract_json_text(text)]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        # 1) trailing-comma repair
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass
        # 2) Python-literal repair (single-quoted dicts / True/False/None)
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, (dict, list)):
                return _json_safe(obj)
        except (ValueError, SyntaxError):
            pass
        # 3) truncation repair: close the open bracket stack and retry
        closed = _close_truncated(candidate)
        if closed:
            try:
                return json.loads(closed)
            except json.JSONDecodeError:
                try:
                    obj = ast.literal_eval(closed)
                    if isinstance(obj, (dict, list)):
                        return _json_safe(obj)
                except (ValueError, SyntaxError):
                    pass
    return None


def call_llm_json(llm: LLM, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> tuple[Any | None, str]:
    raw = llm.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
    return parse_json_lenient(raw), raw
