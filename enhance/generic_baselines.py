"""Real implementations of the 5 generic prompting baselines.

Replaces the prior evalscope-side ``_GENERIC_BASELINE_SYSTEM_PROMPTS``
injection (which asked the LLM to "internally reason but output only the
final answer" — which qwen3.5-9b mostly ignored, producing identical
output across all 5 baselines or, worse, only the bare final answer with
zero reasoning).

Each strategy here emits **observable** reasoning structure in the visible
LLM response, then we extract the final answer from a ``<answer>...
</answer>`` tag for evalscope review. This makes the baselines actually
distinguishable in their predictions and gives the paper a defensible
"5 strong baselines" comparison.

Layered design:

  caller (``run_combination_validation.py``) builds the task user prompt
    via the existing ``_adapter_prompt`` + ``enhance_prompt`` +
    ``_final_prompt`` helpers and passes it in as ``base_prompt``.
  caller also passes a ``chat`` callable abstracting one LLM
    chat-completion call. We never directly know the model_entry,
    api_url, etc. — that keeps the module decoupled and avoids a
    circular import with run_combination_validation.

Strategies:

  - structured_cot      — 1 call, numbered step-by-step reasoning
  - self_consistency    — 3 calls at high temp, programmatic majority vote
  - self_refine         — 3 calls (Draft → Critique → Revise)
  - tree_of_thought     — 1 call, 3 explicit branches + pick best
  - generic_creativity  — 1 call, "non-obvious angle" instruction

Answer extraction is task-agnostic: pull the LAST ``<answer>...</answer>``
block (case-insensitive, multiline). On miss, strip ``<think>...</think>``
from the raw response and return the full text — letting evalscope's
existing per-task adapter parse it the same way it parses ``direct``
predictions today.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable

from triskill.executor import _clean_openended_seed, _seed_candidates_from_value


GENERIC_BASELINE_METHODS: tuple[str, ...] = (
    "generic_creativity",
    "structured_cot",
    "self_consistency",
    "self_refine",
    "tree_of_thought",
)

# Type alias for the caller-supplied chat function. We keep the signature
# small (prompt, temperature, max_tokens) so a closure over the caller's
# _chat_completion + model_entry + request_timeout is trivial.
ChatFn = Callable[[str, float, int], str]


# --------------------------------------------------------------------------
# Prompt envelopes (task-agnostic)
# --------------------------------------------------------------------------

_FINAL_ANSWER_INSTRUCTION = (
    "After your reasoning, write the FINAL ANSWER between <answer>...</answer> "
    "tags in the exact format requested by the task above. The content inside "
    "<answer>...</answer> must be only the answer (no extra commentary, no repeat "
    "of the reasoning). Whatever was inside the tag will be parsed by the grader."
)


def _envelope_cot(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "Apply chain-of-thought reasoning to the task above. Walk through the "
        "problem step by step, numbering each step explicitly (\"Step 1: ...\", "
        "\"Step 2: ...\", and so on). Be specific at each step about what you "
        "are deciding and why. Do not skip the reasoning — the grader audits "
        "whether your reasoning was actually shown.\n\n"
        f"{_FINAL_ANSWER_INSTRUCTION}"
    )


def _envelope_self_refine_draft(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "This is the DRAFT phase of a self-refine workflow. Produce a first-pass "
        "solution. Show your reasoning step by step.\n\n"
        f"{_FINAL_ANSWER_INSTRUCTION}"
    )


def _envelope_self_refine_critique(base_prompt: str, draft_response: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "This is the CRITIQUE phase of a self-refine workflow. Below is your "
        "DRAFT response. Critique it concretely:\n\n"
        "  - List specific constraint violations or factual errors\n"
        "  - List places the reasoning is shaky or missing a step\n"
        "  - List places the answer could be more creative / less templated / "
        "more compliant with the requested format\n\n"
        "Do NOT produce a new answer in this turn. Only output the critique as "
        "a numbered list. Be honest and specific; if the draft is fine, say so "
        "and explain why.\n\n"
        f"=== DRAFT ===\n{draft_response}\n=== END DRAFT ==="
    )


def _envelope_self_refine_revise(
    base_prompt: str, draft_response: str, critique_response: str
) -> str:
    return (
        f"{base_prompt}\n\n"
        "This is the REVISE phase of a self-refine workflow. Below are your "
        "DRAFT and CRITIQUE. Now produce a revised solution that addresses "
        "every concrete point in the critique. Show your reasoning step by "
        "step (the revised reasoning, not just the diff).\n\n"
        f"=== DRAFT ===\n{draft_response}\n=== END DRAFT ===\n\n"
        f"=== CRITIQUE ===\n{critique_response}\n=== END CRITIQUE ===\n\n"
        f"{_FINAL_ANSWER_INSTRUCTION}"
    )


def _envelope_tree_of_thought(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "Apply tree-of-thought search to the task above. Explore THREE distinct "
        "solution branches, clearly labeled \"Branch A:\", \"Branch B:\", "
        "\"Branch C:\". For each branch, state its core idea in one sentence, "
        "then briefly reason about its viability and trade-offs (2-4 sentences). "
        "After all three branches, write an EVALUATION section that compares "
        "them against the task's constraints and picks one as the winner with a "
        "clear justification.\n\n"
        f"{_FINAL_ANSWER_INSTRUCTION}\n"
        "The content inside <answer>...</answer> is the winning branch's "
        "solution only — not the other branches."
    )


def _envelope_generic_creativity(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "Apply a creativity bias. The most templated / textbook / first-thought "
        "approach is OFF the table. Identify a less obvious angle: a surprising "
        "rearrangement, an analogy from a far domain, a non-standard "
        "decomposition, or a constraint reframing. State your creative angle "
        "explicitly in one or two sentences before solving, then walk through "
        "the reasoning that uses it. The reasoning must be visibly grounded in "
        "the creative angle you chose.\n\n"
        f"{_FINAL_ANSWER_INSTRUCTION}"
    )


# --------------------------------------------------------------------------
# Answer extraction (task-agnostic with task-specific fallback)
# --------------------------------------------------------------------------

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def _extract_final_answer(task: str, raw_response: str) -> str:
    """Extract the final answer from a strategy response.

    Priority:
      1. Last ``<answer>...</answer>`` block (case-insensitive, multiline).
         Most strategies' envelopes mandate this tag, so this is the fast
         path 95% of the time.
      2. If no tag, strip ``<think>...</think>`` then return the full
         stripped text. evalscope's per-task adapter (e.g.
         ``dat_adapter.extract_answer``, ``cs4_adapter.
         _extract_answer_content``) will then do the same fallback parsing
         it does for ``direct`` predictions today.

    For dat/bats/rat/metaphor/aut where answers are JSON-shaped, evalscope's
    own extractor handles raw JSON and ``<answer>``-wrapped JSON
    interchangeably, so we don't need a separate JSON-shape fallback here.
    """
    cleaned = _clean_openended_seed(raw_response or "")
    matches = _ANSWER_TAG_RE.findall(cleaned)
    if matches:
        # Take the LAST <answer> block — handles cases where reasoning
        # mentions "<answer>" in passing or self-refine includes the draft's
        # tag.
        return matches[-1].strip()
    return cleaned


def _normalize_for_vote(task: str, answer: str) -> str:
    """Normalize an extracted answer for self_consistency majority voting.

    Strict equality on raw text under-counts ties (whitespace, casing,
    JSON-key ordering all break it). We do a conservative normalization:

      - lowercase
      - collapse whitespace
      - strip surrounding punctuation/braces
      - on JSON-looking inputs, sort keys via _seed_candidates_from_value

    For story/code/free-text answers these collapse to "is it the same
    text" — close enough for n=3 voting; ties default to first occurrence.
    """
    if not answer:
        return ""
    text = answer.strip()
    # JSON-shape tasks: try structured normalization first
    if task in {"dat", "bats", "rat", "metaphor", "aut"}:
        try:
            cands = _seed_candidates_from_value(task, text)
        except Exception:
            cands = None
        if cands:
            # Use the canonical candidate's serialized form as the vote key.
            return repr(cands[0])
    # Generic normalization
    text = re.sub(r"\s+", " ", text.lower()).strip()
    text = text.strip(" \t\r\n.,;:!?\"'`{}[]()")
    return text


# --------------------------------------------------------------------------
# Strategy implementations
# --------------------------------------------------------------------------


def _strategy_cot(
    base_prompt: str,
    chat: ChatFn,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    prompt = _envelope_cot(base_prompt)
    raw = chat(prompt, temperature, max_tokens)
    return raw, {"prompts": [prompt], "raw_responses": [raw], "num_llm_calls": 1}


def _strategy_self_consistency(
    base_prompt: str,
    chat: ChatFn,
    task: str,
    *,
    temperature: float,
    max_tokens: int,
    n_samples: int = 3,
) -> tuple[str, dict[str, Any]]:
    """N independent CoT samples at boosted temperature, programmatic majority
    vote over extracted answers. No 4th LLM call for "voting" — saves tokens
    and stays deterministic given fixed N samples.
    """
    sample_temp = max(temperature, 0.9)
    prompt = _envelope_cot(base_prompt)
    raw_responses: list[str] = []
    extracted: list[str] = []
    normalized: list[str] = []
    for _ in range(n_samples):
        raw = chat(prompt, sample_temp, max_tokens)
        raw_responses.append(raw)
        ans = _extract_final_answer(task, raw)
        extracted.append(ans)
        normalized.append(_normalize_for_vote(task, ans))
    counts = Counter(normalized)
    # Pick the most common; ties broken by first occurrence (Counter preserves
    # insertion order on equal counts in Py3.7+).
    winner_norm, _winner_count = counts.most_common(1)[0]
    # Map back to one of the raw extracted answers matching that normalized form.
    winner_idx = next(i for i, n in enumerate(normalized) if n == winner_norm)
    winner_raw = raw_responses[winner_idx]
    return winner_raw, {
        "prompts": [prompt],
        "raw_responses": raw_responses,
        "extracted_per_sample": extracted,
        "vote_breakdown": dict(counts),
        "winner_sample_idx": winner_idx,
        "n_samples": n_samples,
        "sample_temperature": sample_temp,
        "num_llm_calls": n_samples,
    }


def _strategy_self_refine(
    base_prompt: str,
    chat: ChatFn,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Draft → Critique → Revise. Final answer extracted from the revised
    response (call 3). All three raw responses preserved in the audit
    artifact for paper transparency.
    """
    draft_prompt = _envelope_self_refine_draft(base_prompt)
    draft_raw = chat(draft_prompt, temperature, max_tokens)

    critique_prompt = _envelope_self_refine_critique(base_prompt, draft_raw)
    # Critique runs at low temp — it's analysis, not generation
    critique_raw = chat(critique_prompt, max(0.0, min(0.3, temperature)), max_tokens)

    revise_prompt = _envelope_self_refine_revise(base_prompt, draft_raw, critique_raw)
    revised_raw = chat(revise_prompt, temperature, max_tokens)

    return revised_raw, {
        "prompts": {"draft": draft_prompt, "critique": critique_prompt, "revise": revise_prompt},
        "raw_responses": {"draft": draft_raw, "critique": critique_raw, "revised": revised_raw},
        "num_llm_calls": 3,
    }


def _strategy_tree_of_thought(
    base_prompt: str,
    chat: ChatFn,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    prompt = _envelope_tree_of_thought(base_prompt)
    raw = chat(prompt, temperature, max_tokens)
    return raw, {"prompts": [prompt], "raw_responses": [raw], "num_llm_calls": 1}


def _strategy_creativity(
    base_prompt: str,
    chat: ChatFn,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    prompt = _envelope_generic_creativity(base_prompt)
    raw = chat(prompt, temperature, max_tokens)
    return raw, {"prompts": [prompt], "raw_responses": [raw], "num_llm_calls": 1}


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def run_generic_baseline(
    method: str,
    task: str,
    base_prompt: str,
    chat: ChatFn,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Run a real generic baseline strategy.

    Returns ``(prediction_content, audit_artifact)``. ``prediction_content``
    is the **raw** LLM response from the winning step (NOT the extracted
    answer text only) — we want evalscope's per-task adapter to see the
    full reasoning + the ``<answer>`` tag, exactly as it does for ``direct``
    predictions. Evalscope's existing extractors already handle the tag.
    The extracted answer is recorded in ``audit_artifact.extracted_answer``
    for paper-side audit and per-sample debugging.

    ``audit_artifact`` shape:
      {
        "method": str,
        "num_llm_calls": int,
        "raw_responses": list[str] | dict[str, str],
        "extracted_answer": str,
        "prompts": list[str] | dict[str, str],
        ... (strategy-specific fields)
      }
    """
    if method not in GENERIC_BASELINE_METHODS:
        raise ValueError(
            f"Unknown generic baseline method {method!r}. "
            f"Available: {', '.join(GENERIC_BASELINE_METHODS)}"
        )

    if method == "structured_cot":
        content, extra = _strategy_cot(base_prompt, chat, temperature=temperature, max_tokens=max_tokens)
    elif method == "self_consistency":
        content, extra = _strategy_self_consistency(
            base_prompt, chat, task, temperature=temperature, max_tokens=max_tokens
        )
    elif method == "self_refine":
        content, extra = _strategy_self_refine(base_prompt, chat, temperature=temperature, max_tokens=max_tokens)
    elif method == "tree_of_thought":
        content, extra = _strategy_tree_of_thought(base_prompt, chat, temperature=temperature, max_tokens=max_tokens)
    elif method == "generic_creativity":
        content, extra = _strategy_creativity(base_prompt, chat, temperature=temperature, max_tokens=max_tokens)
    else:  # pragma: no cover — guarded above
        raise ValueError(f"Unhandled method: {method}")

    extracted = _extract_final_answer(task, content)
    artifact: dict[str, Any] = {
        "method": method,
        "task": task,
        "extracted_answer": extracted,
        "extraction_method": "<answer>...</answer> tag" if "<answer>" in content.lower() else "fallback (full text)",
    }
    artifact.update(extra)
    return content, artifact


__all__ = [
    "GENERIC_BASELINE_METHODS",
    "run_generic_baseline",
]
