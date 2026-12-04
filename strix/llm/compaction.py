"""Provider-agnostic conversation compaction.

When an agent's session grows past the model's usable context window, older
turns are summarised into a single checkpoint while the most recent turns are
kept verbatim. This runs for every LiteLLM provider (not just OpenAI), keeps a
security-focused structured summary, and preserves tool-call/tool-result
pairing so the trimmed history is still valid provider input.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from agents.model_settings import ModelSettings
from agents.models.interface import ModelProvider, ModelTracing
from openai import APIStatusError
from openai import BadRequestError as OpenAIBadRequestError
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from strix.config import load_settings
from strix.config.models import StrixProvider
from strix.core.inputs import make_model_settings
from strix.core.sessions import replace_session_items, session_write_lock
from strix.llm.context_budget import context_window, count_tokens, output_limit


if TYPE_CHECKING:
    from agents.items import ModelResponse
    from agents.memory import Session


logger = logging.getLogger(__name__)

_CHECKPOINT_TAG = "<conversation-checkpoint>"
_TOOL_OUTPUT_MAX_CHARS = 2_000
_MIN_ITEMS_TO_COMPACT = 6
_HEAD_TRUNCATED_MARKER = "\n\n[... older conversation omitted to fit the summary request ...]\n\n"
_ITEM_FRAMING_TOKENS = 16
_IMAGE_BLOCK_TOKENS = 1_500
_IMAGE_BLOCK_TYPES = frozenset({"input_image", "image_url", "output_image"})
_SUMMARY_WINDOW_HEADROOM = 0.85
_SUMMARY_PROMPT_SLACK_TOKENS = 512
_OVERFLOW_STATUS_CODES = frozenset({400, 413, 422})
_MAX_ERROR_CHAIN_DEPTH = 8
_PROACTIVE_FAILURE_COOLDOWN = 3
_CONCISE_THINKING_RETRY_PREFIX = (
    "IMPORTANT: Keep any internal reasoning extremely brief (at most a few sentences) "
    "and immediately output the complete Markdown summary.\n\n"
)

_proactive_cooldowns: WeakKeyDictionary[Any, int] = WeakKeyDictionary()


# Providers that don't type overflow errors (OpenRouter and self-hosted vLLM/OpenAI
# endpoints raise a plain BadRequestError or 400/413/422 status error) leave only
# the message to go on, so we match it the way LiteLLM's own checker does — with
# rate-limit exclusions first, so a throttling 429 is never mistaken for an overflow.
_OVERFLOW_EXCLUSIONS = (
    "rate limit",
    "too many requests",
    "throttling",
    "service unavailable",
    "quota",
)
_OVERFLOW_MARKERS = (
    "context length",
    "context window",
    "context_length_exceeded",
    "prompt is too long",
    "input is too long",
    "input length",
    "maximum prompt length",
    "reduce the length of the messages",
    "reduce the length of the input",
    "maximum context",
    "exceeds the context",
    "exceeds this limit",
    "max_model_len",
    "too many tokens",
    "token limit exceeded",
    "request entity too large",
)


@cache
def _overflow_error_types() -> tuple[type[BaseException], type[BaseException]]:
    """``(ContextWindowExceededError, BadRequestError)``, imported on first use.

    LiteLLM costs seconds to import, and nothing needs it until a model call is
    actually made, so it stays off the launch path.
    """
    from litellm.exceptions import BadRequestError, ContextWindowExceededError

    return ContextWindowExceededError, BadRequestError


def _is_single_overflow_error(
    exc: BaseException,
    context_window_exceeded: type[BaseException],
    litellm_bad_request: type[BaseException],
) -> bool:
    if isinstance(exc, context_window_exceeded):
        return True
    is_candidate = isinstance(exc, (litellm_bad_request, OpenAIBadRequestError)) or (
        isinstance(exc, APIStatusError)
        and getattr(exc, "status_code", None) in _OVERFLOW_STATUS_CODES
    )
    if not is_candidate:
        return False
    msg = str(exc).lower()
    if any(x in msg for x in _OVERFLOW_EXCLUSIONS):
        return False
    return any(x in msg for x in _OVERFLOW_MARKERS)


def is_context_overflow(exc: BaseException) -> bool:
    """Whether ``exc`` (or a wrapped cause/context) is a context-window overflow.

    Handles both LiteLLM's typed ``ContextWindowExceededError`` / ``BadRequestError``
    and native OpenAI SDK ``BadRequestError`` / 400/413/422 ``APIStatusError``
    raised by OpenAI-compatible endpoints such as vLLM.
    """
    context_window_exceeded, litellm_bad_request = _overflow_error_types()
    seen: set[int] = set()
    stack: list[tuple[BaseException, int]] = [(exc, 0)]
    while stack:
        current, depth = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if _is_single_overflow_error(current, context_window_exceeded, litellm_bad_request):
            return True
        if depth + 1 >= _MAX_ERROR_CHAIN_DEPTH:
            continue
        stack.extend(
            (linked, depth + 1)
            for linked in (current.__context__, current.__cause__)
            if linked is not None and id(linked) not in seen
        )
    return False


_SUMMARY_INSTRUCTIONS = """\
You are compacting the earlier part of an autonomous security-testing agent's \
conversation so it fits the model context window. Produce a dense, factual \
record that lets the agent continue with no loss of important state.

This is a security engagement: dropped findings mean lost vulnerabilities. Be \
EXHAUSTIVE, not concise. Enumerate every distinct item as its own bullet — \
never merge, deduplicate, generalise, or omit distinct findings, credentials, \
or dead ends, even if they seem minor or repetitive. If the source mentions \
five vulnerabilities, list five. Copy exact values verbatim: URLs, endpoints, \
file paths, parameters, payloads, credentials, tokens, keys, hashes, cracked \
passwords, software versions, and error messages — never paraphrase or \
placeholder them. Do not invent anything and do not describe this compaction \
process.

Return Markdown with exactly these sections:

## Objective
The overall goal and target scope.

## Vulnerabilities & Findings
One bullet per DISTINCT vulnerability or finding (SQLi, XSS, SSRF, auth bypass, \
misconfig, etc.). For each: type, exact location (URL/endpoint/param/file), the \
verbatim payload or proof, confirmation status, and impact. List them all.

## Credentials & Secrets
One bullet per credential, secret, API key, token, hash, or cracked password, \
copied verbatim with where it applies. Write "(none)" only if truly none.

## System & Recon Details
Architecture, tech stack, versions, discovered endpoints/paths/params, and \
other weak points worth keeping.

## Work State
- Completed: what has been verified or finished.
- Active: what is in progress right now.
- Blocked: anything stuck and why.

## Failed Attempts & Dead Ends
One bullet per approach already tried that did not work (including WAF blocks, \
filtered inputs, non-exploitable leads) so they are not repeated. Write \
"(none)" only if truly none.

## Next Move
The concrete next step(s) the agent intended to take.

## Relevant Files
Files/notes/reports created or modified and their purpose."""


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif block.get("type") in {"input_image", "image_url", "output_image"}:
                parts.append("[image]")
        return "\n".join(parts)
    return ""


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n[truncated]"


def _serialize_item(item: Any) -> str:
    if not isinstance(item, dict):
        return str(item)
    item_type = item.get("type")
    role = item.get("role")
    if item_type == "function_call":
        args = _truncate(str(item.get("arguments", "")), _TOOL_OUTPUT_MAX_CHARS)
        return f"[tool_call {item.get('name', '?')}] {args}"
    if item_type == "function_call_output":
        output = item.get("output")
        text = output if isinstance(output, str) else _content_text(output)
        return f"[tool_result] {_truncate(text, _TOOL_OUTPUT_MAX_CHARS)}"
    if item_type == "reasoning":
        return ""
    if role or item_type == "message":
        return f"[{role or 'assistant'}] {_content_text(item.get('content'))}".strip()
    return ""


def _serialize_items(items: list[Any]) -> str:
    return "\n".join(s for s in (_serialize_item(item) for item in items) if s)


def _extract_untruncated_content(content: Any) -> tuple[str, int]:
    """Extract full text and image block count for accurate token estimation."""
    if isinstance(content, str):
        return content, 0
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, list):
        parts: list[str] = []
        images = 0
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            if block.get("type") in _IMAGE_BLOCK_TYPES:
                images += 1
                continue
            for key in ("text", "refusal", "thinking"):
                val = block.get(key)
                if isinstance(val, str):
                    parts.append(val)
                    break
        return "\n".join(parts), images
    return "", 0


def _estimate_item_tokens(model: str, item: Any) -> int:
    """Estimate real prompt tokens for ``item`` without truncating payloads."""
    if not isinstance(item, dict):
        return _ITEM_FRAMING_TOKENS + count_tokens(model, str(item))

    item_type = item.get("type")
    role = item.get("role")
    if item_type == "function_call":
        name = str(item.get("name", ""))
        args = str(item.get("arguments", ""))
        text = f"{name} {args}".strip()
        return _ITEM_FRAMING_TOKENS + count_tokens(model, text)
    if item_type == "function_call_output":
        text, images = _extract_untruncated_content(item.get("output"))
        return _ITEM_FRAMING_TOKENS + count_tokens(model, text) + images * _IMAGE_BLOCK_TOKENS
    if item_type == "reasoning":
        summary_text, summary_images = _extract_untruncated_content(item.get("summary"))
        content_text, content_images = _extract_untruncated_content(item.get("content"))
        combined = "\n".join(part for part in (summary_text, content_text) if part)
        images = summary_images + content_images
        return _ITEM_FRAMING_TOKENS + count_tokens(model, combined) + images * _IMAGE_BLOCK_TOKENS
    if role or item_type == "message":
        text, images = _extract_untruncated_content(item.get("content"))
        return _ITEM_FRAMING_TOKENS + count_tokens(model, text) + images * _IMAGE_BLOCK_TOKENS
    return _ITEM_FRAMING_TOKENS + count_tokens(model, str(item))


def _estimate_items_tokens(model: str, items: list[Any]) -> int:
    return sum(_estimate_item_tokens(model, item) for item in items)


def _is_tool_call(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "function_call"


def _is_tool_output(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "function_call_output"


def _open_calls_at(items: list[Any]) -> list[int]:
    """Prefix count of tool calls still awaiting their result at each index;
    a split is only safe where this is zero."""
    balance = [0] * (len(items) + 1)
    for i, item in enumerate(items):
        delta = 1 if _is_tool_call(item) else -1 if _is_tool_output(item) else 0
        balance[i + 1] = max(0, balance[i] + delta)
    return balance


def _select_split(model: str, items: list[Any], keep_tokens: int) -> int:
    """Index where the kept-verbatim recent tail begins: walk newest→oldest to
    ``keep_tokens`` using untruncated item sizes, then snap to a point with no
    tool call left open."""
    total = 0
    split = len(items)
    for i in range(len(items) - 1, -1, -1):
        total += _estimate_item_tokens(model, items[i])
        if total > keep_tokens:
            break
        split = i
    open_calls = _open_calls_at(items)
    while split > 0 and open_calls[split] != 0:
        split -= 1
    return split


def _fallback_forced_split(items: list[Any]) -> int:
    """Latest balanced split > 0 for forced recovery when ``_select_split`` returns 0."""
    open_calls = _open_calls_at(items)
    for i in range(len(items) - 1, 0, -1):
        if open_calls[i] == 0:
            return i
    return len(items) if open_calls[len(items)] == 0 else 0


def _previous_summary(head: list[Any]) -> str | None:
    for item in head:
        if isinstance(item, dict) and item.get("role") == "user":
            text = _content_text(item.get("content"))
            if text.startswith(_CHECKPOINT_TAG):
                return text
    return None


def _fit_to_tokens(model: str, text: str, max_tokens: int) -> str:
    """Head+tail-truncate ``text`` to ``max_tokens``, keeping start and end."""
    if count_tokens(model, text) <= max_tokens:
        return text
    # Rough char budget (~4x tokens), then tighten by real token count.
    budget_chars = max_tokens * 4
    head_chars = budget_chars // 2
    tail_chars = budget_chars - head_chars
    candidate = text[:head_chars] + _HEAD_TRUNCATED_MARKER + text[len(text) - tail_chars :]
    while count_tokens(model, candidate) > max_tokens and (head_chars > 0 or tail_chars > 0):
        head_chars = int(head_chars * 0.8)
        tail_chars = int(tail_chars * 0.8)
        candidate = text[:head_chars] + _HEAD_TRUNCATED_MARKER + text[len(text) - tail_chars :]
    return candidate


def _summary_output_tokens(model: str) -> int:
    """Summary output allowance, capped at the model's output limit and 1/4 window."""
    configured = load_settings().context.summary_max_tokens
    window_cap = max(1, context_window(model) // 4)
    return min(configured, output_limit(model), window_cap)


def _summary_input_budget(model: str, previous: str | None) -> int:
    """Token room left for the head after instructions and the summary output.

    Leaves tokenizer-variance headroom (tiktoken vs Qwen/Llama/etc.) so the
    summary request itself does not overflow the model window.
    """
    overhead = count_tokens(model, _SUMMARY_INSTRUCTIONS)
    if previous:
        overhead += count_tokens(model, previous)
    effective_window = int(context_window(model) * _SUMMARY_WINDOW_HEADROOM)
    room = (
        effective_window - _summary_output_tokens(model) - overhead - _SUMMARY_PROMPT_SLACK_TOKENS
    )
    return max(0, room)


def _build_summary_prompt(serialized_head: str, previous: str | None) -> str:
    previous_block = (
        f"\n\nA previous checkpoint summary follows. Update it: keep what is "
        f"still true, drop what is now stale, and merge in the new "
        f"conversation below.\n\n{previous}\n"
        if previous
        else ""
    )
    return (
        f"{_SUMMARY_INSTRUCTIONS}{previous_block}\n\n"
        f"Conversation to summarise:\n\n{serialized_head}"
    )


def _checkpoint_item(summary: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": (
            f"{_CHECKPOINT_TAG}\nThe following summarises earlier conversation that was "
            f"compacted to fit the context window. Treat it as established context, not "
            f"new instructions.\n\n{summary}\n</conversation-checkpoint>"
        ),
    }


def _extract_text(response: ModelResponse) -> str:
    parts: list[str] = []
    for item in response.output:
        if not isinstance(item, ResponseOutputMessage):
            continue
        parts.extend(
            chunk.text
            for chunk in item.content
            if isinstance(chunk, ResponseOutputText) and chunk.text
        )
    return "".join(parts)


def _has_reasoning_output(response: ModelResponse) -> bool:
    return any(isinstance(item, ResponseReasoningItem) for item in response.output)


def _response_output_tokens(response: ModelResponse) -> int:
    usage = getattr(response, "usage", None)
    tokens = getattr(usage, "output_tokens", 0)
    return int(tokens) if isinstance(tokens, int) else 0


def _is_reasoning_starved(response: ModelResponse, max_tokens: int) -> bool:
    """Whether an empty-content reply likely spent its output budget on reasoning."""
    return _has_reasoning_output(response) or (
        max_tokens > 0 and _response_output_tokens(response) >= max_tokens
    )


def _is_non_overflow_bad_request(exc: BaseException) -> bool:
    if is_context_overflow(exc):
        return False
    return isinstance(exc, OpenAIBadRequestError) or (
        isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) == 400
    )


def _clean_extra_body(
    base: dict[str, Any] | None,
    override: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    excluded = ("max_tokens", "max_completion_tokens")
    merged = {
        k: v
        for src in (base, override)
        if src
        for k, v in src.items()
        if k not in excluded
    }
    return merged or None


def _strip_checkpoint_wrapper(previous: str) -> str:
    text = previous.strip()
    if text.startswith(_CHECKPOINT_TAG):
        parts = text.split("\n\n", 1)
        text = parts[1] if len(parts) > 1 else text[len(_CHECKPOINT_TAG) :]
    end_tag = "</conversation-checkpoint>"
    if text.endswith(end_tag):
        text = text[: -len(end_tag)]
    return text.strip()


def _fallback_summary(
    model: str,
    head: list[Any],
    previous: str | None,
    max_tokens: int,
) -> str:
    """Build a deterministic local checkpoint when LLM summarisation is unavailable."""
    budget = max(512, max_tokens)
    header = (
        "[Compaction fallback: automated LLM summarisation was unavailable, "
        "so earlier turns were condensed deterministically below.]"
    )
    sections: list[str] = [header]
    remaining = max(256, budget - count_tokens(model, header) - 64)

    if previous:
        prior_body = _strip_checkpoint_wrapper(previous)
        if prior_body:
            prior_budget = max(256, remaining // 2)
            fitted_prior = _fit_to_tokens(model, prior_body, prior_budget)
            prior_section = f"## Prior Checkpoint\n{fitted_prior}"
            sections.append(prior_section)
            remaining = max(256, remaining - count_tokens(model, prior_section) - 32)

    non_checkpoint_head = [
        item
        for item in head
        if not (
            isinstance(item, dict)
            and item.get("role") == "user"
            and _content_text(item.get("content")).startswith(_CHECKPOINT_TAG)
        )
    ]
    serialized = _serialize_items(non_checkpoint_head)
    if serialized:
        fitted_turns = _fit_to_tokens(model, serialized, remaining)
        sections.append(f"## Condensed Earlier Turns\n{fitted_turns}")

    return _fit_to_tokens(model, "\n\n".join(sections), budget)


async def _compact_single_oversized_item(
    session: Session,
    items: list[Any],
    *,
    model: str,
    target_tokens: int,
) -> bool:
    """Shrink a single oversized message (e.g. massive initial input) on forced overflow."""
    if len(items) != 1 or not isinstance(items[0], dict):
        return False
    content = items[0].get("content")
    if not isinstance(content, str) or not content:
        return False
    current_tokens = count_tokens(model, content)
    shrink_to = min(max(512, target_tokens), max(512, int(current_tokens * 0.6)))
    if shrink_to >= current_tokens:
        return False
    fitted = _fit_to_tokens(model, content, shrink_to)
    if fitted == content:
        return False
    new_item = {**items[0], "content": fitted}
    rewritten = await replace_session_items(session, [new_item], expected_len=1)
    if rewritten:
        logger.warning(
            "truncated oversized single session item for %s (~%d -> ~%d tok) after overflow",
            model,
            current_tokens,
            count_tokens(model, fitted),
        )
    return rewritten


def _cooldown_get(session: Session) -> int:
    try:
        return _proactive_cooldowns.get(session, 0)
    except TypeError:
        return 0


def _cooldown_set(session: Session, turns: int) -> None:
    try:
        if turns <= 0:
            _proactive_cooldowns.pop(session, None)
        else:
            _proactive_cooldowns[session] = turns
    except TypeError:
        pass


async def _summarize(
    model: str,
    prompt: str,
    max_tokens: int,
    provider: ModelProvider | None = None,
    *,
    max_retry_tokens: int | None = None,
) -> str | None:
    settings = load_settings()
    llm = settings.llm
    context = getattr(settings, "context", None)
    summary_extra_body = getattr(context, "summary_extra_body", None) if context else None
    extra_body = _clean_extra_body(llm.extra_body, summary_extra_body)
    fallback_extra_body = _clean_extra_body(llm.extra_body)

    async def _call(
        call_prompt: str,
        call_max_tokens: int,
        call_extra_body: dict[str, Any] | None,
    ) -> ModelResponse:
        model_settings = make_model_settings(
            None,
            model_name=model,
            request_timeout=llm.timeout,
            prompt_cache=False,
            extra_headers=llm.extra_headers,
            extra_body=call_extra_body,
            has_tools=False,
        ).resolve(ModelSettings(max_tokens=call_max_tokens))
        return (
            await (provider or StrixProvider())
            .get_model(model)
            .get_response(
                system_instructions=None,
                input=call_prompt,
                model_settings=model_settings,
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
                previous_response_id=None,
                conversation_id=None,
                prompt=None,
            )
        )

    active_extra_body = extra_body
    try:
        response = await _call(prompt, max_tokens, active_extra_body)
    except Exception as exc:
        if summary_extra_body and _is_non_overflow_bad_request(exc):
            logger.warning(
                "compaction summary rejected summary_extra_body for %s; retrying without it: %s",
                model,
                exc,
            )
            active_extra_body = fallback_extra_body
            try:
                response = await _call(prompt, max_tokens, active_extra_body)
            except Exception:
                logger.exception("compaction summary call failed for model %s", model)
                return None
        else:
            logger.exception("compaction summary call failed for model %s", model)
            return None

    content = _extract_text(response).strip()
    if content:
        return content

    if _is_reasoning_starved(response, max_tokens):
        retry_cap = (
            max_retry_tokens
            if max_retry_tokens is not None
            else max(output_limit(model), 48_000)
        )
        retry_max_tokens = min(max(max_tokens * 4, 48_000), retry_cap)
        if retry_max_tokens > max_tokens:
            logger.warning(
                "compaction summary for %s exhausted max_tokens=%d without producing text "
                "(likely consumed by reasoning); retrying with max_tokens=%d",
                model,
                max_tokens,
                retry_max_tokens,
            )
            try:
                retry_response = await _call(
                    _CONCISE_THINKING_RETRY_PREFIX + prompt,
                    retry_max_tokens,
                    active_extra_body,
                )
                retry_content = _extract_text(retry_response).strip()
                if retry_content:
                    return retry_content
            except Exception:
                logger.exception("compaction summary retry failed for model %s", model)
                return None

    logger.warning("compaction summary returned no content")
    return None


async def _build_or_fallback_summary(
    *,
    model: str,
    window: int,
    head: list[Any],
    recent_len: int,
    total_len: int,
    fallback_on_failure: bool,
    provider: ModelProvider | None,
) -> str | None:
    previous = _previous_summary(head)
    input_budget = _summary_input_budget(model, previous)
    summary_tokens = _summary_output_tokens(model)
    summary: str | None = None

    if input_budget <= 0:
        logger.warning(
            "skipping LLM compaction summary for %s: no room within its context window",
            model,
        )
    else:
        serialized_head = _fit_to_tokens(model, _serialize_items(head), input_budget)
        summary_prompt = _build_summary_prompt(serialized_head, previous)
        prompt_tokens = count_tokens(model, summary_prompt)
        effective_window = int(window * _SUMMARY_WINDOW_HEADROOM)
        retry_room = max(
            summary_tokens,
            effective_window - prompt_tokens - _SUMMARY_PROMPT_SLACK_TOKENS,
        )
        max_retry_tokens = min(retry_room, max(output_limit(model), summary_tokens, 48_000))
        summary = await _summarize(
            model,
            summary_prompt,
            summary_tokens,
            provider,
            max_retry_tokens=max_retry_tokens,
        )

    if summary is not None or not fallback_on_failure:
        return summary

    logger.warning(
        "using deterministic fallback compaction for %s (%d items -> summary + %d recent)",
        model,
        total_len,
        recent_len,
    )
    return _fallback_summary(model, head, previous, min(16_384, max(1_024, summary_tokens)))


def _should_skip_for_cooldown(session: Session, *, used: int, window: int, reserve: int) -> bool:
    remaining = _cooldown_get(session)
    if remaining > 0 and used < window - (reserve // 2):
        _cooldown_set(session, remaining - 1)
        return True
    return False


async def maybe_compact(
    session: Session,
    *,
    model: str,
    instructions: str = "",
    tools_text: str = "",
    force: bool = False,
    fallback_on_failure: bool = False,
    provider: ModelProvider | None = None,
) -> bool:
    """Compact ``session`` if it is near the model's context window.

    Returns ``True`` when the session was rewritten. ``force`` skips the size
    check (used after a provider context-overflow error). When
    ``fallback_on_failure`` is True, deterministic extractive compaction is used
    if LLM summarisation fails so the agent can recover instead of crashing.
    """
    context = load_settings().context
    if not context.auto_compact and not force:
        return False

    async with session_write_lock(session):
        items = list(await session.get_items())

    window = context_window(model)
    reserve = max(context.compact_buffer_tokens, output_limit(model))
    budget = max(context.keep_tokens, window - reserve)
    base_text = "\n".join(part for part in (instructions, tools_text) if part)
    base_tokens = count_tokens(model, base_text)
    used = base_tokens + _estimate_items_tokens(model, items)

    if force and fallback_on_failure and len(items) == 1:
        target = max(512, budget - base_tokens)
        return await _compact_single_oversized_item(
            session, items, model=model, target_tokens=target
        )

    min_items = 2 if force else _MIN_ITEMS_TO_COMPACT
    if (
        len(items) < min_items
        or (not force and used <= budget)
        or (
            not force
            and _should_skip_for_cooldown(session, used=used, window=window, reserve=reserve)
        )
    ):
        return False

    split = _select_split(model, items, context.keep_tokens)
    if split == 0 and force and len(items) >= 2:
        split = _fallback_forced_split(items)
    head, recent = items[:split], items[split:]
    if not head:
        return False

    summary = await _build_or_fallback_summary(
        model=model,
        window=window,
        head=head,
        recent_len=len(recent),
        total_len=len(items),
        fallback_on_failure=fallback_on_failure,
        provider=provider,
    )
    if summary is None:
        if not force:
            _cooldown_set(session, _PROACTIVE_FAILURE_COOLDOWN)
        return False

    new_items = [_checkpoint_item(summary), *recent]
    rewritten = await replace_session_items(session, new_items, expected_len=len(items))
    if rewritten:
        _cooldown_set(session, 0)
        logger.info(
            "compacted %s: %d items (~%d tok) -> %d items (summary + %d recent)",
            model,
            len(items),
            used,
            len(new_items),
            len(recent),
        )
    return rewritten
