"""Tests for provider-agnostic conversation compaction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from litellm.exceptions import BadRequestError, ContextWindowExceededError, RateLimitError
from openai import APIStatusError
from openai import BadRequestError as OpenAIBadRequestError
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from strix.config import ContextSettings
from strix.llm import compaction


if TYPE_CHECKING:
    from agents.memory.session_settings import SessionSettings


class FakeSession:
    """Minimal in-memory Session for exercising compaction."""

    session_id = "fake"
    session_settings: SessionSettings | None = None

    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)

    async def get_items(self, limit: int | None = None) -> list[Any]:
        return list(self._items) if limit is None else list(self._items[-limit:])

    async def add_items(self, items: list[Any]) -> None:
        self._items.extend(items)

    async def clear_session(self) -> None:
        self._items = []

    async def pop_item(self) -> Any:
        return self._items.pop() if self._items else None


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _call(call_id: str, name: str = "exec_command") -> dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"}


def _output(call_id: str, text: str = "done") -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _turns(n: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        items += [
            _user(f"task {i}"),
            _call(f"c{i}"),
            _output(f"c{i}", f"result {i}"),
            _assistant(f"ok {i}"),
        ]
    return items


def _has_orphan_tool_output(items: list[Any]) -> bool:
    call_ids = {i["call_id"] for i in items if compaction._is_tool_call(i)}
    return any(i["call_id"] not in call_ids for i in items if compaction._is_tool_output(i))


def test_is_context_overflow_uses_litellm_typed_error() -> None:
    overflow = ContextWindowExceededError(
        message="context length exceeded", model="m", llm_provider="openai"
    )
    assert compaction.is_context_overflow(overflow)
    assert not compaction.is_context_overflow(
        RateLimitError(message="slow down", model="m", llm_provider="openai")
    )
    assert not compaction.is_context_overflow(RuntimeError("maximum context length is 8192"))


def test_is_context_overflow_matches_untyped_openrouter_400() -> None:
    # OpenRouter overflows arrive as a plain BadRequestError, so match the message.
    openrouter = BadRequestError(
        message=(
            "litellm.BadRequestError: This endpoint's maximum context length is 16385 "
            "tokens. However, you requested about 75064 tokens. Please reduce the length "
            "of the messages."
        ),
        model="openrouter/openai/gpt-3.5-turbo",
        llm_provider="openrouter",
    )
    assert compaction.is_context_overflow(openrouter)


def test_is_context_overflow_ignores_rate_limit_shaped_bad_request() -> None:
    # A 400 that is really throttling must never be treated as an overflow.
    throttled = BadRequestError(
        message="Rate limit exceeded, please slow down",
        model="openrouter/openai/gpt-4o",
        llm_provider="openrouter",
    )
    assert not compaction.is_context_overflow(throttled)
    unrelated = BadRequestError(
        message="Invalid value for 'temperature'", model="m", llm_provider="openrouter"
    )
    assert not compaction.is_context_overflow(unrelated)


def test_is_context_overflow_matches_openai_vllm_400_and_wrapped_cause() -> None:
    req = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
    vllm = OpenAIBadRequestError(
        message=(
            "Error code: 400 - {'error': {'message': \"This model's maximum context "
            "length is 220000 tokens. However, your prompt contains at least 220001 "
            'input tokens. Please reduce the length of the input."}}'
        ),
        response=httpx.Response(400, request=req),
        body=None,
    )
    assert compaction.is_context_overflow(vllm)

    # Wrapped via __cause__ (and __context__) is detected too.
    wrapped = RuntimeError("stream failed")
    wrapped.__cause__ = vllm
    assert compaction.is_context_overflow(wrapped)

    # HTTP 413 / 422 status errors with overflow phrasing are also matched.
    too_large = APIStatusError(
        "Request entity too large: exceeds the context limit",
        response=httpx.Response(413, request=req),
        body=None,
    )
    assert compaction.is_context_overflow(too_large)
    unprocessable = APIStatusError(
        "input exceeds max_model_len",
        response=httpx.Response(422, request=req),
        body=None,
    )
    assert compaction.is_context_overflow(unprocessable)

    # Rate-limit/429 phrasing and unrelated 400s remain excluded.
    throttled_openai = OpenAIBadRequestError(
        message="Rate limit exceeded; too many requests",
        response=httpx.Response(400, request=req),
        body=None,
    )
    assert not compaction.is_context_overflow(throttled_openai)
    http_429 = APIStatusError(
        "maximum context length rate limit",
        response=httpx.Response(429, request=req),
        body=None,
    )
    assert not compaction.is_context_overflow(http_429)
    unrelated_openai = OpenAIBadRequestError(
        message="Invalid parameter: temperature must be <= 2",
        response=httpx.Response(400, request=req),
        body=None,
    )
    assert not compaction.is_context_overflow(unrelated_openai)


def test_select_split_never_orphans_tool_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compaction, "count_tokens", lambda _m, t: len(t))
    items = _turns(10)
    split = compaction._select_split("m", items, keep_tokens=25)
    recent = items[split:]
    assert recent  # something is kept
    assert not _has_orphan_tool_output(recent)


def test_select_split_handles_parallel_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compaction, "count_tokens", lambda _m, _t: 1)
    # Two parallel calls then their two outputs.
    items = [
        _user("start"),
        _call("a"),
        _call("b"),
        _output("a"),
        _output("b"),
        _assistant("done"),
    ]
    # keep_tokens picks a boundary that would land between the calls/outputs.
    per_item = 1 + compaction._ITEM_FRAMING_TOKENS
    split = compaction._select_split("m", items, keep_tokens=2 * per_item)
    assert split == 1
    assert not _has_orphan_tool_output(items[split:])


def _patch_budget(monkeypatch: pytest.MonkeyPatch, *, keep_tokens: int, window: int) -> None:
    monkeypatch.setattr(compaction, "count_tokens", lambda _m, t: len(t))
    monkeypatch.setattr(compaction, "context_window", lambda _m: window)
    monkeypatch.setattr(compaction, "output_limit", lambda _m: 0)
    context = ContextSettings()
    context.keep_tokens = keep_tokens
    context.compact_buffer_tokens = 0
    context.summary_max_tokens = 64
    context.auto_compact = True
    settings = SimpleNamespace(
        context=context,
        llm=SimpleNamespace(
            api_key=None, api_base=None, timeout=1, extra_headers=None, extra_body=None
        ),
    )
    monkeypatch.setattr(compaction, "load_settings", lambda: settings)


def _model_response(text: str) -> Any:
    chunk = ResponseOutputText(annotations=[], text=text, type="output_text")
    message = ResponseOutputMessage(
        id="msg", content=[chunk], role="assistant", status="completed", type="message"
    )
    return SimpleNamespace(output=[message])


def _patch_summary(
    monkeypatch: pytest.MonkeyPatch, text: str, captured: dict[str, Any] | None = None
) -> None:
    class FakeModel:
        async def get_response(self, **kwargs: Any) -> Any:
            if captured is not None:
                captured.update(kwargs)
            return _model_response(text)

    class FakeProvider:
        def get_model(self, model_name: str | None) -> Any:
            if captured is not None:
                captured["model"] = model_name
            return FakeModel()

    monkeypatch.setattr(compaction, "StrixProvider", FakeProvider)


@pytest.mark.asyncio
async def test_maybe_compact_noop_when_within_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_budget(monkeypatch, keep_tokens=50, window=1_000_000)
    session = FakeSession(_turns(10))
    before = await session.get_items()

    assert await compaction.maybe_compact(session, model="m") is False
    assert await session.get_items() == before


@pytest.mark.asyncio
async def test_maybe_compact_rewrites_and_keeps_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    _patch_summary(monkeypatch, "SUMMARY BODY")
    session = FakeSession(_turns(12))

    assert await compaction.maybe_compact(session, model="m", force=True) is True

    items = await session.get_items()
    assert items[0]["role"] == "user"
    assert items[0]["content"].startswith(compaction._CHECKPOINT_TAG)
    assert "SUMMARY BODY" in items[0]["content"]
    assert len(items) < len(_turns(12))
    assert not _has_orphan_tool_output(items)


@pytest.mark.asyncio
async def test_maybe_compact_updates_previous_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    # Window large enough to leave real room for the summary instructions.
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "NEW", captured)

    prior = compaction._checkpoint_item("OLD SUMMARY TEXT")
    session = FakeSession([prior, *_turns(12)])

    assert await compaction.maybe_compact(session, model="m", force=True) is True
    assert "OLD SUMMARY TEXT" in captured["input"]


@pytest.mark.asyncio
async def test_summarize_routes_through_provider_with_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    monkeypatch.setattr(
        compaction,
        "load_settings",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                api_key=None,
                api_base=None,
                timeout=1,
                extra_headers={"X-Feature-Key": "svc"},
                extra_body={"service_tier": "flex"},
            )
        ),
    )
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)

    assert await compaction._summarize("litellm/openai/some-model", "p", 64) == "S"
    assert captured["model"] == "litellm/openai/some-model"
    settings = captured["model_settings"]
    assert settings.extra_headers == {"X-Feature-Key": "svc"}
    assert settings.extra_body == {"service_tier": "flex"}
    assert settings.max_tokens == 64


def test_fit_to_tokens_truncates_oversized_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compaction, "count_tokens", lambda _m, t: len(t))
    text = "x" * 10_000

    fitted = compaction._fit_to_tokens("m", text, 500)

    assert len(fitted) <= 500
    assert compaction._HEAD_TRUNCATED_MARKER in fitted
    # Small text is returned untouched.
    assert compaction._fit_to_tokens("m", "short", 500) == "short"


def test_summary_output_tokens_capped_at_model_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    context = ContextSettings()
    monkeypatch.setattr(compaction, "load_settings", lambda: SimpleNamespace(context=context))

    monkeypatch.setattr(compaction, "output_limit", lambda _m: 1_000)
    context.summary_max_tokens = 4_096
    # Configured allowance above the model cap is clamped down to the cap.
    assert compaction._summary_output_tokens("m") == 1_000
    # Below the cap, the configured value is used unchanged.
    context.summary_max_tokens = 500
    assert compaction._summary_output_tokens("m") == 500


@pytest.mark.asyncio
async def test_maybe_compact_bounds_summary_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tiny window with a huge head must not send an oversized summary request.
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)
    big_turns = [{"role": "user", "content": "y" * 2_000} for _ in range(50)]
    session = FakeSession(big_turns)

    assert await compaction.maybe_compact(session, model="m") is True
    # count_tokens==len(chars); prompt must fit the model window.
    assert len(captured["input"]) <= 4_000


@pytest.mark.asyncio
async def test_summary_request_fits_when_room_is_below_old_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Head-input budget must shrink to the real room so the request fits.
    instructions = len(compaction._SUMMARY_INSTRUCTIONS)
    # Effective window after 0.85 headroom leaves ~300 tokens for the head.
    effective_target = instructions + 64 + compaction._SUMMARY_PROMPT_SLACK_TOKENS + 300
    window = int(effective_target / compaction._SUMMARY_WINDOW_HEADROOM) + 1
    _patch_budget(monkeypatch, keep_tokens=30, window=window)
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)
    session = FakeSession([{"role": "user", "content": "y" * 5_000} for _ in range(20)])

    assert await compaction.maybe_compact(session, model="m") is True
    assert len(captured["input"]) <= window


@pytest.mark.asyncio
async def test_maybe_compact_counts_untruncated_tool_outputs_reasoning_and_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Tool outputs > 2,000 chars and reasoning items are truncated/dropped by
    # _serialize_items(), so the untruncated estimator must still trigger compaction.
    _patch_budget(monkeypatch, keep_tokens=500, window=15_000)
    _patch_summary(monkeypatch, "SUMMARY")
    items: list[dict[str, Any]] = [
        _user("start"),
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "r" * 4_000}],
            "content": [{"type": "reasoning_text", "text": "t" * 4_000}],
        },
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "exec_command",
            "arguments": "a" * 3_000,
        },
        _output("c1", "o" * 8_000),
        {
            "type": "function_call",
            "call_id": "c2",
            "name": "browser",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "c2",
            "output": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
        _assistant("done"),
    ]
    # Verify _serialize_items alone would have severely undercounted (< 15_000).
    assert len(compaction._serialize_items(items)) < 15_000
    assert compaction._estimate_items_tokens("m", items) > 15_000

    session = FakeSession(items)
    assert await compaction.maybe_compact(session, model="m") is True


def test_select_split_uses_untruncated_sizes_and_preserves_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compaction, "count_tokens", lambda _m, t: len(t))
    items = [
        _user("u0"),
        _call("c0"),
        _output("c0", "x" * 10_000),
        _assistant("a0"),
        _call("c1"),
        _output("c1", "y" * 10_000),
        _assistant("a1"),
    ]
    # Keep budget is 3,000: _serialize_items would truncate c1's output to 2,000
    # and keep c1+output+a1, whereas untruncated estimation (10,000) excludes c1's
    # huge output and keeps only a1.
    split = compaction._select_split("m", items, keep_tokens=3_000)
    assert items[split:] == [_assistant("a1")]
    assert not _has_orphan_tool_output(items[split:])


@pytest.mark.asyncio
async def test_maybe_compact_force_falls_back_when_select_split_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even when all items fit inside keep_tokens (so _select_split returns 0) and
    # len(items) < _MIN_ITEMS_TO_COMPACT, force=True still compacts cleanly.
    _patch_budget(monkeypatch, keep_tokens=100_000, window=4_000)
    _patch_summary(monkeypatch, "FORCED SUMMARY")
    items = [_call("c1"), _output("c1", "huge"), _assistant("ok")]
    assert compaction._select_split("m", items, keep_tokens=100_000) == 0

    session = FakeSession(items)
    assert await compaction.maybe_compact(session, model="m", force=True) is True
    compacted = await session.get_items()
    assert compacted[0]["content"].startswith(compaction._CHECKPOINT_TAG)
    assert "FORCED SUMMARY" in compacted[0]["content"]
    assert not _has_orphan_tool_output(compacted)


@pytest.mark.asyncio
async def test_summarize_strips_max_tokens_from_extra_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    orig_extra_body = {
        "max_tokens": 32_768,
        "max_completion_tokens": 32_768,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    monkeypatch.setattr(
        compaction,
        "load_settings",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                api_key=None,
                api_base=None,
                timeout=1,
                extra_headers=None,
                extra_body=orig_extra_body,
            )
        ),
    )
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)

    assert await compaction._summarize("openai/qwen3-coder", "p", 4_096) == "S"
    settings = captured["model_settings"]
    assert settings.max_tokens == 4_096
    assert settings.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    # Original settings dict is never mutated.
    assert orig_extra_body["max_tokens"] == 32_768
    assert orig_extra_body["max_completion_tokens"] == 32_768


@pytest.mark.asyncio
async def test_maybe_compact_skips_when_summary_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)

    class BoomModel:
        async def get_response(self, **_kwargs: Any) -> Any:
            raise RuntimeError("boom")

    class BoomProvider:
        def get_model(self, _model_name: str | None) -> Any:
            return BoomModel()

    monkeypatch.setattr(compaction, "StrixProvider", BoomProvider)
    session = FakeSession(_turns(12))
    before = await session.get_items()

    assert await compaction.maybe_compact(session, model="m", force=True) is False
    assert await session.get_items() == before


@pytest.mark.asyncio
async def test_maybe_compact_skips_when_no_room_to_summarise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No room for any head -> no (doomed) summary is attempted.
    _patch_budget(monkeypatch, keep_tokens=30, window=200)
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)
    session = FakeSession(_turns(12))
    before = await session.get_items()

    assert await compaction.maybe_compact(session, model="m", force=True) is False
    assert not captured
    assert await session.get_items() == before


@pytest.mark.asyncio
async def test_summarize_merges_summary_extra_body_and_strips_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    monkeypatch.setattr(
        compaction,
        "load_settings",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                api_key=None,
                api_base=None,
                timeout=1,
                extra_headers=None,
                extra_body={"max_tokens": 32_768, "service_tier": "flex"},
            ),
            context=SimpleNamespace(
                summary_extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 999,
                }
            ),
        ),
    )
    captured: dict[str, Any] = {}
    _patch_summary(monkeypatch, "S", captured)

    assert await compaction._summarize("openai/qwen3-coder", "p", 8_192) == "S"
    settings = captured["model_settings"]
    assert settings.max_tokens == 8_192
    assert settings.extra_body == {
        "service_tier": "flex",
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.asyncio
async def test_summarize_retries_without_summary_extra_body_on_bad_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=4_000)
    monkeypatch.setattr(
        compaction,
        "load_settings",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                api_key=None,
                api_base=None,
                timeout=1,
                extra_headers=None,
                extra_body={"service_tier": "flex"},
            ),
            context=SimpleNamespace(
                summary_extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            ),
        ),
    )
    seen_extra_bodies: list[Any] = []

    class RejectExtraBodyModel:
        async def get_response(self, **kwargs: Any) -> Any:
            seen_extra_bodies.append(kwargs["model_settings"].extra_body)
            if len(seen_extra_bodies) == 1:
                raise OpenAIBadRequestError(
                    "Unrecognized request argument supplied: chat_template_kwargs",
                    response=httpx.Response(400, request=httpx.Request("POST", "https://api.test")),
                    body={"error": {"message": "Unrecognized request argument"}},
                )
            return SimpleNamespace(
                output=[
                    ResponseOutputMessage(
                        id="msg_ok",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[ResponseOutputText(type="output_text", text="OK", annotations=[])],
                    )
                ]
            )

    class Provider:
        def get_model(self, _model_name: str | None) -> Any:
            return RejectExtraBodyModel()

    monkeypatch.setattr(compaction, "StrixProvider", Provider)
    assert await compaction._summarize("openai/gpt-4o", "p", 4_096) == "OK"
    assert seen_extra_bodies == [
        {"service_tier": "flex", "chat_template_kwargs": {"enable_thinking": False}},
        {"service_tier": "flex"},
    ]


@pytest.mark.asyncio
async def test_summarize_retries_with_higher_budget_when_reasoning_starved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=200_000)
    monkeypatch.setattr(
        compaction,
        "load_settings",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                api_key=None,
                api_base=None,
                timeout=1,
                extra_headers=None,
                extra_body=None,
            ),
            context=SimpleNamespace(summary_extra_body=None),
        ),
    )
    calls: list[dict[str, Any]] = []

    class ReasoningStarvedModel:
        async def get_response(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if len(calls) == 1:
                # First call exhausts 4096 tokens inside reasoning with zero text content.
                return SimpleNamespace(
                    output=[ResponseReasoningItem(id="r1", type="reasoning", summary=[])],
                    usage=SimpleNamespace(output_tokens=4_096),
                )
            return SimpleNamespace(
                output=[
                    ResponseOutputMessage(
                        id="msg_retry",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[
                            ResponseOutputText(
                                type="output_text", text="RECOVERED SUMMARY", annotations=[]
                            )
                        ],
                    )
                ],
                usage=SimpleNamespace(output_tokens=1_200),
            )

    class Provider:
        def get_model(self, _model_name: str | None) -> Any:
            return ReasoningStarvedModel()

    monkeypatch.setattr(compaction, "StrixProvider", Provider)
    result = await compaction._summarize(
        "openai/qwen3-thinking", "summarize this", 4_096, max_retry_tokens=16_384
    )
    assert result == "RECOVERED SUMMARY"
    assert len(calls) == 2
    assert calls[0]["model_settings"].max_tokens == 4_096
    assert calls[1]["model_settings"].max_tokens == 16_384
    assert "Keep any internal reasoning extremely brief" in calls[1]["input"]


@pytest.mark.asyncio
async def test_maybe_compact_fallback_on_failure_preserves_prior_checkpoint_and_recent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=60, window=4_000)

    class EmptyModel:
        async def get_response(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(output=[], usage=SimpleNamespace(output_tokens=0))

    class EmptyProvider:
        def get_model(self, _model_name: str | None) -> Any:
            return EmptyModel()

    monkeypatch.setattr(compaction, "StrixProvider", EmptyProvider)
    prior = compaction._checkpoint_item("CRITICAL FINDING: SQLi in /api/login")
    session = FakeSession([prior, *_turns(12)])

    assert (
        await compaction.maybe_compact(session, model="m", force=True, fallback_on_failure=True)
        is True
    )
    compacted = await session.get_items()
    assert compacted[0]["content"].startswith(compaction._CHECKPOINT_TAG)
    assert "Compaction fallback" in compacted[0]["content"]
    assert "CRITICAL FINDING: SQLi in /api/login" in compacted[0]["content"]
    assert len(compacted) < 1 + len(_turns(12))
    assert not _has_orphan_tool_output(compacted)


@pytest.mark.asyncio
async def test_maybe_compact_single_oversized_item_truncates_on_forced_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=500, window=4_000)
    session = FakeSession([{"role": "user", "content": "A" * 20_000}])

    assert (
        await compaction.maybe_compact(session, model="m", force=True, fallback_on_failure=True)
        is True
    )
    items = await session.get_items()
    assert len(items) == 1
    assert len(items[0]["content"]) <= 4_000
    assert compaction._HEAD_TRUNCATED_MARKER in items[0]["content"]


@pytest.mark.asyncio
async def test_maybe_compact_proactive_failure_cooldown_avoids_per_turn_spam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_budget(monkeypatch, keep_tokens=30, window=10_000)
    # Give a buffer so used (~5k) is above budget (4k) but below critical threshold (7k).
    context = compaction.load_settings().context
    context.compact_buffer_tokens = 6_000
    summarize_calls = 0

    async def _empty_summarize(*_args: Any, **_kwargs: Any) -> str | None:
        nonlocal summarize_calls
        summarize_calls += 1
        return None

    monkeypatch.setattr(compaction, "_summarize", _empty_summarize)
    # Total size ~5,000 tokens (above 4,000 budget, below 7,000 critical threshold).
    session = FakeSession([{"role": "user", "content": "z" * 500} for _ in range(10)])

    assert await compaction.maybe_compact(session, model="m") is False
    assert summarize_calls == 1
    # Next 3 calls are skipped during cooldown.
    for _ in range(compaction._PROACTIVE_FAILURE_COOLDOWN):
        assert await compaction.maybe_compact(session, model="m") is False
    assert summarize_calls == 1
    # Call after cooldown elapses retries summarization.
    assert await compaction.maybe_compact(session, model="m") is False
    assert summarize_calls == 2
