"""Agent routing preferences must preserve the provider fallback ladder."""

from __future__ import annotations

import main
import pytest

from router import Router
from schemas import ChatRequest


def test_preference_moves_provider_to_front_and_keeps_fallbacks() -> None:
    candidates = ["ollama", "gemini", "nvidia", "groq"]
    assert main._prefer_candidates(candidates, "groq") == [
        "groq", "ollama", "gemini", "nvidia",
    ]


def test_unknown_or_empty_preference_keeps_original_order() -> None:
    candidates = ["ollama", "gemini", "nvidia"]
    assert main._prefer_candidates(candidates, None) == candidates
    assert main._prefer_candidates(candidates, "missing") == candidates


class _FakeProvider:
    capabilities = {
        "tools": True,
        "reasoning": True,
        "structured": True,
    }

    def __init__(self, name: str):
        self.name = name
        self.model = f"{name}-model"
        self.calls = 0

    async def chat(self, *args, **kwargs):
        self.calls += 1
        return {
            "model": self.model,
            "text": "ok",
            "tool_calls": [],
            "stop_reason": "end_turn",
            "input_tokens": 1,
            "output_tokens": 1,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "reasoning_applied": False,
            "tool_call_dialect": "none",
        }


@pytest.mark.asyncio
async def test_agent_preference_falls_back_when_preferred_is_unavailable(
    monkeypatch,
) -> None:
    preferred = _FakeProvider("gemini")
    fallback = _FakeProvider("nvidia")
    router = Router(
        {"gemini": preferred, "nvidia": fallback},
        ["gemini", "nvidia"],
    )
    router.state["gemini"].mark_unavailable(60, "test backoff")
    monkeypatch.setattr(main.app.state, "router", router, raising=False)
    monkeypatch.setattr(main.app.state, "router_pool", object(), raising=False)
    monkeypatch.setattr(main, "AGENT_ROUTING", {"planner": "gemini"})
    monkeypatch.setattr(main.db, "log_call", lambda **kwargs: None)

    result = await main.chat(ChatRequest(prompt="hello", agent="planner"))

    assert result["provider"] == "nvidia"
    assert preferred.calls == 0
    assert fallback.calls == 1
    assert result["attempted"][0]["provider"] == "gemini"
