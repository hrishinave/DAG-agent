"""Unit tests for recovery.classify_failure + plan_recovery.

These tests pin the keyword-matching classifier against the actual
error strings the gateway emits today. If a future gateway upgrade
changes the prose (e.g. "Service Unavailable" → "Backend Unavailable"),
the test fails LOUDLY rather than silently routing a transient error
through an upstream-failure re-plan path that would burn tokens.

Review round-3 #2: the classifier is keyword-based; without these
tests a gateway-prose change is a silent regression.

The strings below were captured from real httpx / FastAPI error
output in the V8 gateway logs and from the providers.py error
branches.
"""

from __future__ import annotations

import sys
from pathlib import Path

# When running via pytest the cwd is the tests/ dir; the recovery module
# sits one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from recovery import (
    _word_count_repair_candidate,
    classify_failure,
    handle_critic_verdict,
    plan_recovery,
)
from schemas import AgentResult


# Strings the gateway actually emits today. Each tuple is
# (error_text, expected_reason).
GATEWAY_TRANSIENT_STRINGS = [
    "exception: HTTPStatusError: Server error '503 Service Unavailable' for url 'http://localhost:8108/v1/chat'",
    "exception: HTTPStatusError: Server error '502 Bad Gateway' for url 'http://localhost:8108/v1/chat'",
    "exception: HTTPStatusError: Server error '504 Gateway Timeout' for url 'http://localhost:8108/v1/chat'",
    "Timeout occurred while waiting for provider reply",
    "Connection reset by peer",
    "httpx.ConnectError: All connection attempts failed",
]

GATEWAY_VALIDATION_STRINGS = [
    "planner: 2 malformed NodeSpec(s) emitted.\n  - successor={'foo': 'bar'} error=...",
    "1 validation error for NodeSpec\nskill\n  Field required",
    "researcher: malformed nodes emitted",
]

GENUINE_UPSTREAM_STRINGS = [
    "no code in upstream coder output",
    "file not found: /nonexistent/path.txt",
    "(not found)",
    "Tavily API returned no results for query 'xyz'",
    "",  # empty error text — treat as upstream by convention
]


@pytest.mark.parametrize("err", GATEWAY_TRANSIENT_STRINGS)
def test_classify_transient(err: str) -> None:
    assert classify_failure(err) == "transient", f"misclassified transient: {err!r}"


@pytest.mark.parametrize("err", GATEWAY_VALIDATION_STRINGS)
def test_classify_validation(err: str) -> None:
    assert classify_failure(err) == "validation_error", f"misclassified validation: {err!r}"


@pytest.mark.parametrize("err", GENUINE_UPSTREAM_STRINGS)
def test_classify_upstream(err: str) -> None:
    assert classify_failure(err) == "upstream_failure", f"misclassified upstream: {err!r}"


def test_plan_recovery_transient_skips() -> None:
    d = plan_recovery(failed_skill="researcher",
                      error_text=GATEWAY_TRANSIENT_STRINGS[0],
                      failed_node_id="n:42")
    assert d.action == "skip"
    assert d.reason == "transient"
    assert d.failure_report is None


def test_plan_recovery_validation_skips() -> None:
    d = plan_recovery(failed_skill="planner",
                      error_text=GATEWAY_VALIDATION_STRINGS[0],
                      failed_node_id="n:1")
    assert d.action == "skip"
    assert d.reason == "validation_error"


def test_plan_recovery_planner_failure_never_replans() -> None:
    # Even genuinely-upstream "planner failed" never triggers a re-plan;
    # that would loop forever on a stubborn planner.
    d = plan_recovery(failed_skill="planner",
                      error_text="no code in upstream coder output",
                      failed_node_id="n:1")
    assert d.action == "skip"
    assert d.reason == "upstream_failure"


def test_plan_recovery_upstream_failure_replans() -> None:
    d = plan_recovery(failed_skill="researcher",
                      error_text="Tavily returned no results",
                      failed_node_id="n:7")
    assert d.action == "replan"
    assert d.reason == "upstream_failure"
    assert d.failure_report and "n:7" in d.failure_report
    assert "researcher" in d.failure_report


# ── Critic-fail splice tests (review round-3 #3) ────────────────────────────
#
# The end-to-end haiku run did exercise the Critic node, but the Critic
# returned `pass`. The fail-splice path therefore wasn't visible at the
# orchestrator level. These tests drive `handle_critic_verdict` directly
# with a synthetic fail-verdict AgentResult so the splice mechanics are
# verified without depending on an LLM disagreeing with itself.

class _StubGraph:
    """Minimal stand-in for flow.Graph used by handle_critic_verdict."""

    def __init__(self):
        from networkx import DiGraph
        self.g = DiGraph()
        self._added: list[tuple[str, str, list[str], dict]] = []
        self._marks: list[tuple[str, str]] = []
        self._counter = 0

    def mark(self, nid: str, status: str) -> None:
        if nid in self.g.nodes:
            self.g.nodes[nid]["status"] = status
        self._marks.append((nid, status))

    def add_node(self, skill: str, inputs: list, metadata: dict | None = None) -> str:
        self._counter += 1
        nid = f"n:rec{self._counter}"
        self.g.add_node(nid, skill=skill, inputs=list(inputs),
                        metadata=dict(metadata or {}), status="pending")
        self._added.append((nid, skill, list(inputs), dict(metadata or {})))
        return nid


def _seed_critic_branch(graph: _StubGraph, *, auto_inserted: bool):
    """Build target → critic → child shape. When auto_inserted=True the
    critic carries target/child in metadata (as Graph.extend_from sets);
    when False the critic was emitted explicitly by the Planner and the
    handler must derive both from graph structure."""
    graph.g.add_node("n:t", skill="distiller", status="complete",
                     inputs=["USER_QUERY"], metadata={})
    graph.g.add_node("n:c", skill="critic", status="complete",
                     inputs=["n:t"],
                     metadata={"target": "n:t", "child": "n:f"} if auto_inserted else {})
    graph.g.add_node("n:f", skill="formatter", status="pending",
                     inputs=["n:c"], metadata={})
    graph.g.add_edge("n:t", "n:c")
    graph.g.add_edge("n:c", "n:f")


def _fail_result() -> AgentResult:
    return AgentResult(success=True, agent_name="critic",
                       output={"verdict": "fail", "rationale": "syllables off"})


def test_word_count_repair_removes_only_known_filler_for_one_word_surplus() -> None:
    output = {
        "summary": (
            "The DAG orchestrator enables parallel work execution and supports "
            "efficient branch error recovery."
        ),
    }
    candidate = _word_count_repair_candidate(
        output,
        "The draft contains 13 whitespace-separated words, not 12.",
    )
    assert candidate == (
        "The DAG orchestrator enables parallel work execution and supports "
        "branch error recovery."
    )
    assert len(candidate.split()) == 12


def test_word_count_repair_refuses_unsafe_rewrite() -> None:
    assert _word_count_repair_candidate(
        {"summary": "one two three four"},
        "The draft contains four words, not 3.",
    ) is None


def test_critic_fail_auto_inserted_splices_planner_and_skips_child() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=True)
    recovered: dict[str, bool] = {}
    cap: list[str] = []
    handled = handle_critic_verdict("n:c", _fail_result(), g, recovered, cap)
    assert handled is True
    assert ("n:f", "skipped") in g._marks, "child was not skipped"
    added_skills = [a[1] for a in g._added]
    assert added_skills == ["planner"], "expected exactly one planner recovery"
    assert g._added[0][3]["recovers"] == "n:t"
    assert g._added[0][3]["recovery_reason"] == "critic_fail"
    assert cap == []


def test_critic_fail_explicit_critic_derives_target_and_child_from_graph() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=False)
    recovered: dict[str, bool] = {}
    cap: list[str] = []
    handled = handle_critic_verdict("n:c", _fail_result(), g, recovered, cap)
    assert handled is True
    assert ("n:f", "skipped") in g._marks
    assert g._added[0][3]["recovers"] == "n:t"
    assert cap == []


def test_critic_fail_skips_every_gated_child() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=False)
    g.g.add_node("n:f2", skill="formatter", status="pending",
                 inputs=["n:c"], metadata={})
    g.g.add_edge("n:c", "n:f2")
    recovered: dict[str, bool] = {}
    cap: list[str] = []

    handled = handle_critic_verdict("n:c", _fail_result(), g, recovered, cap)

    assert handled is True
    assert ("n:f", "skipped") in g._marks
    assert ("n:f2", "skipped") in g._marks


def test_critic_fail_cap_fires_on_second_failure_for_same_target() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=True)
    recovered: dict[str, bool] = {"n:t": True}  # already recovered once
    cap: list[str] = []
    handled = handle_critic_verdict("n:c", _fail_result(), g, recovered, cap)
    assert handled is True
    assert cap == ["n:t"], "cap-hit should be surfaced for future logging"
    assert [a[1] for a in g._added] == [], "no second planner should be queued"


def test_critic_fail_cap_follows_replacement_node_lineage() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=True)
    # Model the writer and Critic emitted by the first recovery Planner. The
    # writer has a new node id but retains the original branch identity.
    g.g.remove_node("n:t")
    g.g.remove_node("n:c")
    g.g.add_node(
        "n:t2", skill="summariser", status="complete",
        inputs=["USER_QUERY"],
        metadata={"recovery_root": "n:t", "recovery_attempt": 1},
    )
    g.g.add_node(
        "n:c2", skill="critic", status="complete", inputs=["n:t2"],
        metadata={"target": "n:t2", "child": "n:f"},
    )
    g.g.add_edge("n:t2", "n:c2")
    g.g.add_edge("n:c2", "n:f")
    recovered: dict[str, bool] = {}
    cap: list[str] = []

    handled = handle_critic_verdict("n:c2", _fail_result(), g, recovered, cap)

    assert handled is True
    assert cap == ["n:t"]
    assert [a[1] for a in g._added] == [], "replacement must not earn a fresh retry"


def test_critic_pass_returns_false_no_splice() -> None:
    g = _StubGraph()
    _seed_critic_branch(g, auto_inserted=True)
    recovered: dict[str, bool] = {}
    cap: list[str] = []
    pass_result = AgentResult(success=True, agent_name="critic",
                              output={"verdict": "pass", "rationale": "ok"})
    handled = handle_critic_verdict("n:c", pass_result, g, recovered, cap)
    assert handled is False
    assert g._added == []
    assert cap == []
