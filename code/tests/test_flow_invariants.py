"""Regression tests for graph wiring and async sandbox execution."""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flow import Graph
from schemas import AgentResult, NodeSpec
from skills import (
    Skill,
    SkillRegistry,
    _critic_word_count_evidence,
    _output_contract_error,
    run_skill,
)


def _node_with_label(graph: Graph, label: str) -> str:
    return next(
        nid for nid, data in graph.g.nodes(data=True)
        if data.get("metadata", {}).get("label") == label
    )


def _planner_result(*specs: NodeSpec) -> AgentResult:
    return AgentResult(
        success=True,
        agent_name="planner",
        output={"rationale": "test"},
        successors=list(specs),
    )


def test_planner_critic_gates_formatter() -> None:
    graph = Graph()
    planner = graph.add_node("planner", ["USER_QUERY"])
    graph.mark(planner, "complete")
    registry = SkillRegistry()

    graph.extend_from(
        planner,
        _planner_result(
            NodeSpec(
                skill="summariser",
                inputs=["USER_QUERY"],
                metadata={"label": "draft"},
            ),
            NodeSpec(
                skill="critic",
                inputs=["USER_QUERY", "n:draft"],
                metadata={"label": "check"},
            ),
            # Reproduce the bad live Planner shape: the formatter names the
            # draft but accidentally omits the Critic.
            NodeSpec(
                skill="formatter",
                inputs=["USER_QUERY", "n:draft"],
                metadata={"label": "out"},
            ),
        ),
        registry=registry,
    )

    critic = _node_with_label(graph, "check")
    formatter = _node_with_label(graph, "out")
    assert graph.g.has_edge(critic, formatter)
    assert critic in graph.g.nodes[formatter]["inputs"]


def test_recovery_planner_propagates_stable_lineage() -> None:
    graph = Graph()
    planner = graph.add_node(
        "planner",
        ["USER_QUERY"],
        metadata={
            "recovery_root": "n:original",
            "recovery_attempt": 1,
            "recovers": "n:failed",
        },
    )
    graph.mark(planner, "complete")

    added = graph.extend_from(
        planner,
        _planner_result(
            NodeSpec(
                skill="summariser",
                inputs=["USER_QUERY"],
                metadata={"label": "replacement"},
            ),
            NodeSpec(
                skill="critic",
                inputs=["USER_QUERY", "n:replacement"],
                metadata={"label": "check"},
            ),
        ),
        registry=SkillRegistry(),
    )

    assert added
    for nid in added:
        metadata = graph.g.nodes[nid]["metadata"]
        assert metadata["recovery_root"] == "n:original"
        assert metadata["recovery_attempt"] == 1


def test_explicit_sandbox_successor_is_not_duplicated() -> None:
    graph = Graph()
    planner = graph.add_node("planner", ["USER_QUERY"])
    graph.mark(planner, "complete")
    registry = SkillRegistry()

    graph.extend_from(
        planner,
        _planner_result(
            NodeSpec(skill="coder", inputs=[], metadata={"label": "job"}),
            NodeSpec(
                skill="sandbox_executor",
                inputs=["n:job"],
                metadata={"label": "job_exec"},
            ),
            NodeSpec(
                skill="formatter",
                inputs=["USER_QUERY", "n:job_exec"],
                metadata={"label": "out"},
            ),
        ),
        registry=registry,
    )
    coder = _node_with_label(graph, "job")

    graph.extend_from(
        coder,
        AgentResult(
            success=True,
            agent_name="coder",
            output={"code": "print('ok')"},
        ),
        registry=registry,
    )

    sandboxes = [
        nid for nid, data in graph.g.nodes(data=True)
        if data["skill"] == "sandbox_executor"
    ]
    assert len(sandboxes) == 1


def test_automatic_sandbox_rewires_downstream_consumer() -> None:
    graph = Graph()
    planner = graph.add_node("planner", ["USER_QUERY"])
    graph.mark(planner, "complete")
    registry = SkillRegistry()

    graph.extend_from(
        planner,
        _planner_result(
            NodeSpec(skill="coder", inputs=[], metadata={"label": "job"}),
            NodeSpec(
                skill="formatter",
                inputs=["USER_QUERY", "n:job"],
                metadata={"label": "out"},
            ),
        ),
        registry=registry,
    )
    coder = _node_with_label(graph, "job")
    formatter = _node_with_label(graph, "out")

    graph.extend_from(
        coder,
        AgentResult(
            success=True,
            agent_name="coder",
            output={"code": "print('ok')"},
        ),
        registry=registry,
    )

    sandbox = next(
        nid for nid, data in graph.g.nodes(data=True)
        if data["skill"] == "sandbox_executor"
    )
    assert graph.g.has_edge(coder, sandbox)
    assert graph.g.has_edge(sandbox, formatter)
    assert not graph.g.has_edge(coder, formatter)
    assert sandbox in graph.g.nodes[formatter]["inputs"]
    assert coder not in graph.g.nodes[formatter]["inputs"]


def test_control_flow_skill_outputs_require_load_bearing_fields() -> None:
    assert _output_contract_error("formatter", {}, []) is not None
    assert _output_contract_error(
        "formatter", {"final_answer": "done"}, [],
    ) is None
    assert _output_contract_error(
        "critic", {"rationale": "missing verdict"}, [],
    ) is not None
    assert _output_contract_error(
        "critic", {"verdict": "pass"}, [],
    ) is None
    assert _output_contract_error(
        "coder", {"rationale": "missing code"}, [],
    ) is not None


def test_critic_receives_deterministic_word_count_evidence() -> None:
    evidence = _critic_word_count_evidence(
        "Return exactly 3 whitespace-separated words.",
        [{
            "kind": "upstream",
            "output": {"summary": "one two three four"},
        }],
    )
    assert evidence == {
        "required_count": 3,
        "actual_count": 4,
        "tokens": ["one", "two", "three", "four"],
        "passes": False,
        "draft": "one two three four",
    }


@pytest.mark.asyncio
async def test_recovery_candidate_and_passed_draft_are_mechanically_preserved(
    monkeypatch,
) -> None:
    import skills

    def fake_chat(self, **kwargs):
        agent = kwargs["agent"]
        if agent == "summariser":
            text = '{"summary":"wrong draft","preserved_facts":[]}'
        else:
            text = '{"final_answer":"formatter changed it"}'
        return {"text": text, "provider": "test"}

    monkeypatch.setattr(skills.LLM, "chat", fake_chat)
    candidate = "one two three"
    summariser_nodes = {
        "n:s": {
            "inputs": ["USER_QUERY"],
            "metadata": {"repair_candidate": candidate},
        },
    }
    summary_result, _ = await run_skill(
        Skill("summariser", {"prompt": "prompts/summariser.md"}),
        "n:s",
        summariser_nodes,
        "sid",
        "Return exactly 3 whitespace-separated words.",
        None,
    )
    assert summary_result.output["summary"] == candidate

    formatter_nodes = {
        "n:s": {"result": summary_result, "skill": "summariser"},
        "n:c": {
            "result": AgentResult(
                success=True,
                agent_name="critic",
                output={"verdict": "pass", "rationale": "all checks pass"},
            ),
            "skill": "critic",
        },
        "n:f": {
            "inputs": ["USER_QUERY", "n:s", "n:c"],
            "metadata": {},
        },
    }
    formatter_result, _ = await run_skill(
        Skill("formatter", {"prompt": "prompts/formatter.md"}),
        "n:f",
        formatter_nodes,
        "sid",
        "Return exactly 3 whitespace-separated words.",
        None,
    )
    assert formatter_result.output["final_answer"] == candidate


@pytest.mark.asyncio
async def test_sandbox_executors_do_not_block_each_other(monkeypatch) -> None:
    import sandbox

    barrier = threading.Barrier(2, timeout=2)

    def fake_run_python(code: str) -> dict:
        barrier.wait()
        return {
            "exit_code": 0,
            "stdout": code,
            "stdout_truncated": False,
            "stderr": "",
            "stderr_truncated": False,
            "files_written": [],
            "timed_out": False,
            "cwd": "/tmp/test",
        }

    monkeypatch.setattr(sandbox, "run_python", fake_run_python)
    skill = Skill("sandbox_executor", {
        "prompt": "prompts/sandbox_executor.md",
    })
    graph_nodes = {
        "n:a": {
            "result": AgentResult(
                success=True,
                agent_name="coder",
                output={"code": "alpha"},
            ),
        },
        "n:b": {
            "result": AgentResult(
                success=True,
                agent_name="coder",
                output={"code": "beta"},
            ),
        },
        "n:x": {"inputs": ["n:a"], "metadata": {}},
        "n:y": {"inputs": ["n:b"], "metadata": {}},
    }

    first, second = await asyncio.gather(
        run_skill(skill, "n:x", graph_nodes, "sid", "query", None),
        run_skill(skill, "n:y", graph_nodes, "sid", "query", None),
    )
    assert first[0].success is True
    assert second[0].success is True
