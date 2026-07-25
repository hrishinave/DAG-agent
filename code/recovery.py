"""Failure classification and recovery decisions for the orchestrator.

Two surfaces:

  - `classify_failure(error_text)` buckets a failure into one of
    {transient, validation_error, upstream_failure} so the orchestrator
    can tell apart a gateway 503 from a malformed plan from a genuine
    upstream miss (NOTES_RUNS round-2 review P0 #3).

  - `plan_recovery(...)` is the predicate the Executor consults to
    decide WHAT to do with a failure: "skip", "replan", or "critic_fail".
    Concentrating the if/elif tree here keeps `flow.Executor.run`
    focused on graph mechanics and lets the recovery policy be unit-
    tested in isolation.

The orchestrator imports `plan_recovery` and acts on the returned
`RecoveryDecision` — it does not branch on classifier output itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

RecoveryReason = Literal["transient", "validation_error", "upstream_failure"]
RecoveryAction = Literal["skip", "replan", "critic_fail"]

_REMOVABLE_FILLER_WORDS = (
    "efficient", "efficiently", "effective", "effectively", "clearly",
    "directly", "successfully", "also", "very", "really", "overall",
)


def _word_count_repair_candidate(target_output: object, rationale: str) -> str | None:
    """Build a conservative correction for a one-word surplus.

    This is intentionally narrow: it only removes a known filler word when
    the Critic states the required count and the rejected summary is exactly
    one token over. Semantic rewrites remain the Summariser's job.
    """
    if not isinstance(target_output, dict):
        return None
    summary = target_output.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    required_match = re.search(r"\bnot\s+(\d+)\b", rationale, re.IGNORECASE)
    if not required_match:
        required_match = re.search(
            r"\bexactly\s+(\d+)\s+whitespace", rationale, re.IGNORECASE,
        )
    if not required_match:
        return None
    required = int(required_match.group(1))
    tokens = summary.split()
    if len(tokens) != required + 1:
        return None
    for index, token in enumerate(tokens):
        bare = token.strip(".,;:!?()[]{}\"'").lower()
        if bare in _REMOVABLE_FILLER_WORDS:
            return " ".join(tokens[:index] + tokens[index + 1:])
    return None


def classify_failure(error_text: str) -> RecoveryReason:
    e = (error_text or "").lower()
    if not e:
        return "upstream_failure"
    if "malformed" in e or "validationerror" in e or "validation error" in e:
        return "validation_error"
    transient_markers = (
        "503", "502", "504",
        "timeout", "timed out",
        "connection", "connectionerror", "httpstatuserror",
        "service unavailable", "bad gateway", "gateway timeout",
    )
    if any(m in e for m in transient_markers):
        return "transient"
    return "upstream_failure"


@dataclass(frozen=True)
class RecoveryDecision:
    action: RecoveryAction
    reason: RecoveryReason
    note: str
    failure_report: str | None = None  # populated when action == "replan"


def plan_recovery(
    *,
    failed_skill: str,
    error_text: str,
    failed_node_id: str,
) -> RecoveryDecision:
    """Decide what to do with a node failure that is NOT a critic-verdict
    failure. The critic-fail path is handled separately in the Executor
    because it needs access to the critic node's metadata (target, child)
    and a per-target cap that is run-scoped state — this function is the
    purely-local predicate.

    Decision table (all coverage):
      reason=transient                          → skip (gateway already retried)
      reason=validation_error                   → skip (prompt bug, not runtime)
      reason=upstream_failure, failed=planner   → skip (would loop on Planner errors)
      reason=upstream_failure, failed=other     → replan
    """
    reason = classify_failure(error_text)
    if reason == "transient":
        return RecoveryDecision(
            action="skip", reason=reason,
            note="transient gateway error; gateway retry exhausted, not re-planning",
        )
    if reason == "validation_error":
        return RecoveryDecision(
            action="skip", reason=reason,
            note="validation error (malformed NodeSpec); fix the prompt, not the run",
        )
    if failed_skill == "planner":
        return RecoveryDecision(
            action="skip", reason=reason,
            note="planner-itself failure; not re-planning a planner",
        )
    fr = (f"node={failed_node_id} skill={failed_skill} reason={reason} "
          f"error={error_text}")
    return RecoveryDecision(
        action="replan", reason=reason,
        note="upstream failure; queueing planner recovery",
        failure_report=fr,
    )


def handle_critic_verdict(nid: str, result, graph, recovered_branches: dict,
                          cap_hit: list) -> bool:
    """Critic-fail policy (P1 #5). Returns True when the caller should skip
    the normal `extend_from` (because the Critic emitted `fail` and we
    handled it by splicing a recovery Planner). False on `pass`.

    Two shapes of Critic appear in S8: auto-inserted Critics (Graph.extend_from
    inserts one whenever a `critic:true` skill has outgoing edges) which
    carry `target` + `child` in metadata, and Planner-emitted Critics
    which do not — for the latter we derive both from graph structure.
    """
    if (result.output or {}).get("verdict", "pass") != "fail":
        return False
    md = graph.g.nodes[nid].get("metadata") or {}
    target_nid = md.get("target")
    child_nid = md.get("child")
    if not target_nid:
        for inp in graph.g.nodes[nid]["inputs"]:
            if inp.startswith("n:") and inp in graph.g.nodes:
                target_nid = inp; break
    target_md = (
        graph.g.nodes[target_nid].get("metadata") or {}
        if target_nid and target_nid in graph.g.nodes
        else {}
    )
    # A recovery Planner creates a replacement writer with a new node id.
    # Keying the retry cap to that new id gives every replacement a fresh
    # retry and creates an unbounded writer -> critic -> planner loop. Keep
    # the original failed writer as the stable branch identity instead.
    recovery_root = target_md.get("recovery_root") or target_nid
    recovery_attempt = target_md.get("recovery_attempt", 0)
    try:
        recovery_attempt = int(recovery_attempt)
    except (TypeError, ValueError):
        recovery_attempt = 0
    succs = list(graph.g.successors(nid))
    child_nids = [
        child for child in ([child_nid] if child_nid else []) + succs
        if child and child in graph.g.nodes
    ]
    child_nids = list(dict.fromkeys(child_nids))
    if not child_nid and child_nids:
        child_nid = child_nids[0]
    for child in child_nids:
        graph.mark(child, "skipped")
    already_recovered = (
        recovery_attempt >= 1
        or (recovery_root and recovered_branches.get(recovery_root))
    )
    if target_nid and recovery_root and not already_recovered:
        recovered_branches[recovery_root] = True
        rationale = (result.output or {}).get("rationale", "(no rationale)")
        target_result = graph.g.nodes[target_nid].get("result")
        target_output = getattr(target_result, "output", None)
        repair_candidate = _word_count_repair_candidate(target_output, rationale)
        actual_count = None
        if isinstance(target_output, dict):
            summary = target_output.get("summary")
            if isinstance(summary, str):
                actual_count = len(summary.split())
        fr = (
            f"critic failed target={target_nid} recovery_root={recovery_root} "
            f"child={child_nid} rationale={rationale}; "
            f"rejected_output={target_output!r}; "
            f"deterministic_actual_whitespace_word_count={actual_count}; "
            f"mechanically_valid_repair_candidate={repair_candidate!r}. "
            f"Create one corrected replacement "
            f"branch that directly fixes the stated defect."
        )
        recovery_metadata = {
            "failure_report": fr,
            "recovers": target_nid,
            "recovery_root": recovery_root,
            "recovery_attempt": 1,
            "recovery_reason": "critic_fail",
        }
        if repair_candidate:
            recovery_metadata["repair_candidate"] = repair_candidate
        rec_nid = graph.add_node("planner", inputs=["USER_QUERY"],
                                 metadata=recovery_metadata)
        print(f"  ↪ critic-fail recovery: planner node {rec_nid} for "
              f"{target_nid} (root {recovery_root})")
    elif recovery_root:
        cap_hit.append(recovery_root)
        print(f"  ↪ critic-fail on {target_nid} (root {recovery_root}) "
              f"already recovered once; "
              f"CAP HIT — branch skipped, final will reflect missing data")
    return True
