"""Rendering of diffs and budget reports for terminals, Markdown, and PRs.

Output shapes:

* :func:`render_terminal` -- a colored :mod:`rich` table for interactive use.
* :func:`render_markdown` -- a full Markdown report for artifacts/PRs.
* :func:`render_pr_comment` -- a compact, collapsible Markdown summary suited to
  a PR comment body.
* :func:`render_budget_markdown` / :func:`render_budget_json` -- the CI gate's
  pass/violations verdict for humans and machines respectively.
* :func:`render_junit` -- a JUnit XML test report for Jenkins/GitLab ingestion.

All renderers are deterministic (stable id/query ordering) and read-only over
the diff, so the same diff always produces the same text.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence

from rich.console import Console
from rich.table import Table
from rich.text import Text

from retrieval_diff.budget import BudgetReport, BudgetViolation, ViolationKind
from retrieval_diff.types import (
    AxisAttribution,
    ChangeKind,
    Confidence,
    QueryDiff,
    QueryResult,
    Snapshot,
    SnapshotDiff,
)

#: Glyphs used to summarize a chunk's change set in compact views.
_KIND_GLYPH = {
    ChangeKind.ADDED: "+",
    ChangeKind.REMOVED: "-",
    ChangeKind.REORDERED: "~",
    ChangeKind.SCORE_CHANGED: "$",
    ChangeKind.UNCHANGED: "=",
}

_KIND_STYLE = {
    ChangeKind.ADDED: "green",
    ChangeKind.REMOVED: "red",
    ChangeKind.REORDERED: "yellow",
    ChangeKind.SCORE_CHANGED: "cyan",
    ChangeKind.UNCHANGED: "dim",
}

#: Terminal styles keyed by attribution confidence verdict.
_CONFIDENCE_STYLE: dict[Confidence, str] = {
    "confirmed": "green",
    "ambiguous": "yellow",
    "not_attributable": "dim",
}

#: Placeholder shown where an attribution has no single responsible axis.
_NO_AXIS = "·"


def _kinds_label(kinds: set[ChangeKind]) -> str:
    """Return a stable comma-joined label for a chunk's change set."""
    return ",".join(sorted(k.value for k in kinds))


def _kinds_glyphs(kinds: set[ChangeKind]) -> str:
    """Return a stable glyph string for a chunk's change set."""
    ordered = sorted(kinds, key=lambda k: k.value)
    return "".join(_KIND_GLYPH[k] for k in ordered)


def _primary_kind(kinds: set[ChangeKind]) -> ChangeKind:
    """Return the most salient kind for styling purposes."""
    for kind in (
        ChangeKind.REMOVED,
        ChangeKind.ADDED,
        ChangeKind.REORDERED,
        ChangeKind.SCORE_CHANGED,
        ChangeKind.UNCHANGED,
    ):
        if kind in kinds:
            return kind
    return ChangeKind.UNCHANGED  # pragma: no cover - kinds is never empty


def _fmt_delta_int(value: int | None) -> str:
    """Format a signed integer rank delta (``+2``/``-1``/``·``)."""
    if value is None:
        return "·"
    return f"{value:+d}"


def _fmt_delta_float(value: float | None) -> str:
    """Format a signed float score delta with fixed precision."""
    if value is None:
        return "·"
    return f"{value:+.4f}"


def _query_table(query: str, qd: QueryDiff) -> Table:
    """Build a rich table for a single query's diff."""
    table = Table(title=f"query: {query!r}  (churn={qd.churn:.3f})", show_lines=False)
    table.add_column("chunk", overflow="fold")
    table.add_column("change")
    table.add_column("Δrank", justify="right")
    table.add_column("Δscore", justify="right")
    if not qd.kinds:
        table.add_row("", "no changes", "", "")
        return table
    for cid in sorted(qd.kinds):
        kinds = qd.kinds[cid]
        style = _KIND_STYLE[_primary_kind(kinds)]
        table.add_row(
            cid,
            f"[{style}]{_kinds_label(kinds)}[/{style}]",
            _fmt_delta_int(qd.rank_delta.get(cid)),
            _fmt_delta_float(qd.score_delta.get(cid)),
        )
    return table


def render_terminal(diff: SnapshotDiff, *, console: Console | None = None) -> str:
    """Render the diff as colored tables and return the captured text.

    Args:
        diff: The diff to render.
        console: Optional console; a string-capturing console is used by default
            so callers can both print and test the output.

    Returns:
        The rendered text (ANSI stripped when captured to a string buffer).
    """
    buffer = io.StringIO()
    con = console or Console(file=buffer, force_terminal=False, width=100)
    con.print(_header_text(diff))
    if not diff.query_set_delta.is_empty():
        con.print(_query_set_text(diff))
    for query in sorted(diff.per_query):
        con.print(_query_table(query, diff.per_query[query]))
    if diff.summary.golden_movements:
        con.print(_golden_text(diff))
    return buffer.getvalue()


def _header_text(diff: SnapshotDiff) -> str:
    """Return the one-line diff header (counts + churn + axes)."""
    counts = diff.summary.kind_counts
    parts = [f"{kind.value}={counts.get(kind, 0)}" for kind in ChangeKind]
    axes = ", ".join(diff.fingerprint_delta) if diff.fingerprint_delta else "none"
    return (
        f"retrieval-diff: {', '.join(parts)} | "
        f"mean_churn={diff.summary.mean_churn:.3f} "
        f"max_churn={diff.summary.max_churn:.3f} | changed axes: {axes}"
    )


def _query_set_text(diff: SnapshotDiff) -> str:
    """Return a textual note on query-set changes."""
    delta = diff.query_set_delta
    return (
        "query-set changed -> added: "
        f"{delta.added_queries or '[]'}, removed: {delta.removed_queries or '[]'}"
    )


def _golden_text(diff: SnapshotDiff) -> str:
    """Return a textual summary of golden movements."""
    lines = ["golden movements:"]
    for move in diff.summary.golden_movements:
        if move.removed:
            lines.append(f"  - {move.query!r}/{move.golden_id!r}: REMOVED (was {move.old_rank})")
        else:
            lines.append(
                f"  - {move.query!r}/{move.golden_id!r}: "
                f"{move.old_rank} -> {move.new_rank} ({_fmt_delta_int(move.rank_delta)})"
            )
    return "\n".join(lines)


def render_markdown(diff: SnapshotDiff) -> str:
    """Render the diff as a full Markdown report.

    Returns:
        A Markdown document with a summary, optional query-set/golden sections,
        and one table per query in the intersection.
    """
    lines: list[str] = ["# retrieval-diff report", ""]
    counts = diff.summary.kind_counts
    lines.append("## Summary")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for kind in ChangeKind:
        lines.append(f"| {kind.value} | {counts.get(kind, 0)} |")
    lines.append(f"| mean churn | {diff.summary.mean_churn:.4f} |")
    lines.append(f"| max churn | {diff.summary.max_churn:.4f} |")
    axes = ", ".join(diff.fingerprint_delta) if diff.fingerprint_delta else "none"
    lines.append(f"| changed axes | {axes} |")
    lines.append("")

    if not diff.query_set_delta.is_empty():
        lines.append("## Query-set changes")
        lines.append("")
        lines.append(f"- added queries: {diff.query_set_delta.added_queries or '[]'}")
        lines.append(f"- removed queries: {diff.query_set_delta.removed_queries or '[]'}")
        lines.append("")

    if diff.summary.golden_movements:
        lines.append("## Golden movements")
        lines.append("")
        lines.append("| query | golden | old rank | new rank | Δrank | removed |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for move in diff.summary.golden_movements:
            lines.append(
                f"| {move.query} | {move.golden_id} | {move.old_rank} | "
                f"{move.new_rank} | {_fmt_delta_int(move.rank_delta)} | "
                f"{'yes' if move.removed else 'no'} |"
            )
        lines.append("")

    lines.append("## Per-query diff")
    lines.append("")
    for query in sorted(diff.per_query):
        qd = diff.per_query[query]
        lines.append(f"### `{query}` (churn = {qd.churn:.4f})")
        lines.append("")
        if not qd.kinds:
            lines.append("No changes.")
            lines.append("")
            continue
        lines.append("| chunk | change | Δrank | Δscore |")
        lines.append("| --- | --- | --- | --- |")
        for cid in sorted(qd.kinds):
            lines.append(
                f"| {cid} | {_kinds_label(qd.kinds[cid])} | "
                f"{_fmt_delta_int(qd.rank_delta.get(cid))} | "
                f"{_fmt_delta_float(qd.score_delta.get(cid))} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_pr_comment(diff: SnapshotDiff, *, budget_report: BudgetReport | None = None) -> str:
    """Render a compact, collapsible Markdown summary for a PR comment.

    Args:
        diff: The diff to summarize.
        budget_report: Optional budget result; its pass/fail status leads the
            comment so reviewers see the verdict immediately.

    Returns:
        A short Markdown string with a per-query glyph summary in a collapsible
        ``<details>`` block.
    """
    status = ""
    if budget_report is not None:
        status = (
            "✅ retrieval budget OK"
            if budget_report.passed
            else f"❌ retrieval budget FAILED ({len(budget_report.violations)} violation(s))"
        )
    header = "### retrieval-diff"
    summary = (
        f"mean churn `{diff.summary.mean_churn:.3f}`, "
        f"max churn `{diff.summary.max_churn:.3f}`, "
        f"changed axes: {', '.join(diff.fingerprint_delta) or 'none'}"
    )

    lines: list[str] = [header, ""]
    if status:
        lines.append(f"**{status}**")
        lines.append("")
    lines.append(summary)
    lines.append("")

    if budget_report is not None and not budget_report.passed:
        lines.append("**Violations:**")
        for violation in budget_report.violations:
            lines.append(f"- {violation.message}")
        lines.append("")

    lines.append("<details><summary>per-query changes</summary>")
    lines.append("")
    lines.append("| query | churn | changes |")
    lines.append("| --- | --- | --- |")
    for query in sorted(diff.per_query):
        qd = diff.per_query[query]
        glyphs = " ".join(
            f"{cid}{_kinds_glyphs(qd.kinds[cid])}"
            for cid in sorted(qd.kinds)
            if qd.kinds[cid] != {ChangeKind.UNCHANGED}
        )
        lines.append(f"| `{query}` | {qd.churn:.3f} | {glyphs or '(no changes)'} |")
    lines.append("")
    lines.append("</details>")
    return "\n".join(lines).rstrip() + "\n"


def _budget_report_payload(report: BudgetReport) -> dict[str, object]:
    """Return a JSON-ready mapping of a budget report's verdict and violations."""
    return {
        "passed": report.passed,
        "violations": [
            {
                "kind": violation.kind.value,
                "query": violation.query,
                "chunk_id": violation.chunk_id,
                "message": violation.message,
            }
            for violation in report.violations
        ],
    }


def render_budget_json(report: BudgetReport) -> str:
    """Render a budget report as stable JSON for CI consumers.

    Args:
        report: The evaluated budget verdict.

    Returns:
        A JSON object with ``passed`` and a ``violations`` array; each violation
        carries its ``kind``/``query``/``chunk_id``/``message`` so a gate consumer
        can act on the result without scraping the terminal table.
    """
    return json.dumps(_budget_report_payload(report), sort_keys=True, indent=2, ensure_ascii=False)


def render_budget_markdown(report: BudgetReport) -> str:
    """Render a budget report as a Markdown status line plus a violations table.

    Args:
        report: The evaluated budget verdict.

    Returns:
        A Markdown fragment leading with the pass/fail status and, when it failed,
        one table row per violation (kind, query, chunk, message).
    """
    status = "PASSED" if report.passed else f"FAILED ({len(report.violations)} violation(s))"
    lines: list[str] = ["## Retrieval budget", "", f"**Status:** {status}", ""]
    if not report.violations:
        lines.append("_no violations_")
        return "\n".join(lines).rstrip() + "\n"
    lines.append("| kind | query | chunk | message |")
    lines.append("| --- | --- | --- | --- |")
    for violation in report.violations:
        lines.append(
            f"| {violation.kind.value} | {violation.query or ''} | "
            f"{violation.chunk_id or ''} | {violation.message} |"
        )
    return "\n".join(lines).rstrip() + "\n"


#: Violation kinds that concern a declared golden chunk (attached to a ``golden``
#: testcase in the JUnit report rather than a bare query testcase).
_GOLDEN_VIOLATION_KINDS = frozenset(
    {
        ViolationKind.REMOVED_GOLDEN,
        ViolationKind.GOLDEN_RANK_DROP,
        ViolationKind.GOLDEN_NEVER_RETRIEVED,
        ViolationKind.GOLDEN_DISPLACED_PAST_K,
    }
)


def _violation_testcase(violation: BudgetViolation) -> tuple[str, str]:
    """Return the ``(classname, name)`` of the JUnit testcase a violation maps to."""
    if (
        violation.kind in _GOLDEN_VIOLATION_KINDS
        and violation.query is not None
        and violation.chunk_id is not None
    ):
        return "golden", f"{violation.query}/{violation.chunk_id}"
    if violation.query is not None:
        return "query", violation.query
    return "budget", violation.kind.value


def render_junit(diff: SnapshotDiff, budget_report: BudgetReport) -> str:
    """Render the gate result as a JUnit XML test report.

    One ``<testcase>`` is emitted per diffed query and per declared golden
    movement (so unaffected queries/goldens appear as passing cases), and one
    ``<failure>`` per :class:`~retrieval_diff.budget.BudgetViolation`, attached to
    the query or golden it concerns. A violation that names no query (e.g. a
    query-set change) lands on a synthetic ``budget`` testcase so no failure is
    ever dropped.

    Args:
        diff: The old-vs-new snapshot diff (supplies the passing testcases).
        budget_report: The evaluated budget whose violations become failures.

    Returns:
        A pretty-printed JUnit XML document (a ``<testsuites>`` root wrapping a
        single ``<testsuite>``) suitable for Jenkins/GitLab test-report ingestion.
    """
    failures_by_case: dict[tuple[str, str], list[BudgetViolation]] = {}
    for query in sorted(diff.per_query):
        failures_by_case.setdefault(("query", query), [])
    for move in diff.summary.golden_movements:
        failures_by_case.setdefault(("golden", f"{move.query}/{move.golden_id}"), [])
    for violation in budget_report.violations:
        failures_by_case.setdefault(_violation_testcase(violation), []).append(violation)

    total_failures = sum(len(violations) for violations in failures_by_case.values())
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        name="retrieval-diff",
        tests=str(len(failures_by_case)),
        failures=str(total_failures),
    )
    for key in sorted(failures_by_case):
        classname, name = key
        case = ET.SubElement(suite, "testcase", classname=classname, name=name)
        for violation in failures_by_case[key]:
            failure = ET.SubElement(
                case, "failure", type=violation.kind.value, message=violation.message
            )
            failure.text = violation.message
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="utf-8"?>\n{body}\n'


def _evidence_text(evidence: Mapping[str, object]) -> str:
    """Return a stable, single-string rendering of an attribution's evidence.

    Keys are sorted for determinism; list/tuple values render as ``[a, b]`` and
    scalars via ``str``. The result is plain text (no ``rich`` markup), so it is
    safe to place verbatim in a :class:`~rich.text.Text` cell even though axis
    lists contain the ``[`` and ``]`` characters that markup would try to parse.
    """
    parts: list[str] = []
    for key in sorted(evidence):
        value = evidence[key]
        if isinstance(value, (list, tuple)):
            rendered = "[" + ", ".join(str(item) for item in value) + "]"
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    return "; ".join(parts)


def render_attributions_terminal(
    attributions: Sequence[AxisAttribution], *, console: Console | None = None
) -> str:
    """Render axis attributions as a colored :mod:`rich` table.

    Args:
        attributions: The per-change verdicts to render.
        console: Optional console; a string-capturing console is used by default
            so callers can both print and test the output.

    Returns:
        The rendered table text (ANSI stripped when captured to a string buffer).
    """
    buffer = io.StringIO()
    con = console or Console(file=buffer, force_terminal=False, width=120)
    table = Table(title="retrieval-diff attribution", show_lines=False)
    table.add_column("query", overflow="fold")
    table.add_column("chunk", overflow="fold")
    table.add_column("kind")
    table.add_column("axis")
    table.add_column("confidence")
    table.add_column("evidence", overflow="fold")
    for attribution in attributions:
        ref = attribution.change_ref
        # User-controlled fields are added as Text (never markup-parsed) so that
        # a query, chunk id, or bracketed evidence value can never be mistaken
        # for a rich style tag.
        table.add_row(
            Text(ref.query),
            Text(ref.chunk_id),
            Text(ref.kind.value),
            Text(attribution.axis or _NO_AXIS),
            Text(attribution.confidence, style=_CONFIDENCE_STYLE[attribution.confidence]),
            Text(_evidence_text(attribution.evidence)),
        )
    con.print(table)
    return buffer.getvalue()


def render_attributions_markdown(attributions: Sequence[AxisAttribution]) -> str:
    """Render axis attributions as a Markdown table.

    Returns:
        A Markdown document with one row per change (query, chunk, kind, axis,
        confidence, evidence), or a short note when there are no attributions.
    """
    lines: list[str] = ["# retrieval-diff attribution", ""]
    if not attributions:
        lines.append("_no attributable changes_")
        return "\n".join(lines).rstrip() + "\n"
    lines.append("| query | chunk | kind | axis | confidence | evidence |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for attribution in attributions:
        ref = attribution.change_ref
        lines.append(
            f"| {ref.query} | {ref.chunk_id} | {ref.kind.value} | "
            f"{attribution.axis or _NO_AXIS} | {attribution.confidence} | "
            f"{_evidence_text(attribution.evidence)} |"
        )
    return "\n".join(lines).rstrip() + "\n"


def _snapshot_header_text(snap: Snapshot) -> str:
    """Return the one-line lockfile header (K, label, query count, digest, axes)."""
    fp = snap.fingerprint
    axes = (
        f"embedding_model={fp.embedding_model!r}, "
        f"chunk_params={fp.chunk_params}, "
        f"index_content_hash={fp.index_content_hash!r}, "
        f"reranker={fp.reranker!r}, "
        f"alpha={fp.alpha}"
    )
    return (
        f"retrieval-lock: label={snap.created_label!r} K={snap.k} "
        f"queries={len(snap.results)} | digest={fp.digest()} | axes: {axes}"
    )


def _snapshot_query_table(query: str, qr: QueryResult) -> Table:
    """Build a rich table of a single query's rank-ordered top-K hits."""
    table = Table(title=f"query: {query!r}  (top-{len(qr.hits)})", show_lines=False)
    table.add_column("rank", justify="right")
    table.add_column("id", overflow="fold")
    table.add_column("score", justify="right")
    for hit in sorted(qr.hits, key=lambda h: h.rank):
        table.add_row(str(hit.rank), Text(hit.id), f"{hit.score:.4f}")
    return table


def _snapshot_queries(snap: Snapshot, query: str | None) -> list[str]:
    """Return the queries to render: a single filter or all, sorted."""
    return [query] if query is not None else sorted(snap.results)


def render_snapshot_terminal(
    snap: Snapshot, *, query: str | None = None, console: Console | None = None
) -> str:
    """Render a single lockfile as a header line plus per-query hit tables.

    Args:
        snap: The loaded snapshot to inspect.
        query: When given, render only this query (assumed present).
        console: Optional console; a string-capturing console is used by default.

    Returns:
        The rendered text (ANSI stripped when captured to a string buffer).
    """
    buffer = io.StringIO()
    con = console or Console(file=buffer, force_terminal=False, width=100)
    con.print(_snapshot_header_text(snap))
    for q in _snapshot_queries(snap, query):
        con.print(_snapshot_query_table(q, snap.results[q]))
    return buffer.getvalue()


def render_snapshot_markdown(snap: Snapshot, *, query: str | None = None) -> str:
    """Render a single lockfile as a Markdown header table plus per-query tables.

    Args:
        snap: The loaded snapshot to inspect.
        query: When given, render only this query (assumed present).

    Returns:
        A Markdown document with a header section and one table per query.
    """
    fp = snap.fingerprint
    lines: list[str] = ["# retrieval-lock", ""]
    lines.append("## Header")
    lines.append("")
    lines.append("| field | value |")
    lines.append("| --- | --- |")
    lines.append(f"| label | {snap.created_label} |")
    lines.append(f"| K | {snap.k} |")
    lines.append(f"| queries | {len(snap.results)} |")
    lines.append(f"| digest | {fp.digest()} |")
    lines.append(f"| embedding_model | {fp.embedding_model} |")
    lines.append(f"| chunk_params | {fp.chunk_params} |")
    lines.append(f"| index_content_hash | {fp.index_content_hash} |")
    lines.append(f"| reranker | {fp.reranker} |")
    lines.append(f"| alpha | {fp.alpha} |")
    lines.append("")
    for q in _snapshot_queries(snap, query):
        qr = snap.results[q]
        lines.append(f"### `{q}` (top-{len(qr.hits)})")
        lines.append("")
        lines.append("| rank | id | score |")
        lines.append("| --- | --- | --- |")
        for hit in sorted(qr.hits, key=lambda h: h.rank):
            lines.append(f"| {hit.rank} | {hit.id} | {hit.score:.4f} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "render_attributions_markdown",
    "render_attributions_terminal",
    "render_budget_json",
    "render_budget_markdown",
    "render_junit",
    "render_markdown",
    "render_pr_comment",
    "render_snapshot_markdown",
    "render_snapshot_terminal",
    "render_terminal",
]
