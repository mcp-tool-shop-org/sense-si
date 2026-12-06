"""CI-safe gate — every registered MCP tool declares all four behaviour hints.

No model, no GPU: this only lists the tools and inspects what ``tools/list``
puts on the wire.

The MCP ``tools/list`` response serialises each tool through
``Tool.to_mcp_tool().model_dump(by_alias=True)``, so the four annotation hints
appear in their protocol (camelCase) spelling: ``readOnlyHint``,
``destructiveHint``, ``idempotentHint``, ``openWorldHint``. These tests assert
that representation directly, so a tool registered without explicit hints — or
one that drops a hint when the library default would otherwise hide the gap —
fails here rather than shipping a half-annotated surface.

Coverage is anchored to ``EXPECTED_TOOL_NAMES`` (the canonical shipped set), so
"100% of registered tools" cannot quietly shrink to "the tools this test
happened to enumerate": a new tool is checked the moment it registers.
"""

from __future__ import annotations

import asyncio

import pytest

from ai_eyes_mcp import EXPECTED_TOOL_NAMES
from ai_eyes_mcp.server import mcp

# The four boolean hints MCP defines, in their on-the-wire (camelCase) spelling.
REQUIRED_HINTS = (
    "readOnlyHint",
    "destructiveHint",
    "idempotentHint",
    "openWorldHint",
)

# The behaviour-audited profile every ai-eyes tool must declare. Each handler is
# a pure read-only measurement: it opens image files and runs a SigLIP2 forward
# pass, with no subprocess, no filesystem write/delete, and no caller-state
# mutation (the embedding cache is memory-only; eyes_status does not even load
# the model). Inference runs against a SHA-pinned local model, so it is
# deterministic (idempotent) and closed-world. If a tool that genuinely writes
# or mutates state is ever added, update this mapping DELIBERATELY — do not
# relax the test to make a mislabelled tool pass.
EXPECTED_PROFILE = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}


def _wire_tools() -> dict[str, dict]:
    """Return {tool_name: annotations-dict} exactly as ``tools/list`` emits it.

    Mirrors the MCP serialisation path (``to_mcp_tool`` → ``model_dump`` with
    aliases) so the assertions read the camelCase hints a client actually
    receives, not the internal snake_case model fields.
    """
    tools = asyncio.run(mcp._list_tools())
    wire: dict[str, dict] = {}
    for tool in tools:
        dumped = tool.to_mcp_tool().model_dump(by_alias=True)
        wire[tool.name] = dumped.get("annotations")
    return wire


def test_tools_list_covers_exactly_the_shipped_set():
    """The hint gate must run over the full shipped surface — no more, no less.

    If this drifts from EXPECTED_TOOL_NAMES, the per-tool assertions below are
    no longer a "100% of registered tools" guarantee.
    """
    wire = _wire_tools()
    assert set(wire) == set(EXPECTED_TOOL_NAMES), (
        f"tools/list exposed {sorted(wire)} but EXPECTED_TOOL_NAMES is "
        f"{sorted(EXPECTED_TOOL_NAMES)}"
    )


def test_every_tool_emits_all_four_explicit_boolean_hints():
    """100% of registered tools emit all four hints, each an explicit bool.

    ``annotations is None`` (no ToolAnnotations at all) and a missing or
    non-boolean hint are all failures: the four booleans must be present and
    explicit on every tool, not inherited from a spec default.
    """
    wire = _wire_tools()

    offenders: list[str] = []
    for name in sorted(wire):
        ann = wire[name]
        if not isinstance(ann, dict):
            offenders.append(f"{name}: no annotations emitted ({ann!r})")
            continue
        for hint in REQUIRED_HINTS:
            if hint not in ann:
                offenders.append(f"{name}: missing {hint}")
            elif not isinstance(ann[hint], bool):
                offenders.append(
                    f"{name}: {hint}={ann[hint]!r} is {type(ann[hint]).__name__}, not bool"
                )

    assert not offenders, "tools/list hint violations:\n  " + "\n  ".join(offenders)

    # Belt-and-braces: 100% of the shipped set was actually inspected.
    assert set(wire) == set(EXPECTED_TOOL_NAMES)


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_each_tool_declares_the_audited_read_only_profile(name):
    """Behaviour-accurate values (anti-"Caution"): every ai-eyes tool is a pure
    read-only measurement, so it declares readOnlyHint=True, destructiveHint=
    False, idempotentHint=True, openWorldHint=False — the exact profile the
    behaviour audit produced. A handler that starts a subprocess or writes state
    must flip readOnlyHint here deliberately; it must never keep True while
    doing so."""
    ann = _wire_tools()[name]
    assert isinstance(ann, dict), f"{name} emitted no annotations"
    actual = {h: ann.get(h) for h in REQUIRED_HINTS}
    assert actual == EXPECTED_PROFILE, (
        f"{name} hint profile {actual} != audited {EXPECTED_PROFILE}"
    )


def test_read_only_is_never_also_destructive():
    """General invariant that survives new tools: a tool cannot be read-only and
    destructive at once. Guards against a copy-paste that sets readOnlyHint=True
    on a mutating tool while leaving destructiveHint=True."""
    wire = _wire_tools()
    contradictions = [
        name
        for name, ann in wire.items()
        if isinstance(ann, dict) and ann.get("readOnlyHint") and ann.get("destructiveHint")
    ]
    assert not contradictions, (
        f"tools claim readOnlyHint=True and destructiveHint=True: {contradictions}"
    )
