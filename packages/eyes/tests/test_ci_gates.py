"""CI-safe gates — no model, no GPU.

These tests exist so `pytest -m "not dogfood"` actually protects the
tool-registration contract and the dogfood split. They must fail on a
tree where verify.sh still asserts a five-tool set or CI still names
one test file instead of the marker selector.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# THE INDEPENDENT ANCHOR.
#
# EXPECTED_TOOL_NAMES (in __init__.py) is the canonical constant that the
# server, verify.sh, CI and the dogfood suite all import. It cannot check
# itself. SHIPPED_TOOLS and SHIPPED_TOOL_COUNT are hand-maintained HERE, on
# purpose, so that changing the shipped tool surface has to touch two sources
# deliberately instead of being added, declared and self-approved in one edit.
#
# SHIPPED_TOOL_COUNT is spelled as a literal rather than derived from
# SHIPPED_TOOLS: the count is the part that goes stale silently. It did —
# image_rank landed in v1.2.0 and three test names went on saying "seven"
# while eight tools registered, so a reader auditing whether the anchor still
# guarded the right number was told the wrong one by the anchor itself.
# ---------------------------------------------------------------------------

SHIPPED_TOOLS = {
    "image_contains",
    "image_classify",
    "image_compare",
    "image_rank",
    "image_score_batch",
    "image_verify",
    "eyes_selftest",
    "eyes_status",
}
SHIPPED_TOOL_COUNT = 8


def test_shipped_tool_count_matches_the_shipped_set():
    """The hand-maintained count must not drift from the hand-maintained set."""
    assert len(SHIPPED_TOOLS) == SHIPPED_TOOL_COUNT, (
        f"SHIPPED_TOOL_COUNT says {SHIPPED_TOOL_COUNT} but SHIPPED_TOOLS lists "
        f"{len(SHIPPED_TOOLS)}: {sorted(SHIPPED_TOOLS)}"
    )


def test_canonical_constant_matches_the_independent_anchor():
    """EXPECTED_TOOL_NAMES is checked against a set it does not derive from."""
    from ai_eyes_mcp import EXPECTED_TOOL_NAMES

    assert set(EXPECTED_TOOL_NAMES) == SHIPPED_TOOLS


def test_live_registration_matches_the_independent_anchor():
    """The server must register exactly the hand-declared tool set.

    Asserted against SHIPPED_TOOLS, not EXPECTED_TOOL_NAMES: a tool added to
    server.py and waved through by also editing the canonical constant must
    still land on a literal a human wrote in a different file.
    """
    from ai_eyes_mcp.server import mcp

    names = {t.name for t in asyncio.run(mcp._list_tools())}
    assert names == SHIPPED_TOOLS, (
        f"registered {sorted(names)} != declared {sorted(SHIPPED_TOOLS)}"
    )
    assert len(names) == SHIPPED_TOOL_COUNT, (
        f"{len(names)} tools register but SHIPPED_TOOL_COUNT says "
        f"{SHIPPED_TOOL_COUNT}"
    )


def test_verify_sh_asserts_the_shipped_tool_set():
    """verify.sh must not carry a stale inline tool set (W1-CITOOL-001).

    One source of truth: both the script and CI import EXPECTED_TOOL_NAMES
    rather than each maintaining a frozenset literal.
    """
    text = (REPO / "verify.sh").read_text(encoding="utf-8")
    assert "EXPECTED_TOOL_NAMES" in text, (
        "verify.sh must import EXPECTED_TOOL_NAMES; an inline expected = "
        "{...} drifted to five tools while seven register"
    )
    # The v1.0.0 five-tool literal must not be the assertion.
    five = (
        "{'image_contains', 'image_classify', 'image_compare', "
        "'image_score_batch', 'eyes_status'}"
    )
    assert five not in text.replace(" ", ""), (
        "verify.sh still contains the v1.0.0 five-tool expected set"
    )


def test_ci_yml_uses_canonical_tool_names():
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "EXPECTED_TOOL_NAMES" in text, (
        "ci.yml must import EXPECTED_TOOL_NAMES rather than a second hand-maintained set"
    )


def test_dev_extra_includes_hatchling():
    """W1-COORD-010: verify.sh runs `python -m build --no-isolation`, which
    needs hatchling on the import path. The documented `pip install -e ".[dev]"`
    path must provision it."""
    try:
        import tomllib
    except ImportError:  # pragma: no cover — 3.10
        import tomli as tomllib
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    dev = data["project"]["optional-dependencies"]["dev"]
    assert any(d.split(">=")[0].split("==")[0] == "hatchling" for d in dev), (
        f"dev extra must include hatchling so verify.sh --no-isolation can build; got {dev}"
    )


def test_cold_status_gate_passes_fresh_engine():
    from ai_eyes_mcp.engine import SigLIPEngine, assert_cold_status

    assert_cold_status(SigLIPEngine().status())


def test_cold_status_gate_rejects_loaded_lie():
    """W1-CITOOL-002: the gate must be able to go red if loaded lies."""
    from ai_eyes_mcp.engine import SigLIPEngine, assert_cold_status

    s = SigLIPEngine().status()
    s["loaded"] = True
    with pytest.raises(AssertionError, match="loaded"):
        assert_cold_status(s)


def test_cold_status_gate_rejects_wrong_revision():
    from ai_eyes_mcp.engine import SigLIPEngine, assert_cold_status

    s = SigLIPEngine().status()
    s["revision"] = "main"
    with pytest.raises(AssertionError, match="revision"):
        assert_cold_status(s)


def test_verify_and_ci_use_cold_status_gate():
    verify = (REPO / "verify.sh").read_text(encoding="utf-8")
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "assert_cold_status" in verify
    assert "assert_cold_status" in ci


def test_ci_and_verify_select_not_dogfood():
    """W1-CITOOL-003: both gates must use the dogfood marker, not a filename."""
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    verify = (REPO / "verify.sh").read_text(encoding="utf-8")
    selector = re.compile(r"pytest\s+-m\s+[\"']not dogfood[\"']")
    assert selector.search(ci), (
        "ci.yml must run `pytest -m \"not dogfood\"` so CI-safe tests in "
        "any file run, not only tests/test_edge_cases.py"
    )
    assert selector.search(verify), (
        "verify.sh must run `pytest -m \"not dogfood\"` so the local gate "
        "matches CI"
    )
    assert "pytest tests/test_edge_cases.py" not in ci, (
        "ci.yml still pins a single test file by name"
    )
    assert "pytest tests/test_edge_cases.py" not in verify, (
        "verify.sh still pins a single test file by name"
    )


# ---------------------------------------------------------------------------
# Version pinning — three strings that agreed only because a human said so
# ---------------------------------------------------------------------------

_README_VERSION = re.compile(r"^\*\*Version:\*\*\s*(\S+)\s*$", re.M)


def _manifest_version() -> str:
    try:
        import tomllib
    except ImportError:  # pragma: no cover — 3.10
        import tomli as tomllib
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["version"]


def test_version_agrees_across_manifest_package_and_readme():
    """pyproject, __init__, and the README version line must be one number.

    Adjacent to SHIP_GATE D ("version in manifest matches git tag"): nothing
    enforced that the three agreed — they read 1.2.0 because a human set each
    one. A release that bumps the manifest and forgets __init__ ships a package
    whose eyes_status reports a version it is not, and the README advertises a
    third. Read-only on the README; the docs freeze is about authorship.
    """
    from ai_eyes_mcp import __version__ as package_version

    manifest = _manifest_version()
    match = _README_VERSION.search((REPO / "README.md").read_text(encoding="utf-8"))
    assert match, (
        "README.md must carry a '**Version:** X.Y.Z' line for the version gate "
        "to anchor on; if the line moved, update this regex deliberately"
    )
    readme = match.group(1)

    assert manifest == package_version, (
        f"pyproject.toml version {manifest!r} != ai_eyes_mcp.__version__ "
        f"{package_version!r} — the built wheel and the running package disagree"
    )
    assert readme == package_version, (
        f"README.md states version {readme!r} but ai_eyes_mcp.__version__ is "
        f"{package_version!r} — bump both in the release commit"
    )


def test_version_is_a_release_number_not_a_placeholder():
    """W1-CITOOL-002 shape: a gate that only checks equality passes on '0.0.0'.

    Three strings can agree and still be wrong. SHIP_GATE requires v1.0.0
    minimum, so the shared value must parse as a real release triple at or
    above 1.0.0 — otherwise the agreement gate above is satisfiable by a
    placeholder in all three places.
    """
    from ai_eyes_mcp import __version__ as package_version

    parts = package_version.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts), (
        f"__version__ {package_version!r} is not a MAJOR.MINOR.PATCH triple"
    )
    assert int(parts[0]) >= 1, (
        f"__version__ {package_version!r} is pre-1.0; SHIP_GATE requires a "
        f"v1.0.0 minimum for a shipped repo"
    )


def test_active_root_ci_and_workspace_python_floors_agree():
    """Active root CI checks lockfile freshness + docs site build, and workspace
    members declare the same >=3.11 Python floor as the root manifest."""
    import tomllib

    workspace_root = REPO.parent.parent
    root_ci = (workspace_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "uv lock --check" in root_ci
    assert "uv sync --frozen" in root_ci
    assert "not dogfood" in root_ci
    assert "packages/eyes/site" in root_ci

    root_py = tomllib.loads((workspace_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
    for member in ("decisions", "ears", "eyes"):
        member_py = tomllib.loads(
            (workspace_root / "packages" / member / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["requires-python"]
        assert member_py == root_py, f"{member} requires-python {member_py!r} != root {root_py!r}"
