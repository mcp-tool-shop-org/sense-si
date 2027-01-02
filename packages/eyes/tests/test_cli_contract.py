"""Offline CLI and tools/list contracts. No model calls."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from ai_eyes_mcp import EXPECTED_TOOL_NAMES, __version__, server
from ai_eyes_mcp.__main__ import main
from ai_eyes_mcp.engine import MAX_QUERY_LENGTH

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("arg", "status", "text"), [
    ("--version", 0, f"ai-eyes {__version__}"),
    ("--help", 0, "STDIO"),
    ("--unexpected", 2, "unrecognized arguments"),
])
def test_cli_exits_before_server_import(arg, status, text, capsys):
    # -S excludes installed dependencies. A premature server import must fail.
    proc = subprocess.run(
        [sys.executable, "-S", "-m", "ai_eyes_mcp", arg],
        cwd=PACKAGE / "src", stdin=subprocess.DEVNULL, capture_output=True,
        text=True, timeout=10, check=False,
    )
    assert proc.returncode == status
    assert text in (proc.stderr if status else proc.stdout)
    assert 'ai-eyes = "ai_eyes_mcp.__main__:main"' in (PACKAGE / "pyproject.toml").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        main([arg])
    assert caught.value.code == status
    captured = capsys.readouterr()
    assert text in (captured.err if status else captured.out)


def test_published_limits():
    schemas = {
        tool.name: tool.to_mcp_tool().model_dump(by_alias=True)["inputSchema"]["properties"]
        for tool in asyncio.run(server.mcp._list_tools())
    }
    assert set(schemas) == EXPECTED_TOOL_NAMES
    assert schemas["eyes_status"] == schemas["eyes_selftest"] == {}
    for name in ("image_contains", "image_score_batch"):
        threshold = schemas[name]["threshold"]
        assert (threshold["minimum"], threshold["maximum"]) == (0, 1)
    for name, field, limit in [
        ("image_classify", "labels", 20),
        ("image_rank", "candidates", 100),
        ("image_score_batch", "image_paths", 100),
    ]:
        array = schemas[name][field]
        assert (array["minItems"], array["maxItems"]) == (1, limit)
    assert schemas["image_rank"]["k"]["minimum"] == 1
    assert schemas["image_verify"]["alternatives"]["minItems"] == 1
    for name in ("image_rank", "image_compare"):
        baselines = schemas[name]["baselines"]
        array = next(v for v in baselines.get("anyOf", [baselines]) if v.get("type") == "array")
        assert array["items"]["minItems"] == array["items"]["maxItems"] == 2
    for query in (
        schemas["image_contains"]["query"], schemas["image_score_batch"]["query"],
        schemas["image_classify"]["labels"]["items"], schemas["image_verify"]["target"],
        schemas["image_verify"]["alternatives"]["items"],
    ):
        assert query["minLength"] == 1
        assert query["maxLength"] == MAX_QUERY_LENGTH
        assert query["pattern"] == r"\S"


@pytest.mark.parametrize(("error", "code"), [
    (FileNotFoundError("missing"), "not_found"),
    (ValueError("bad query"), "invalid_input"),
    (RuntimeError("out of memory"), "out_of_memory"),
    (RuntimeError("private detail"), "scoring_failed"),
])
def test_engine_error_codes(error, code, monkeypatch):
    def fail():
        raise error

    monkeypatch.setattr(server.engine, "status", fail)
    with pytest.raises(ToolError) as caught:
        server.eyes_status()
    payload = json.loads(str(caught.value))
    assert payload["code"] == code
    assert payload["message"] and "private detail" not in payload["message"]


def test_invalid_inputs_and_load_errors():
    with pytest.raises(ToolError) as caught:
        server.image_rank("unused", [], k=1)
    assert json.loads(str(caught.value))["code"] == "invalid_input"
    failure = server._load_error(RuntimeError("private detail"))
    assert json.loads(str(failure))["code"] == "model_unavailable"
    assert "private detail" not in str(failure)


def test_guide_lists_all_tools():
    guide = (PACKAGE / "docs/tools.md").read_text(encoding="utf-8")
    for name in EXPECTED_TOOL_NAMES:
        assert f"## `{name}(" in guide
