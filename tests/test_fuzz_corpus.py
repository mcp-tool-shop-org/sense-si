"""Deterministic corpus and regression tests for fuzz/fuzz_sense_si.py.

Runs `TestOneInput` under pytest without requiring the native Linux `atheris`
wheel on Windows/macOS runners, and exercises malformed JSON/schema/type edge
cases across decisions, ai_ears, and ai_eyes_mcp.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from ai_ears.questions import load_question_result
from ai_ears.record import (
    EarsError,
    from_jam_take,
    phrase_evidence,
    review_marks,
    transcript_from_scores,
)
from ai_eyes_mcp.server import _parse_baseline_pairs
from decisions import (
    PINNED_DATE,
    PINNED_MODEL,
    DecisionRequest,
    DecisionsError,
    NoulQuestion,
    create_decisions_client,
    fit_lomo,
)
from decisions.client import FetchResponse
from decisions.kev import create_kev_client
from fuzz.fuzz_sense_si import TestOneInput

EARS_FIXTURES = Path(__file__).resolve().parent.parent / "packages" / "ears" / "tests" / "fixtures"


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"\x00\xff\xfe\xfd",
        b"null",
        b"true",
        b"false",
        b"42",
        b"NaN",
        b"Infinity",
        b"-Infinity",
        b"[]",
        b"{}",
        b'"hello"',
        b'{"model": ["unhashable"], "answers": {"q": {"noul": 0.5}}}',
        b'{"model": {"nested": 1}, "answers": {"q": {"noul": 0.5}}}',
        b'{"table": "not-a-list"}',
        b'{"table": [null, 123, {"err_ms": "abc"}, {"err_ms": NaN}, {"err_ms": true}]}',
        b'{"table": [{"id": "n0", "err_ms": 1.0}], "checks": ["bad"]}',
        b'{"table": [{"id": "n0", "err_ms": 1.0}], "checks": {"aligner_cross_check": "bad"}}',
        b'{"rows": "not-a-list"}',
        b'{"rows": [null, {"cents_median": "abc"}, {"cents_median": Infinity}]}',
        b'{"listener": {"model": "m"}, "takes": {"take-01": {"phrases": {"0": null}}}}',
        b'{"entries": {"e1": {"marks": "not-a-list"}}}',
        b'[{"t": "not-a-float"}, {"t": NaN}, {"t": 1.0, "cats": 123}]',
        b'{"schema": "ai-jam-sessions/phrase-evidence/v1", "revision": "1", "phrases": [{"index": false, "joins": 0, "switches": 0, "octave_jumps": 0, "at_joins": []}]}',
        b'{"question": "phrase_clean", "model": "m", "dated": "d", "probabilities": "bad", "uncertain": false, "band": [0.1, 0.9]}',
        b'{"question": "phrase_clean", "model": "m", "dated": "d", "probabilities": {"yes": NaN}, "uncertain": false, "band": [0.1, 0.9]}',
        b'{"question": "phrase_clean", "model": "m", "dated": "d", "probabilities": {"yes": 0.5}, "uncertain": "no", "band": [0.1, 0.9]}',
        b'{"question": "phrase_clean", "model": "m", "dated": "d", "probabilities": {"yes": 0.5}, "uncertain": false, "band": [0.1]}',
        b'[["a\\u0000b.png", "c.png"]]',
        b"x" * 70_000,
    ],
)
def test_fuzz_raw_byte_seeds(raw_bytes: bytes) -> None:
    TestOneInput(raw_bytes)


def test_fuzz_real_ears_fixtures_and_mutations() -> None:
    rng = random.Random(20261208)
    for fixture_path in sorted(EARS_FIXTURES.glob("*.json")):
        seed_bytes = fixture_path.read_bytes()
        TestOneInput(seed_bytes)

        for _ in range(30):
            buf = bytearray(seed_bytes)
            for _ in range(rng.randint(1, 5)):
                idx = rng.randrange(len(buf))
                mode = rng.randrange(3)
                if mode == 0:
                    buf[idx] = rng.randrange(256)
                elif mode == 1 and len(buf) > 1:
                    del buf[idx]
                else:
                    buf[idx:idx] = bytes([rng.randrange(256)])
            TestOneInput(bytes(buf))


def test_decisions_client_rejects_unhashable_returned_model() -> None:
    def fetch(_url: str, _init: dict) -> FetchResponse:
        raw = json.dumps({"model": ["unhashable"], "answers": {"q": {"noul": 0.5}}})
        return FetchResponse(ok=True, status=200, text=lambda: raw)

    client = create_decisions_client(api_key="sk-test", fetch_impl=fetch, retries=0, sleep=lambda _s: None)
    req = DecisionRequest(state="s", questions={"q": NoulQuestion(instructions="q?", true="y", false="n")})
    with pytest.raises(DecisionsError, match="not replayable"):
        client(req)


def test_kev_rejects_unhashable_model_and_malformed_lomo_rows() -> None:
    client = create_kev_client(fetch_impl=lambda _u, _i: (200, "{}"))
    req = DecisionRequest(
        state="s",
        questions={"q": NoulQuestion(instructions="q?", true="y", false="n")},
        model=["unhashable"],  # type: ignore[arg-type]
    )
    with pytest.raises(DecisionsError, match="refused model"):
        client(req)

    with pytest.raises(DecisionsError, match="more than one row"):
        fit_lomo("not-rows")  # type: ignore[arg-type]
    with pytest.raises(DecisionsError, match="missing mix"):
        fit_lomo([{"mix": "a"}, {"mix": "b"}])
    with pytest.raises(DecisionsError, match="finite number"):
        fit_lomo([{"mix": "a", "p": float("nan"), "y": 1}, {"mix": "b", "p": 0.5, "y": 0}])
    with pytest.raises(DecisionsError, match="integer"):
        fit_lomo([{"mix": "a", "p": 0.5, "y": True}, {"mix": "b", "p": 0.5, "y": 0}])


def test_ears_parsers_reject_malformed_structures_and_non_finite_values() -> None:
    with pytest.raises(EarsError, match="timing table must be a list"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": "bad"})
    with pytest.raises(EarsError, match="no err_ms"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": [None]})
    with pytest.raises(EarsError, match="finite number"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": [{"id": "n0", "err_ms": "nope"}]})
    with pytest.raises(EarsError, match="finite number"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": [{"id": "n0", "err_ms": math.nan}]})

    # Non-dict checks / aligner_cross_check and non-finite observations are ignored safely
    state = from_jam_take(
        take_id="t",
        phrase_id="0",
        timing={
            "table": [{"id": "n0", "err_ms": 1.0, "dip_db": math.inf}],
            "checks": ["not-a-dict"],
        },
    ).to_state()
    assert "observations" not in state["timing"][0]

    with pytest.raises(EarsError, match="pitch rows must be a list"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": []}, pitch={"rows": 123})
    with pytest.raises(EarsError, match="no cents_median"):
        from_jam_take(take_id="t", phrase_id="0", timing={"table": []}, pitch={"rows": ["bad"]})
    with pytest.raises(EarsError, match="finite number"):
        from_jam_take(
            take_id="t",
            phrase_id="0",
            timing={"table": []},
            pitch={"rows": [{"id": "p0", "cents_median": math.inf}]},
        )

    with pytest.raises(EarsError, match="must be an object"):
        transcript_from_scores([], "t", "0")  # type: ignore[arg-type]
    with pytest.raises(EarsError, match="no phrase"):
        transcript_from_scores({"listener": {}, "takes": {"t": {"phrases": {"0": "not-dict"}}}}, "t", "0")
    tr = transcript_from_scores(
        {"listener": {"model": "m"}, "takes": {"t": {"phrases": {"0": {"heard": "hi", "mean_abs_cents": math.nan}}}}},
        "t",
        "0",
    )
    assert tr.observations == ()

    with pytest.raises(EarsError, match="entry must be a list"):
        review_marks({"entries": {"e1": {"marks": "bad"}}})
    with pytest.raises(EarsError, match="cats must be a list"):
        review_marks([{"t": 1.0, "cats": 42}])
    with pytest.raises(EarsError, match="finite number"):
        review_marks([{"t": math.nan}])

    # Bool index must not match integer 0
    with pytest.raises(EarsError, match="no phrase"):
        phrase_evidence(
            {
                "schema": "ai-jam-sessions/phrase-evidence/v1",
                "revision": "1",
                "phrases": [{"index": False, "joins": 0, "switches": 0, "octave_jumps": 0, "at_joins": []}],
            },
            0,
        )


def test_load_question_result_rejects_malformed_payloads() -> None:
    valid = {
        "question": "phrase_clean",
        "model": PINNED_MODEL,
        "dated": PINNED_DATE,
        "probabilities": {"yes": 0.4},
        "uncertain": True,
        "band": [0.35, 0.65],
    }
    assert load_question_result(valid).probabilities == {"yes": 0.4}

    with pytest.raises(EarsError, match="must be an object"):
        load_question_result([])  # type: ignore[arg-type]
    with pytest.raises(EarsError, match="missing fields"):
        load_question_result({"question": "phrase_clean"})
    with pytest.raises(EarsError, match="must be a string"):
        load_question_result({**valid, "question": 123})
    with pytest.raises(EarsError, match="must be a boolean"):
        load_question_result({**valid, "uncertain": "yes"})
    with pytest.raises(EarsError, match="must be an object"):
        load_question_result({**valid, "probabilities": [0.4]})
    with pytest.raises(EarsError, match="finite number"):
        load_question_result({**valid, "probabilities": {"yes": True}})
    with pytest.raises(EarsError, match="finite number"):
        load_question_result({**valid, "probabilities": {"yes": math.nan}})
    with pytest.raises(EarsError, match="pair of numbers"):
        load_question_result({**valid, "band": [0.35]})
    with pytest.raises(EarsError, match="finite number"):
        load_question_result({**valid, "confidence": "high"})
    with pytest.raises(EarsError, match="finite number"):
        load_question_result({**valid, "cost": math.inf})


def test_parse_baseline_pairs_rejects_non_sequence_and_nul_bytes() -> None:
    with pytest.raises(ToolError, match="baselines must be a list"):
        _parse_baseline_pairs(123)
    with pytest.raises(ToolError, match="pair of image paths"):
        _parse_baseline_pairs([["a\x00b.png", "c.png"]])
