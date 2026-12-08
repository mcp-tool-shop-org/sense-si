"""Atheris fuzzing harness for sense-si parsers, validators, and protocol handlers.

Exercises (CPU-only, no model weights, no network):
- decisions.client: `validate_answer` and `create_decisions_client` HTTP JSON decoding
- decisions.kev: `create_kev_client` HTTP JSON decoding, `resolve_memory_fraction`, `fit_lomo`
- ai_ears.record: `from_jam_take`, `transcript_from_scores`, `review_marks`,
  `phrase_evidence`, `reject_gate_keys`, `detector_revision`
- ai_ears.questions: `load_question_result`
- ai_eyes_mcp.engine: `validate_model_revision`, `SigLIPEngine._validate_query`, `display_round`
- ai_eyes_mcp.server: `_parse_baseline_pairs`
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _pkg_src in (
    ROOT / "packages" / "decisions" / "src",
    ROOT / "packages" / "ears" / "src",
    ROOT / "packages" / "eyes" / "src",
):
    _path_str = str(_pkg_src)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    import atheris
except ImportError:  # pragma: no cover - native atheris wheel runs on Linux fuzzers
    atheris = None  # type: ignore[assignment]

if atheris is not None:  # pragma: no cover
    with atheris.instrument_imports():
        from fastmcp.exceptions import ToolError

        from ai_ears.questions import load_question_result
        from ai_ears.record import (
            EarsError,
            detector_revision,
            from_jam_take,
            phrase_evidence,
            reject_gate_keys,
            review_marks,
            transcript_from_scores,
        )
        from ai_eyes_mcp.engine import SigLIPEngine, display_round, validate_model_revision
        from ai_eyes_mcp.server import _parse_baseline_pairs
        from decisions.client import (
            ChoiceQuestion,
            DecisionRequest,
            DecisionsError,
            FetchResponse,
            NoulQuestion,
            ScoreQuestion,
            create_decisions_client,
            validate_answer,
        )
        from decisions.kev import (
            create_kev_client,
            fit_lomo,
            resolve_memory_fraction,
        )
else:
    from fastmcp.exceptions import ToolError

    from ai_ears.questions import load_question_result
    from ai_ears.record import (
        EarsError,
        detector_revision,
        from_jam_take,
        phrase_evidence,
        reject_gate_keys,
        review_marks,
        transcript_from_scores,
    )
    from ai_eyes_mcp.engine import SigLIPEngine, display_round, validate_model_revision
    from ai_eyes_mcp.server import _parse_baseline_pairs
    from decisions.client import (
        ChoiceQuestion,
        DecisionRequest,
        DecisionsError,
        FetchResponse,
        NoulQuestion,
        ScoreQuestion,
        create_decisions_client,
        validate_answer,
    )
    from decisions.kev import (
        create_kev_client,
        fit_lomo,
        resolve_memory_fraction,
    )

_MAX_INPUT_BYTES = 65_536
_NOUL_Q = NoulQuestion(instructions="is the phrase clean?", true="clean", false="not clean")
_CHOICE_Q = ChoiceQuestion(instructions="which take?", criteria={"take-a": "A", "take-b": "B"})
_SCORE_Q = ScoreQuestion(instructions="rate quality", criteria=("low", "mid", "high"))
_REQ_NOUL = DecisionRequest(state={"probe": True}, questions={"q": _NOUL_Q})


def _exercise_decisions_and_kev(raw_text: str, decoded: Any) -> None:
    for question in (_NOUL_Q, _CHOICE_Q, _SCORE_Q):
        try:
            validate_answer(question, decoded, "fuzz")
        except DecisionsError:
            pass

    def _jev_fetch(_url: str, _init: dict) -> FetchResponse:
        return FetchResponse(ok=True, status=200, text=lambda: raw_text)

    jev_client = create_decisions_client(
        api_key="sk-fuzz-local-only",
        fetch_impl=_jev_fetch,
        retries=0,
        sleep=lambda _s: None,
    )
    try:
        jev_client(_REQ_NOUL)
    except DecisionsError:
        pass

    kev_client = create_kev_client(fetch_impl=lambda _u, _i: (200, raw_text))
    try:
        kev_client(_REQ_NOUL)
    except DecisionsError:
        pass

    try:
        resolve_memory_fraction(decoded)
    except DecisionsError:
        pass

    try:
        fit_lomo(decoded)
    except DecisionsError:
        pass


def _exercise_ears(decoded: Any) -> None:
    try:
        reject_gate_keys(decoded, "fuzz")
    except EarsError:
        pass

    _ = detector_revision(decoded)

    try:
        record = from_jam_take(take_id="take-01", phrase_id="0", timing=decoded)
        json.dumps(record.to_state(), allow_nan=False)
    except EarsError:
        pass

    try:
        record = from_jam_take(
            take_id="take-01",
            phrase_id="0",
            timing={"table": [{"id": "n0", "err_ms": 0.0}]},
            pitch=decoded,
        )
        json.dumps(record.to_state(), allow_nan=False)
    except EarsError:
        pass

    try:
        transcript_from_scores(decoded, "take-01", "0")
    except EarsError:
        pass

    try:
        review_marks(decoded)
    except EarsError:
        pass

    try:
        ev = phrase_evidence(decoded, 0)
        json.dumps(ev.to_state(), allow_nan=False)
    except EarsError:
        pass

    try:
        qr = load_question_result(decoded)
        json.dumps(qr.to_dict(), allow_nan=False)
    except EarsError:
        pass


def _exercise_eyes(raw_text: str, decoded: Any) -> None:
    try:
        validate_model_revision(raw_text[:128])
    except ValueError:
        pass

    try:
        SigLIPEngine._validate_query(raw_text[:600])
    except ValueError:
        pass

    if isinstance(decoded, (int, float)) and not isinstance(decoded, bool) and math.isfinite(decoded):
        _ = display_round(float(decoded))

    try:
        _parse_baseline_pairs(decoded)
    except ToolError:
        pass


def TestOneInput(data: bytes) -> None:
    if len(data) > _MAX_INPUT_BYTES:
        return

    raw_text = data.decode("utf-8", errors="ignore")

    try:
        decoded = json.loads(raw_text)
    except (json.JSONDecodeError, RecursionError, ValueError):
        decoded = None

    _exercise_decisions_and_kev(raw_text, decoded)
    _exercise_ears(decoded)
    _exercise_eyes(raw_text, decoded)


def main() -> int:  # pragma: no cover
    if atheris is None:
        print(
            "atheris is not installed in this environment; run corpus tests via pytest.",
            file=sys.stderr,
        )
        return 2
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
