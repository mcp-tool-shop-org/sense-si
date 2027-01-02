"""Local Kev-4B engine. Same request shape as Jev, served at /v1/systemone.

The checkpoint is pinned by revision, the way Jev is pinned by snapshot.
Thresholds are fitted on leave-one-mix-out folds of Kev's own probabilities.
Jev's uncertain band is not a Kev threshold. The phrase-clean layer stays
insufficient evidence until new labels arrive. A non-commercial sibling
checkpoint is not imported here.
"""

from __future__ import annotations

import json
import math
import os
import runpy
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence

from decisions.client import (
    DecisionRequest,
    DecisionResult,
    DecisionsError,
    _KeepAlivePoster,
    validate_answer,
)

KEV_REPO = "jaredpalmer/kev-4b"
# Hub tag v1.0. Adapter and pointer head on Qwen/Qwen3.5-4B-Base.
KEV_REVISION = "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
KEV_BASE = "Qwen/Qwen3.5-4B-Base"
KEV_BASE_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
# kev.serve revision the capped run used. The checkpoint pin is KEV_REVISION.
KEV_LIBRARY_REVISION = "5e42a7a03f28134853dd3ff77461457e921e5ec1"
KEV_MODEL = f"{KEV_REPO}@{KEV_REVISION}"
# No adopted cut. Every probability sits inside this range, which means the
# question is unanswered. It is not a fitted threshold.
KEV_UNANSWERED_BAND = (0.0, 1.0)
KEV_JUDGMENT = "insufficient-evidence"
# 9B peaked at 27.8 GB under 0.82. Uncapped, 4B's allocator grew to 31.9 GB
# and tripped 2 of the 3 samples that make the VRAM watchdog kill a process.
DEFAULT_MEMORY_FRACTION = 0.82
DEFAULT_BASE = "http://127.0.0.1:8009"
_MEMORY_ENV = "KEV_MEMORY_FRACTION"
_LOGIT_CLIP = 1e-6
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def resolve_memory_fraction(fraction: float | None = None) -> float:
    """Argument, then KEV_MEMORY_FRACTION, then the safe default."""
    if fraction is None and _MEMORY_ENV in os.environ:
        raw = os.environ[_MEMORY_ENV].strip()
        try:
            fraction = float(raw)
        except ValueError as err:
            raise DecisionsError(
                f"{_MEMORY_ENV} is not a fraction",
                "set it to a number between 0 and 1, or leave it unset",
            ) from err
    if fraction is None:
        fraction = DEFAULT_MEMORY_FRACTION
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise DecisionsError("memory fraction is not a number", "pass a float in (0, 1]")
    number = float(fraction)
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise DecisionsError(
            f"memory fraction {number} is outside (0, 1]",
            "the cap has to leave the process some of the card, and not more than all of it",
        )
    return number


def _default_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _default_set_fraction(fraction: float, device: int) -> None:
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction, device)


def apply_memory_cap(
    fraction: float | None = None,
    *,
    device: int = 0,
    set_fraction: Callable[[float, int], None] | None = None,
    cuda_available: bool | None = None,
) -> float:
    """Cap this process before Kev allocates. A CPU process records the fraction."""
    number = resolve_memory_fraction(fraction)
    available = _default_cuda() if cuda_available is None else cuda_available
    if not available:
        return number
    setter = _default_set_fraction if set_fraction is None else set_fraction
    setter(number, device)
    return number


def _options(argv: Sequence[str], name: str) -> list[str]:
    values = []
    for i, arg in enumerate(argv):
        if arg == name:
            values.append(argv[i + 1] if i + 1 < len(argv) else "")
        elif arg.startswith(name + "="):
            values.append(arg.split("=", 1)[1])
    return values


def _argv_pins_run(argv: Sequence[str]) -> bool:
    return _options(argv, "--run") == [KEV_MODEL]


def _argv_is_local(argv: Sequence[str]) -> bool:
    hosts = _options(argv, "--host")
    return not hosts or (len(hosts) == 1 and hosts[0] in _LOCAL_HOSTS)


def _run_kev_serve(argv: Sequence[str]) -> None:
    previous = sys.argv[:]
    sys.argv = ["kev.serve", *argv]
    try:
        runpy.run_module("kev.serve", run_name="__main__")
    finally:
        sys.argv = previous


def serve_capped(
    fraction: float | None = None,
    *,
    port: int = 8009,
    argv: Sequence[str] | None = None,
    runner: Callable[[Sequence[str]], None] | None = None,
    set_fraction: Callable[[float, int], None] | None = None,
    cuda_available: bool | None = None,
) -> float:
    """Set the memory cap, then serve the pinned checkpoint in this process.

    The default argv binds 127.0.0.1. The fraction is set here, in the
    process that loads the checkpoint. A child process does not inherit it.
    """
    applied = apply_memory_cap(
        fraction,
        set_fraction=set_fraction,
        cuda_available=cuda_available,
    )
    args = list(argv) if argv is not None else [
        "--run",
        KEV_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if not _argv_pins_run(args):
        raise DecisionsError(
            "Kev serve is not pinned to the checkpoint revision",
            f"pass --run {KEV_MODEL}",
        )
    if not _argv_is_local(args):
        raise DecisionsError(
            "Kev serve does not bind beyond this machine",
            "pass --host 127.0.0.1",
        )
    (runner or _run_kev_serve)(args)
    return applied


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/systemone"):
        return base
    return f"{base}/v1/systemone"


def _wire_model(request: DecisionRequest) -> None:
    """The local engine sends the Kev pin. A third model string is refused."""
    from decisions.client import PINNED_MODEL

    if not isinstance(request.model, str) or request.model not in {PINNED_MODEL, KEV_MODEL}:
        raise DecisionsError(
            f"refused model {request.model!r}",
            f"the local engine is {KEV_MODEL}",
        )


_STDLIB_URLOPEN = urllib.request.urlopen


def _default_fetch(url: str, init: dict) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        data=init["body"].encode("utf-8"),
        headers=init["headers"],
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=init["timeout"]) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, ""
    except urllib.error.URLError as err:
        raise DecisionsError(
            "cannot reach Kev",
            "the capped server was not running",
        ) from err


_ORIG_DEFAULT_FETCH = _default_fetch


def create_kev_client(
    *,
    base_url: str = DEFAULT_BASE,
    fetch_impl: Callable[[str, dict], tuple[int, str]] | None = None,
    attempt_timeout_s: float = 120.0,
) -> Callable[[DecisionRequest], DecisionResult]:
    """Talk to /v1/systemone. No key. The tests pass a stub fetch."""
    poster: _KeepAlivePoster | None = None
    if fetch_impl is None:
        poster = _KeepAlivePoster()

        def fetch(url: str, init: dict) -> tuple[int, str]:
            if _default_fetch is not _ORIG_DEFAULT_FETCH or urllib.request.urlopen is not _STDLIB_URLOPEN:
                return _default_fetch(url, init)
            try:
                return poster.post(
                    url,
                    init["headers"],
                    init["body"].encode("utf-8"),
                    init["timeout"],
                )
            except OSError as err:
                raise DecisionsError(
                    "cannot reach Kev",
                    "the capped server was not running",
                ) from err
    else:
        fetch = fetch_impl
    url = _endpoint(base_url)

    def client(request: DecisionRequest) -> DecisionResult:
        _wire_model(request)
        if len(request.questions) == 0:
            raise DecisionsError("no questions to ask", "pass at least one question")
        body = json.dumps(
            {
                "model": KEV_MODEL,
                "state": request.state,
                "questions": {
                    qid: question.to_wire() for qid, question in request.questions.items()
                },
            }
        )
        status, text = fetch(
            url,
            {
                "method": "POST",
                "headers": {"content-type": "application/json"},
                "body": body,
                "timeout": attempt_timeout_s,
            },
        )
        if status != 200:
            raise DecisionsError(
                f"HTTP {status} from Kev",
                "the capped server refused the request",
                status,
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as err:
            raise DecisionsError("non-JSON body from Kev", "the server did not answer") from err
        if not isinstance(parsed, dict):
            raise DecisionsError("non-object body from Kev", "the server did not answer")
        returned = parsed.get("model")
        if returned != KEV_MODEL:
            raise DecisionsError(
                f"refused model {returned!r} on the answer",
                "the response is not the pinned checkpoint",
            )
        answers = parsed.get("answers")
        if not isinstance(answers, dict):
            answers = {}
        checked = {}
        for qid, question in request.questions.items():
            checked[qid] = validate_answer(question, answers.get(qid), qid)
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
        input_tokens = usage.get("input_tokens")
        return DecisionResult(
            model=KEV_MODEL,
            dated=KEV_REVISION,
            answers=checked,
            cost=None,
            input_tokens=input_tokens if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) else None,
        )

    if poster is not None:
        client.close = poster.close  # type: ignore[attr-defined]
    return client


_TEMP_CANDIDATES: tuple[float, ...] = (
    1.0,
    *(10 ** (step / 20.0) for step in range(-40, 41)),
)


def _clip(probability: float) -> float:
    return min(1.0 - _LOGIT_CLIP, max(_LOGIT_CLIP, float(probability)))


def _logit(probability: float) -> float:
    clipped = _clip(probability)
    return math.log(clipped / (1.0 - clipped))


def _scale_logit(logit: float, temperature: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit / temperature))


def _scale(probability: float, temperature: float) -> float:
    return _scale_logit(_logit(probability), temperature)


def _pick_best_temperature(nll_by_candidate: Sequence[float]) -> float:
    best_nll = math.inf
    best_t = 1.0
    for temperature, nll in zip(_TEMP_CANDIDATES, nll_by_candidate):
        closer = abs(temperature - 1.0) < abs(best_t - 1.0)
        if nll < best_nll - 1e-12 or (abs(nll - best_nll) <= 1e-12 and closer):
            best_nll = nll
            best_t = temperature
    return best_t


def _fit_temperature(probs: Sequence[float], labels: Sequence[int]) -> float:
    """NLL on this fold's training mixes. One class has nothing to fit."""
    if len(set(labels)) < 2:
        return 1.0
    logits = [_logit(probability) for probability in probs]
    nll_by_candidate: list[float] = []
    for temperature in _TEMP_CANDIDATES:
        nll = 0.0
        for logit, label in zip(logits, labels):
            scaled = _scale_logit(logit, temperature)
            picked = scaled if label else 1.0 - scaled
            nll -= math.log(max(picked, _LOGIT_CLIP))
        nll_by_candidate.append(nll)
    return _pick_best_temperature(nll_by_candidate)


def _lomo_row(row: object) -> tuple[str, float, int]:
    if not isinstance(row, Mapping) or "mix" not in row or "p" not in row or "y" not in row:
        raise DecisionsError("leave-one-mix-out row is missing mix, p, or y", "pass scored phrase rows")
    prob = row["p"]
    label = row["y"]
    if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(float(prob)):
        raise DecisionsError("leave-one-mix-out probability is not a finite number", "pass finite probabilities")
    if not 0 <= prob <= 1:
        raise DecisionsError("probability is outside 0..1", "pass probabilities in [0, 1]")
    if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
        raise DecisionsError("leave-one-mix-out label is not an integer 0 or 1", "pass integer 0/1 labels")
    return str(row["mix"]), float(prob), label


def fit_lomo(rows: Sequence[Mapping[str, object]]) -> dict:
    """Leave-one-mix-out temperature on Kev probabilities. Does not adopt a band."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or len(rows) < 2:
        raise DecisionsError("leave-one-mix-out needs more than one row", "pass the scored phrases")
    parsed_rows = [_lomo_row(row) for row in rows]
    mixes: list[str] = []
    mix_indices: dict[str, list[int]] = {}
    for index, (mix, _prob, _label) in enumerate(parsed_rows):
        if mix not in mix_indices:
            mixes.append(mix)
            mix_indices[mix] = []
        mix_indices[mix].append(index)
    if len(mixes) < 2:
        raise DecisionsError("leave-one-mix-out needs two mixes", "group the phrases by mix")

    # 9f80f117: precompute clipped logits and per-mix NLL tables once in O(N * T)
    # instead of re-scanning all training rows and recomputing logits per fold.
    num_temps = len(_TEMP_CANDIDATES)
    logits = [_logit(prob) for _mix, prob, _label in parsed_rows]
    total_rows = len(parsed_rows)
    total_pos = 0
    total_nll = [0.0] * num_temps
    mix_pos: dict[str, int] = {mix: 0 for mix in mixes}
    mix_nll: dict[str, list[float]] = {mix: [0.0] * num_temps for mix in mixes}

    for (mix, _prob, label), logit in zip(parsed_rows, logits):
        if label:
            total_pos += 1
            mix_pos[mix] += 1
        m_nll = mix_nll[mix]
        for t_idx, temperature in enumerate(_TEMP_CANDIDATES):
            scaled = _scale_logit(logit, temperature)
            picked = scaled if label else 1.0 - scaled
            loss = -math.log(max(picked, _LOGIT_CLIP))
            m_nll[t_idx] += loss
            total_nll[t_idx] += loss

    temperatures: dict[str, float] = {}
    fold_brier: list[float] = []
    fold_base: list[float] = []
    calibrated: list[float | None] = [None] * total_rows
    base_rate: list[float | None] = [None] * total_rows
    for held in mixes:
        test_at = mix_indices[held]
        train_count = total_rows - len(test_at)
        train_pos = total_pos - mix_pos[held]
        if train_pos == 0 or train_pos == train_count:
            temperature = 1.0
        else:
            held_nll = mix_nll[held]
            fold_nll = [total_nll[i] - held_nll[i] for i in range(num_temps)]
            temperature = _pick_best_temperature(fold_nll)
        temperatures[held] = temperature
        rate = train_pos / train_count
        model_loss = []
        base_loss = []
        for index in test_at:
            probability = _scale_logit(logits[index], temperature)
            label = parsed_rows[index][2]
            calibrated[index] = probability
            base_rate[index] = rate
            model_loss.append((probability - label) ** 2)
            base_loss.append((rate - label) ** 2)
        fold_brier.append(sum(model_loss) / len(model_loss))
        fold_base.append(sum(base_loss) / len(base_loss))
    scored = [float(value) for value in calibrated]
    bases = [float(value) for value in base_rate]
    labels = [item[2] for item in parsed_rows]
    return {
        "temperatures": temperatures,
        "fold_brier": fold_brier,
        "fold_base_brier": fold_base,
        "brier": sum((p - y) ** 2 for p, y in zip(scored, labels)) / len(labels),
        "base_brier": sum((p - y) ** 2 for p, y in zip(bases, labels)) / len(labels),
        "judgment": KEV_JUDGMENT,
    }
