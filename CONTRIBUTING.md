# Contributing to sense-si

Thank you for contributing to `sense-si`. This repository contains three Python
workspace packages (`packages/decisions`, `packages/ears`, and `packages/eyes`)
that share a single `uv` workspace and CI test bar.

## Development Setup

Requirements:

- Python 3.11 or 3.12
- [`uv`](https://docs.astral.sh/uv/)
- Node.js 22+ (only required when regenerating the `atlas/` repository map)

Sync the workspace from the repository root:

```bash
uv sync --frozen --all-extras --dev
```

## Running Tests

The CI suite is CPU-only and requires zero network access or model weights. All
warnings are treated as errors, and branch coverage must stay at or above 90%
(including Codecov's partials-as-uncovered bar):

```bash
uv run pytest -W error -m "not dogfood and not kev" \
  --cov=ai_ears --cov=decisions --cov=ai_eyes_mcp \
  --cov-branch --cov-report=term-missing --cov-report=xml --cov-fail-under=90
uv run python tools/coverage_bar.py coverage.xml 90
```

Opt-in hardware tests (`@pytest.mark.dogfood` and `@pytest.mark.kev`) are
excluded from CI and run locally only when explicitly requested.

## Linting

Run `ruff` before opening a pull request:

```bash
uv run ruff check .
```

## Fuzzing

`sense-si` includes an [Atheris](https://github.com/google/atheris) fuzzing
harness at `fuzz/fuzz_sense_si.py` that exercises JSON/schema parsers and
protocol validators across `decisions`, `ai_ears`, and `ai_eyes_mcp` on CPU.

- **Cross-platform deterministic corpus (pytest):**

  ```bash
  uv run pytest -W error tests/test_fuzz_corpus.py
  ```

- **Continuous coverage-guided fuzzing (Linux with native `atheris`):**

  ```bash
  python fuzz/fuzz_sense_si.py -max_total_time=60
  ```

## Repository Map (`atlas/`)

If your change adds, removes, or moves tracked files, update `atlas/boundaries.yaml`
if needed, stage the new files, and refresh the committed Atlas map:

```bash
npx --yes @dogfood-lab/atlas@1.28.0 map
npx --yes @dogfood-lab/atlas@1.28.0 check
```

## Pull Request Workflow

1. Create a focused feature or fix branch from `main`.
2. Ensure `uv run ruff check .`, `uv run pytest -W error` (with the 90% coverage
   bar), and `npx --yes @dogfood-lab/atlas@1.28.0 check` all pass cleanly.
3. If dependencies changed, regenerate and commit `uv.lock` with `uv lock`.
4. Open a pull request against `main` with a clear summary and verification notes.

## Security

Do **not** report security vulnerabilities in public issues or pull requests.
See [SECURITY.md](SECURITY.md) for private reporting instructions and response
timelines.
