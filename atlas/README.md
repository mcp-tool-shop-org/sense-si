# sense-si: how it works

Mapped at 2027-01-02 from commit 767f57a by Atlas 1.28.0.

## What this is

9 parts, mostly Python (33 files), CSS (2), TypeScript (2), Astro (1), JavaScript (1) and shell (1). Work enters through 3 doors; the busiest is CI, which reaches 6 parts. People run ai-eyes.

## What changed since 2027-01-02 (8366fe0)

- CI now also runs packages/eyes/site/astro.config.mjs and packages/eyes/site/src/.
- .github/workflows/ci.yml is now also read by packages/eyes/tests/test_ci_gates.py.
- packages/eyes/site/ is now read by packages/eyes/tests/test_ci_gates.py.
- pyproject.toml is now also read by packages/eyes/tests/test_ci_gates.py.
- 13 files changed content, across 5 parts.

## What comes in

1. **CI.** On a pull request; on a push to main touching 8 paths; or by hand. Runs tools/coverage_bar.py, packages/decisions/tests/, packages/ears/tests/ and 14 more; checks fuzz/, packages/decisions/, packages/ears/ and 7 more.
2. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`41 21 * * 5`), Friday at 21:41 UTC; or by hand. Runs no file this map can see.
3. **ai-eyes** (a command people run). Runs packages/eyes/src/ai_eyes_mcp/__main__.py.

## What happens through CI

1. The workflow runs packages/decisions/tests/ in decisions, packages/ears/tests/ in ears, packages/eyes/site/astro.config.mjs, packages/eyes/site/src/ and packages/eyes/tests/ in eyes, tests/ in tests, and tools/coverage_bar.py in tools; it checks packages/decisions/ in decisions, packages/ears/ in ears, packages/eyes/src/ in eyes, fuzz/ in fuzz and tools/ in tools.
2. It uploads coverage to Codecov.

## Who reads the results

CI writes nothing this map can see.

## The other doors

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**ai-eyes** (a command people run) runs packages/eyes/src/ai_eyes_mcp/__main__.py.

## What breaks what

- **decisions** is imported by 3 parts (ears, fuzz, tools), and by 1 more only from tests; it sits on the path of 1 door.
- **ears** is imported by 2 parts (fuzz, tools), and by 1 more only from tests; it sits on the path of 1 door.
- **eyes** is imported by 1 part (fuzz), and by 1 more only from tests; it sits on the path of 2 doors.
- **tools** is imported only from tests, by 2 parts (decisions, ears), and sits on the path of 1 door.
- **fuzz** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.

## What tends to change together

- **packages/decisions/tests/test_client.py** and **packages/ears/tests/test_questions.py** changed together in 4 of 6 commits, and the ears part imports the decisions part.
- **src/ai_eyes_mcp/server.py** and **tests/test_server_ci.py** changed together in 7 of 14 commits.

2 files changed together with their own tests, as expected.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 2 source files reach 10 revisions; the floor rises to 10 when 25 do.

## What no test touches

Every code part is imported by at least one test.

## Written but never read

- **docs/calibration/corp.svg** is written by tools/phrase_calibration.py and read by nothing else in this repository.
- **docs/calibration/phrases.json** is written by tools/phrase_calibration.py and read by nothing else in this repository.
- **docs/calibration/summary.json** is written by tools/phrase_calibration.py and read by nothing else in this repository.
- **docs/decision-learning/phrases.json** is written by tools/decision_learning.py and read by nothing else in this repository.
- **docs/decision-learning/summary.json** is written by tools/decision_learning.py and read by nothing else in this repository.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

- **docs/decision-learning.md** has a block written by tools/decision_learning.py.
- **docs/decision-learning/phrases.json** is written by tools/decision_learning.py.
- **docs/decision-learning/summary.json** is written by tools/decision_learning.py.

## Hand-authored

People write .github/ and the repository root. Nothing in this repository writes to them.

- **docs/calibration.md** is written by tools/phrase_calibration.py from inputs this repository does not keep, and by people.
- **docs/calibration/corp.svg** is written by tools/phrase_calibration.py from inputs this repository does not keep, and by people.
- **docs/calibration/phrases.json** is written by tools/phrase_calibration.py from inputs this repository does not keep, and by people.
- **docs/calibration/summary.json** is written by tools/phrase_calibration.py from inputs this repository does not keep, and by people.

## Where to start

packages/eyes/src/ai_eyes_mcp/__main__.py → packages/eyes/src/ai_eyes_mcp/server.py → packages/eyes/src/ai_eyes_mcp/engine.py

Read those in order to follow one run of ai-eyes end to end. This path follows ai-eyes (a command people run) from its entry, since CI runs only tests, scripts that import no code here and checks.

## What this map cannot see

- 6 reads use paths built at run time and are not named here.
- 3 writes and 11 reads go to a path their caller passes, not to this repository.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
