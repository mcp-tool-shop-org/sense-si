# sense-si: how it works

Mapped at 2026-12-05 from commit fbcca92 by Atlas 1.26.0.

## What this is

7 parts, mostly Python (28 files), CSS (2), TypeScript (2), Astro (1), JavaScript (1) and shell (1). Work enters through 2 doors; the busiest is CI, which reaches 4 parts. People run ai-eyes.

## What changed since 2026-11-11 (c52316e)

- CHANGELOG.md is now read by packages/eyes/atlas/statistics.json and packages/eyes/atlas/structure.json.
- SECURITY.md is now read by packages/eyes/atlas/statistics.json and packages/eyes/atlas/structure.json.
- 2 files added and 2 changed content, across 2 parts.

## What comes in

1. **CI.** On a pull request; on a push to main touching 5 paths; or by hand. Runs tools/coverage_bar.py, packages/decisions/tests/, packages/ears/tests/ and 8 more.
2. **ai-eyes** (a command people run). Runs packages/eyes/src/ai_eyes_mcp/server.py.

## What happens through CI

1. The workflow runs packages/decisions/tests/ in decisions, packages/ears/tests/ in ears, packages/eyes/tests/ in eyes and tools/coverage_bar.py in tools.
2. It uploads coverage to Codecov.

## Who reads the results

CI writes nothing this map can see.

## The other doors

**ai-eyes** (a command people run) runs packages/eyes/src/ai_eyes_mcp/server.py.

## What breaks what

- **decisions** is imported by 2 parts (ears, tools) and sits on the path of 1 door.
- **ears** is imported by 1 part (tools) and sits on the path of 1 door.
- **eyes** is imported by no other part and sits on the path of 2 doors.
- **tools** is imported only from tests, by 2 parts (decisions, ears), and sits on the path of 1 door.

## What tends to change together

- **src/ai_eyes_mcp/server.py** and **tests/test_server_ci.py** changed together in 6 of 9 commits.
- **src/ai_eyes_mcp/engine.py** and **tests/test_engine_ci.py** changed together in 5 of 9 commits.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 0 source files reach 10 revisions; the floor rises to 10 when 25 do.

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

packages/eyes/src/ai_eyes_mcp/server.py → packages/eyes/src/ai_eyes_mcp/engine.py

Read those in order to follow one run of ai-eyes end to end. This path follows ai-eyes (a command people run) from its entry, since CI runs only tests and scripts that import no code here.

## What this map cannot see

- 6 reads use paths built at run time and are not named here.
- 3 writes and 11 reads go to a path their caller passes, not to this repository.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
