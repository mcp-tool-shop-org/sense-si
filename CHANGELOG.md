# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

sense-si has not yet published a tagged release, so all changes to date are
listed under Unreleased. Dates reflect the project's git history
(first commit 2026-08-20).

## [Unreleased]

### Added

- Monorepo with three Python instruments: `decisions` (local Kev-4B juror,
  pinned by revision), `ears` (`ai-ears`, hearing records from jam receipts),
  and `eyes` (`ai-eyes`, SigLIP2 seeing instrument), imported as a subtree.
- Decisions: typed questions answered over a record as probabilities, with the
  local Kev-4B engine made the decision engine and hosted Jev kept as an
  optional pinned comparison.
- Ears: hearing record covering timing, pitch, transcript, and optional review
  marks, with null onset and null unvoiced median recorded as explicit
  measurement states.
- Phrase-calibration and decision-learning tooling, with the governing rules
  locked before any score was recorded.
- Atlas repository map, checked in CI.
- CI running pytest on Python 3.11 and 3.12 with a 90% coverage floor and
  Codecov upload over OIDC.
- Starlight documentation site under `packages/eyes/site`.
- Root `SECURITY.md` describing private vulnerability reporting via GitHub
  Security Advisories.

### Changed

- Pinned Atlas to 1.26.0 and regenerated the repository map.
- Made Kev-4B the local decision engine and cited the Kev comparison from the
  rnd tag.
- Limited CI push triggers to `main`, leaving `pull_request` unfiltered so the
  required check still runs on docs-only changes.

### Removed

- The `ai-eyes-mcp` console script and the `eyes` command alias.

### Security

- Updated `astro` to >= 7.4.7 in `packages/eyes/site` to resolve
  GHSA-mh32-jxcr-mh9f (XSS via attribute injection in dynamic tag names) and
  GHSA-r3h5-4585-7x3w (image endpoint file read on case-sensitive filesystems).
- Prior lockfile-only security updates in `packages/eyes/site` for
  `postcss-selector-parser`, `sharp`, `source-map-js`, `http-cache-semantics`,
  and `smol-toml`.
