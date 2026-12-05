# Security Policy

## Supported Versions

sense-si has not yet cut a tagged release. Security fixes land on the
development line, which tracks the default branch.

| Version | Supported |
|---------|-----------|
| 0.0.x (development) | Yes |

Once the project tags its first release, this table will list the
released versions that receive fixes.

## Reporting a Vulnerability

Please report security issues **privately** through GitHub Security
Advisories:

**https://github.com/mcp-tool-shop-org/sense-si/security/advisories/new**

Do **not** open a public issue for a vulnerability.

Include what you can:

- Description of the vulnerability
- Steps to reproduce
- Version or commit affected
- Potential impact

### Response timeline

| Action | Target |
|--------|--------|
| Acknowledge report | 48 hours |
| Assess severity | 7 days |
| Release fix | 30 days |

## Scope

sense-si runs **locally**.

- **Data touched:** local image and audio files (read-only), HuggingFace
  model cache (read/write on first download)
- **No network egress** at runtime — SigLIP2 weights download once via
  HuggingFace Hub, then inference is local; the local Kev engine is
  pinned by revision
- **Hosted calls are opt-in** — the optional Jev client and OpenRouter
  transport stay disabled and wait on a separate, explicit yes
- **No secrets handling** — does not read, store, or transmit credentials
- **No telemetry** is collected or sent
