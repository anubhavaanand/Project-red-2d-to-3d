# Security Policy

## Supported versions

Only the latest release line receives security fixes.

| Version | Supported |
|---|---|
| `2.1.x` | ✅ |
| `< 2.1` | ❌ (superseded benchmark snapshot) |

## Reporting a vulnerability

Do **not** open a public issue for a security problem. Use GitHub's private
advisory flow:

<https://github.com/anubhavaanand/Project-red-2d-to-3d/security/advisories/new>

Please include the affected file or module, the version or commit SHA, and a
minimal reproduction. Expect an initial response within 7 days.

## Scope

This repository ships an evaluation harness, engine adapters, and a local
Gradio/FastAPI demo. It does not run a public service, and it holds no
credentials. Relevant categories include unsafe deserialisation of checked-in
artifacts, path traversal in the API demo's upload/output paths, and dependency
vulnerabilities reachable from the shipped code.

Out of scope: the third-party model weights pulled at runtime by the engine
adapters (report those upstream), and anything requiring the attacker to
already control the local machine or the Kaggle kernel environment.

## Automation

CI runs `bandit` (security lint) and `pip-audit` (dependency advisories) on
every push. Dependency update PRs are opened automatically by Dependabot
(`.github/dependabot.yml`).
