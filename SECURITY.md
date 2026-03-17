# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in pyagentcrux, please report it responsibly by [opening a GitHub issue](https://github.com/jam-time/pyagentcrux/issues/new) with the **security** label.

Please include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

## Response Timeline

- **Acknowledgment:** Within 48 hours
- **Initial assessment:** Within 1 week
- **Fix or mitigation:** Depends on severity, but we aim for:
  - Critical: 24-48 hours
  - High: 1 week
  - Medium: 2 weeks
  - Low: Next release

## Scope

This policy covers the pyagentcrux codebase. Agent-specific configurations, third-party dependencies, and deployment infrastructure are out of scope but we appreciate reports about them too.

## Sensitive Files

The following file types should **never** be committed to this repository:

- `.env` files (use `.env.example` as a template)
- `*.key`, `*.pem`, `*.enc` (encryption keys/certificates)
- `db.sqlite3` (database files)
- `secrets.yaml`, `credentials.json`
- `agent_config.yaml` (contains agent-specific secrets)

## Supported Versions

| Version | Supported |
|---------|-----------|
| main    | Yes       |

## Credit

We believe in giving credit to security researchers. With your permission, we'll acknowledge your contribution in the fix release notes.
