# AGENTS.md — Setup Guide for AI Agents

This file helps Claude Code (or any AI coding agent) understand and set up pyagentcrux.

## What is pyagentcrux?

An **agent-agnostic** Django platform for running autonomous AI agents. It provides the brain, memory, communication, and identity infrastructure — you bring the agent personality via a config file.

## Quick Start

```bash
# 1. Clone and enter
git clone https://github.com/yourusername/pyagentcrux.git
cd pyagentcrux

# 2. Create venv and install
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate       # Windows
pip install -e ".[all,dev]"

# 3. Copy and configure environment
cp .env.example .env
# Edit .env — at minimum set SECRET_KEY

# 4. Create your agent config
cp agent_config.example.yaml my_agent.yaml
# Edit my_agent.yaml with your agent's name, personality, paths

# 5. Database setup
python manage.py migrate

# 6. Run
bash start.sh /path/to/my_agent.yaml
```

## Project Structure

```
pyagentcrux/
├── apps/
│   ├── brain/          # LLM inference engine + brain regions
│   ├── pulse/          # Heartbeat daemon, session injection, IMAP watcher
│   ├── sms/            # SMS send/receive via carrier gateway
│   ├── voice/          # Text-to-speech (Edge TTS)
│   ├── forge/          # Image generation (diffusers)
│   ├── memory/         # Persistent memory management
│   ├── identity/       # Agent identity and persona
│   ├── kb/             # Knowledge base (ChromaDB vector store)
│   ├── core/           # Auth, secrets vault, shared utilities
│   └── dashboard/      # Web dashboard (Django templates + DRF)
├── regions/            # 9 pluggable brain regions (amygdala, hippocampus, etc.)
├── config/
│   └── settings/       # Django settings (base, development, test, production)
├── start.sh            # Daemon launcher (use this, not manage.py directly)
├── manage.py           # Django management commands
├── pyproject.toml      # Dependencies and tool config
└── .env.example        # Environment variable template
```

## Architecture Principles

- **Agent-agnostic**: No agent names, personalities, or operator details in the codebase. Everything agent-specific comes from `agent_config.yaml` passed via `AGENT_CONFIG_FILE` env var.
- **Brain regions**: 9 async regions (amygdala, sensory, hippocampus, etc.) that each process prompts through a different cognitive lens. All inherit from `BaseRegion`.
- **Config-driven**: `agent_config.yaml` defines the agent's name, operator, identity seed, inference settings, paths, and more.
- **Pluggable**: Apps are loosely coupled. SMS, voice, and forge are optional — install only what you need via optional dependencies.

## Key Management Commands

```bash
python manage.py runagent --mode full    # Run brain + pulse + KB (use start.sh instead)
python manage.py runagent --mode brain   # Brain only
python manage.py sendsms "Hello"         # Send SMS
python manage.py ingest_kb /path/        # Ingest files into knowledge base
```

## Testing

```bash
pytest                          # Run all tests (987+)
pytest apps/brain/              # Test specific app
pytest -k "test_persona"        # Run matching tests
pytest --no-cov                 # Skip coverage for speed
```

## Configuration

### Environment Variables (.env)

See `.env.example` — covers Django settings, database, Redis, and Celery. Defaults work for local development (SQLite, in-memory channels).

### Agent Config (agent_config.yaml)

The heart of the system. Defines:
- `agent_name` / `operator_name`
- `identity.seed` (core personality, relationship)
- `inference` settings (model, temperature, max_tokens)
- `paths` (data directory, KB collections, identity files)
- `sms` settings (carrier gateway, phone numbers)

### Pre-commit Hook

The repo includes a pre-commit hook that blocks sensitive files. After cloning:

```bash
git config core.hooksPath .githooks
```

## Common Tasks for Agents

### Adding a new brain region
1. Create `regions/your_region.py` inheriting from `BaseRegion`
2. Implement `process()` method
3. Register in brain engine's region list

### Adding a new app
1. `python manage.py startapp your_app apps/your_app`
2. Add to `INSTALLED_APPS` in `config/settings/base.py`
3. Add URL patterns if needed

### Modifying persona behavior
- Static traits: `identity.seed` in agent_config.yaml
- Living identity: pointed to by `LIVING_IDENTITY_PATH` in settings
- Touchstones: pointed to by `TOUCHSTONES_PATH` in settings
- All assembled dynamically by `BaseRegion._with_persona()`
