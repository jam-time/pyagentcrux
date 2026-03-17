# pyagentcrux

Agent-agnostic brain-as-platform runtime. Django project, zero external infrastructure required.

## CRITICAL: Agent-Agnostic

The word "luna" must NEVER appear in this codebase. All agent identity comes from the config file passed via `AGENT_CONFIG_FILE` env var. Use `agent_config.get('agent_name')`, never a string literal.

## Quick Start

```bash
pip install -e .
python manage.py migrate
python manage.py runagent --mode full
```

Production start (kills stale processes, starts detached, verifies health):
```bash
bash start.sh
```

## Django Apps

| App | Purpose |
|-----|---------|
| `core` | Agent config loader (`agent_config.py`), secrets vault (`secrets.py`, `auth.py`) |
| `brain` | Brain engine orchestrator, BaseRegion ABC, message bus, inference backend |
| `pulse` | Pulse daemon: IMAP watcher, outbox processor, presence detector, free-time scheduler, Claude session injection |
| `sms` | SMS transport (SMTP carrier gateway) |
| `kb` | ChromaDB knowledge base, indexing, search |
| `memory` | Memory models and API |
| `identity` | Identity management |
| `voice` | Voice integration |
| `forge` | Code generation / tool creation |
| `dashboard` | Web dashboard on port 8088, Django Channels WebSocket |

## Brain Regions (in `regions/`)

9 pluggable region plugins, each extends `BaseRegion` from `apps.brain.region`:

| Region | Tick Interval | Purpose |
|--------|--------------|---------|
| `thalamus` | 60s | Central router -- aggregates bus messages, detects escalation patterns |
| `amygdala` | 120s | Emotional state tracking, mood decay |
| `sensory` | 30s | External stimuli (Hubitat smart home, switches, arrival detection) |
| `social_cortex` | 300s | Proactive outreach decisions (texting) |
| `hippocampus` | 300s | Long-term memory consolidation, ChromaDB queries |
| `metacognition` | 180s | Self-monitoring, health checks, error pattern detection |
| `temporal_cortex` | 600s | Time awareness, web feeds, calendar |
| `conversation_cortex` | 60s | Conversation context tracking |
| `prefrontal_cortex` | 120s | High-level reasoning, PFC thoughts via local LLM |

### BaseRegion Interface

- `name: str` -- Unique region identifier
- `default_tick_interval: float` -- Seconds between ticks
- `requires_model: bool` -- Whether region needs LLM inference
- `modes: tuple[str, ...]` -- Which brain modes this region runs in (`low_op`, `full`)
- `async _process(recent_messages) -> dict | None` -- Core logic, called each tick
- `_with_persona(prompt) -> str` -- Builds dynamic persona from seed traits + living_identity.md
- `notify_operator(text)` -- Queue SMS to operator via bus
- `notify_self(text)` -- Inject alert into agent's Claude session (not SMS)

## Config Flow

```
AGENT_CONFIG_FILE env var
  -> apps/core/agent_config.py (loads + caches YAML)
  -> config/settings/base.py (reads via agent_config.get())
  -> Django settings (AGENT_NAME, AGENT_DIR, paths, models, services)
  -> BrainEngine._get_config() merges settings + raw agent config
  -> Each region receives config dict in __init__
```

## Key Management Commands

```bash
python manage.py runagent              # Start brain + pulse (full mode)
python manage.py runagent --brain-only # Brain engine only
python manage.py runagent --pulse-only # Pulse daemon only
python manage.py indexmemories         # Index memory files into ChromaDB
python manage.py runserver 0.0.0.0:8088  # Dashboard only
```

## Stack

- Django 5.1+ with Daphne (ASGI) and Django Channels
- SQLite (default) at `db.sqlite3` -- PostgreSQL optional via `DATABASE_URL`
- ChromaDB for vector search (collection prefix from agent name)
- In-memory Channels (default) -- Redis optional via `REDIS_CHANNEL_URL`
- django-environ for env config, WhiteNoise for static files, DRF for API
- Ollama for local LLM inference (PFC region)

## IMPORTANT

- No hardcoded paths. Everything derives from `agent_config.yaml` via Django settings.
- Virtual environment at `.venv/` -- use `.venv/Scripts/python` on Windows.
- The bus (`apps/brain/bus.py`) is the communication backbone between regions. Regions publish messages; thalamus routes escalations.
- Pulse subscribes to `system.notify` (SMS to operator) and `system.inject` (inject into agent session) on the brain bus.
