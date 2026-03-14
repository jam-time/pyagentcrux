# Multi-Org Scalability Evaluation

*Generated 2026-03-13. Evaluates what it would take to turn pyagentcrux into a multi-user, multi-organization platform.*

---

## Summary Matrix

| Dimension | Current State | Effort | Priority |
|---|---|---|---|
| Single-agent assumptions | Pervasive — all 15+ models, config, in-memory state | XL | P0 (prerequisite) |
| Multi-tenancy model | No tenant concept at all | XL | P0 |
| Per-user learning | All users share one memory pool | L | P1 |
| Org vs user knowledge | No knowledge layering | M | P2 |
| Integration registry (sensory APIs) | Hardcoded Hubitat only | M | P2 |
| Infrastructure scaling | Monolith, single process | L-XL | P1 |

---

## 1. Single-Agent Assumptions

The system is deeply single-agent by design. Every assumption found:

### A. Configuration Loading (`apps/core/agent_config.py`)
- Uses `@lru_cache(maxsize=1)` — one config per process, loaded once from a single `AGENT_CONFIG_FILE` env var.
- All Django settings derived from this single config are process-wide globals: `AGENT_NAME`, `AGENT_DIR`, `AGENT_STATE_DIR`, `KB_COLLECTION_PREFIX`, `PYAGENTCRUX_OPERATOR_NAME`, all model settings, all IMAP/SMTP/SMS credentials.

### B. Database Models — No Tenant/Agent FK Anywhere
- `BrainMode`: Global singleton pattern (one current mode).
- `BusMessage`: No agent FK. All messages in one table, queried globally.
- `RegionState`: Keyed by `region` name (unique), not by agent.
- `Escalation`: No agent FK.
- `PulseState`: Singleton (pk=1 hardcoded in `engine.py`).
- `Message`: No agent FK, no user FK.
- `ConsoleState`: Singleton-ish.
- `DashboardPreferences`: Explicit singleton (pk=1 forced in `save()`).
- `GatewayConfig`: `name='default'` singleton pattern.
- `SMSMessage`: Gateway FK, but gateway itself is singleton.
- `Collection`, `Memory`, `Chunk`: No agent FK.
- `Avatar`, `ImageDescription`: No agent FK.
- `VoiceConfig`, `TTSJob`: No agent FK.
- `LoraModel`, `GenerationJob`: No agent FK.
- `Agent` model in `core/models.py` exists but is **completely unused** — no other model references it.

### C. Brain Engine (`apps/brain/engine.py`)
- `BrainEngine._active_bus` is a class variable — one bus per process.
- One set of regions per process. `discover_regions()` scans a single `regions/` directory.

### D. Message Bus (`apps/brain/bus.py`)
- Single in-memory subscriber dict, single buffer. No agent scoping.
- ORM queries (`BusMessage.objects.all()`) are unfiltered by agent.

### E. Region State (`apps/brain/region.py`)
- `save_state()` and `load_state()` key by `self.name` alone. Two agents would clobber each other.
- `_with_persona()` reads identity from a single filesystem path.

### F. KB/Memory (`apps/kb/`, `apps/memory/`)
- ChromaDB client: single global `_chroma_client` using one `KB_DATA_DIR`.
- Collection names derived from a single `KB_COLLECTION_PREFIX`.
- `ConversationMemory`: One shared set of EDU/summary collections per process.

### G. Pulse/Session (`apps/pulse/`)
- `PulseEngine`: Single instance, single Claude session, single IMAP watcher, single outbox.
- `ClaudeSession`: Manages one Windows console process.

### H. SMS (`apps/sms/`)
- Single recipient phone number, single carrier gateway.

### I. Dashboard (`apps/dashboard/`)
- All API endpoints query unfiltered. WebSocket: single `'dashboard'` group.

### J. File Paths
- All state/identity/journal dirs are single fixed paths from config.

**Gap**: Everything. Every model, every query, every config path, every in-memory singleton assumes one agent in one process.

---

## 2. Multi-Tenancy Model

### Recommended: Row-Level Tenant Isolation (tenant_id FK)

**Why not schema-per-tenant:** ~15 Django models across 10 apps. Schema-per-tenant adds disproportionate operational complexity for this model count.

**Why not separate databases:** Loses cross-org querying for analytics/billing. Django multi-database routing is fragile.

**Recommended hierarchy:**
```
Organization (tenant / billing boundary)
  -> Users (Django auth.User + profile with org FK)
  -> AgentInstance (the running agent, owned by org)
    -> All current models get agent_instance FK
```

**Implementation:**
1. Add `Organization` and `AgentInstance` models to `apps/core/`. Repurpose the dead `Agent` model.
2. Add `agent = ForeignKey(AgentInstance)` to all 15+ models.
3. Create `TenantMiddleware` and `CurrentAgentMixin` for views.
4. Replace `agent_config.load()` (process-global lru_cache) with per-request config lookup from `AgentInstance.config` JSONField.
5. Replace all `settings.PYAGENTCRUX_*` references with per-agent config accessors.

---

## 3. Per-User Learning

### Current State
- ChromaDB single-collection. No per-user conversation isolation.
- No per-user memory index or identity/personality.

### Recommended: Collection-per-agent + metadata filtering per user

**Agent memory** (journals, observations, identity): Stays at agent level, scoped by `AgentInstance`.

**Conversation memory** (EDUs, summaries): Add `user_id` metadata to every ChromaDB document. Filter at query time. More efficient than collection-per-user (avoids fragment overhead, preserves cross-user search ability).

**Implementation:**
- `ConversationMemory.ingest_session()` gains `user_id` parameter.
- `ConversationMemory.search()` gains `user_id` filter.
- `Message` model gets `user = ForeignKey('auth.User')`.
- Optional `UserRelationship` model for per-user tone/familiarity context.

---

## 4. Company-Wide Knowledge

### Recommended: Three-Tier Knowledge Cascade

1. **Organization Knowledge** (shared across all agents/users in an org)
   - Company docs, policies, internal wikis.
   - Collection: `org_{org_id}_knowledge`. Managed by org admins.

2. **Agent Knowledge** (per-agent, shared across all users of that agent)
   - Agent's memories, identity, personality state.
   - Collection: `agent_{agent_id}_memories`, etc.

3. **User-Specific Context** (per user of an agent)
   - Conversation history, preferences, relationship state.
   - Metadata-filtered subsets within agent collections + `UserProfile` model.

**Search cascade**: Hippocampus searches user history → agent memories → org knowledge. Results merged by relevance with layer-based boosting.

**Implementation:**
- Add `scope` field to `Collection` model: `'org'`, `'agent'`, `'project'`.
- `search_collection()` gains optional `scope_filter`.
- New `OrgKnowledge` management command for org admin indexing.

---

## 5. Configurable API Integrations for Sensory Cortex

### Current State
- `HubitatPoller` protocol in `apps/brain/protocols.py` is the only abstraction.
- Sensory cortex hardcodes Hubitat, SMS inbox, console activity, presence detection.
- Controller system in config YAML is a solid pattern (declarative triggers).

### Recommended: Integration Registry

**`IntegrationSource` Protocol** (extends `HubitatPoller` pattern):
```python
class IntegrationSource(Protocol):
    source_type: str  # 'hubitat', 'home_assistant', 'slack', 'calendar', etc.
    def poll(self) -> list[SignalEvent]: ...
    def configure(self, config: dict) -> None: ...
```

**`IntegrationRegistry`** (new module in `apps/brain/`):
- Discovers plugins from `integrations/` directory (mirrors `regions/` loader pattern).
- Sensory cortex queries registry instead of hardcoding.

**Per-org config storage:**
- `IntegrationConfig` model: `agent = FK(AgentInstance)`, `source_type`, `credentials = JSONField`, `is_active`, `config = JSONField`.
- Dashboard admin page for managing integrations.

**Example integrations:** Home Assistant, Google Calendar, Slack, Email (partially exists via IMAP), Generic webhook (partially exists via `HubitatEventView`).

---

## 6. Infrastructure Scaling

### Current State
- Single Django process runs everything: brain engine, pulse engine, web server.
- SQLite default (Postgres via `DATABASE_URL`).
- In-memory `InMemoryChannelLayer` for WebSockets.
- Celery stubbed out but unused.
- Single Ollama backend for inference.

### What Needs to Change

**A. Task Queue for Brain Ticks (Effort: L)**
- Each region tick becomes a Celery task.
- Bus moves from in-memory subscribers to Redis pub/sub or Channels layer.

**B. WebSocket Scaling (Effort: S)**
- Already prepared with Redis channel layer support.
- Just needs agent-scoped groups: `f'dashboard_{agent_id}'`.

**C. Inference Scaling (Effort: M)**
- `InferenceBackend` protocol is well-designed for multiple backends.
- Add `ModelRouter` mapping (agent, region) → (backend, model_name).
- For cloud: API backends (Anthropic, OpenAI) alongside Ollama.

**D. Database Scaling (Effort: S/M)**
- Postgres + connection pooling.
- Index optimization on agent FK columns.
- Consider hosted vector DB for multi-tenant ChromaDB replacement.

**E. Process Architecture (Effort: L)**
Replace monolithic `runagent` with:
- **Web process**: Daphne/Uvicorn (stateless, horizontal)
- **Brain workers**: Celery (scale by agent count)
- **Pulse workers**: Celery (I/O bound)
- **Beat scheduler**: Periodic tasks

`ClaudeSession` Win32 console injection must become API-based for multi-agent.

---

## Recommended Sequencing

1. Add `Organization`/`AgentInstance` models + FKs on all models
2. Replace process-global config with per-agent config from DB
3. Scope all ORM queries by agent
4. Replace `ClaudeSession` CLI injection with API-based sessions
5. Add Celery + break apart the monolith
6. Per-user conversation isolation
7. Build integration registry
8. Add org knowledge layer

---

## Key Files for Implementation

- `apps/core/models.py` — Add Organization, AgentInstance; repurpose dead Agent model
- `apps/core/agent_config.py` — Replace lru_cache singleton with per-agent DB config
- `config/settings/base.py` — Remove process-global PYAGENTCRUX_* settings
- `apps/brain/engine.py` — Replace singleton BrainEngine with per-agent instances or Celery dispatch
- `apps/brain/region.py` — save_state/load_state need agent scoping; _with_persona needs per-agent identity
- `apps/brain/bus.py` — Agent-scoped message routing
- `apps/brain/protocols.py` — Generalize HubitatPoller to IntegrationSource
- `regions/sensory.py` — Replace hardcoded integrations with registry lookup
- `apps/pulse/session.py` — Replace Win32 console injection with API sessions
- `apps/kb/` — Per-agent collection naming, org knowledge layer
