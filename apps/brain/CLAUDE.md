# Brain App

Core brain engine — message bus, region lifecycle, plugin discovery, inference backends.

## Key Files
- bus.py — Django ORM-backed async MessageBus (publish/subscribe/drain/prune)
- region.py — BaseRegion ABC (tick loop, state persistence, escalation)
- engine.py — BrainEngine orchestrator (discovers + starts all regions)
- loader.py — Plugin discovery (entry_points + Django apps)
- inference.py — Pluggable InferenceBackend protocol (Ollama default)
- management/commands/runagent.py — Unified management command

## Models
- BusMessage — pub/sub message log
- RegionState — per-region state snapshot (JSON field)
- BrainMode — operating mode (low_op/full)
- Escalation — brain-to-pulse escalation with consumed flag

## API
- GET /api/brain/state/ — all region states
- GET /api/brain/messages/ — recent bus messages
- GET /api/brain/escalations/ — unconsumed escalations
- POST /api/brain/mode/ — switch mode
- GET /api/brain/regions/ — discovered regions
