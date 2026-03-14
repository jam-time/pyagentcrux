# Brain Region Plugins

Each subdirectory is a Django app containing a brain region plugin.

## Creating a New Region
1. Create a directory: regions/my_region/
2. Add apps.py with AppConfig
3. Create region.py with a BaseRegion subclass
4. Register in INSTALLED_APPS: 'regions.my_region'
5. Optionally add models.py, admin.py, dashboard widgets

## BaseRegion Interface
- name: str — unique identifier
- default_tick_interval: float — seconds between ticks
- requires_model: bool — whether this region needs LLM inference
- modes: tuple[str, ...] — which brain modes this region runs in
- async _process(recent_messages) -> dict | None — core logic

## State Persistence
- self.save_state(dict) — persist to RegionState model
- self.load_state() -> dict — load from RegionState model
- self.publish_escalation(score, context) — create Escalation record
