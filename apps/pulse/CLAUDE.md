# Pulse App

Heartbeat daemon — IMAP polling, SMS bridge, session management, free-time scheduling.

## Key Files
- engine.py — PulseEngine orchestrator
- imap_watcher.py — IMAP polling for inbound SMS
- outbox.py — Outbound message processor
- presence.py — Console activity detection
- scheduler.py — Free-time session scheduler

## Models
- PulseState — daemon status (running, PID, mode)
- Message — inbound/outbound SMS queue (processed flag)
- ConsoleState — operator presence tracking
- Session — Claude Code session history

## Configuration
All IMAP/SMTP/SMS settings optional. Pulse runs without them —
it just won't do SMS. Set PYAGENTCRUX_IMAP_* and PYAGENTCRUX_SMTP_*
env vars to enable.
