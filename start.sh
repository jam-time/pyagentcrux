#!/usr/bin/env bash
# pyagentcrux daemon starter — kills stale instances, starts fresh
# Usage: bash start.sh

set -euo pipefail

CRUX_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_FILE="/tmp/runagent.log"
PYTHON="$CRUX_DIR/.venv/Scripts/python"

# --- Kill stale pyagentcrux instance (PID file, then fallback to all Python) ---
PID_FILE="$CRUX_DIR/_run.pid"
killed=0

if [[ -f "$PID_FILE" ]]; then
    old_pid=$(cat "$PID_FILE" 2>/dev/null | tr -d '\r\n')
    if [[ -n "$old_pid" ]]; then
        # Kill only the previously started daemon by PID
        killed=$(powershell.exe -Command "
\$p = Get-Process -Id ${old_pid} -ErrorAction SilentlyContinue
if (\$p -and \$p.Name -eq 'python') {
    Stop-Process -Id ${old_pid} -Force
    Write-Output 1
} else {
    Write-Output 0
}
" 2>/dev/null | tr -d '\r')
    fi
    rm -f "$PID_FILE"
else
    # No PID file — fall back to killing all Python (legacy behavior)
    # WARNING: This kills ALL Python processes on the machine!
    killed=$(powershell.exe -Command "
\$procs = Get-Process python -ErrorAction SilentlyContinue
if (\$procs) {
    \$procs | Stop-Process -Force
    Write-Output \$procs.Count
} else {
    Write-Output 0
}
" 2>/dev/null | tr -d '\r')
fi

if [[ "${killed:-0}" -gt 0 ]]; then
    echo "Killed ${killed} stale Python process(es). Waiting for cleanup..."
    sleep 3
else
    echo "No stale Python processes found."
fi

# --- Start fresh instance ---
cd "$CRUX_DIR"

if [[ ! -f "$PYTHON" ]]; then
    echo "ERROR: Python not found at $PYTHON"
    echo "Run: cd $CRUX_DIR && python -m venv .venv && .venv/Scripts/pip install -e ."
    exit 1
fi

if [[ ! -f "manage.py" ]]; then
    echo "ERROR: manage.py not found in $CRUX_DIR"
    exit 1
fi

# Config file — the single source of truth for this agent instance
CONFIG_FILE="${1:-$CRUX_DIR/agent_config.yaml}"

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

# Convert to Windows path for the batch launcher
WIN_CONFIG=$(cygpath -w "$CONFIG_FILE" 2>/dev/null || echo "$CONFIG_FILE")

# Write a temporary batch launcher that sets the env var and runs the daemon
cat > "$CRUX_DIR/_run.bat" << BEOF
@echo off
set AGENT_CONFIG_FILE=${WIN_CONFIG}
.venv\Scripts\python.exe -u manage.py runagent --mode full
BEOF

# Use PowerShell Start-Process for a truly detached Windows process
WIN_CRUX_DIR=$(cygpath -w "$CRUX_DIR" 2>/dev/null || echo "$CRUX_DIR")
WIN_LOG_DIR=$(cygpath -w "$(dirname "$LOG_FILE")" 2>/dev/null || dirname "$LOG_FILE")
powershell.exe -Command "Start-Process -FilePath '${WIN_CRUX_DIR}\_run.bat' -WorkingDirectory '${WIN_CRUX_DIR}' -RedirectStandardOutput '${WIN_LOG_DIR}\runagent.log' -RedirectStandardError '${WIN_LOG_DIR}\runagent_err.log' -WindowStyle Hidden" 2>/dev/null

# Write PID file for clean shutdown on next restart
powershell.exe -Command "
\$p = Get-Process python -ErrorAction SilentlyContinue | Where-Object { \$_.StartTime -gt (Get-Date).AddSeconds(-5) } | Select-Object -First 1
if (\$p) { Write-Output \$p.Id }
" 2>/dev/null | tr -d '\r' > "$PID_FILE"

echo "Started (log: $LOG_FILE, pid: $(cat "$PID_FILE" 2>/dev/null))"

# --- Verify ---
echo "Waiting 4 seconds for startup..."
sleep 4

# Verify via DB region ticks (brain running) and port 8088 (web up)
BRAIN_OK=$(cd "$CRUX_DIR" && .venv/Scripts/python manage.py shell -c "
from apps.brain.models import RegionState
from django.utils import timezone
now = timezone.now()
healthy = [r for r in RegionState.objects.all() if r.last_tick and (now - r.last_tick).total_seconds() < 120]
print(len(healthy))
" 2>/dev/null | tail -1)

WEB_OK=$(netstat -ano 2>/dev/null | grep -c ":8088.*LISTENING" || echo "0")
WEB_SSL_OK=$(netstat -ano 2>/dev/null | grep -c ":8443.*LISTENING" || echo "0")

if [[ "${BRAIN_OK:-0}" -gt 0 ]]; then
    echo "Brain is running (${BRAIN_OK} regions active)"
    if [[ "${WEB_OK:-0}" -gt 0 ]]; then
        echo "Web server is up on port 8088 (HTTP)"
    else
        echo "Web server not yet on 8088 (may still be starting)"
    fi
    if [[ "${WEB_SSL_OK:-0}" -gt 0 ]]; then
        echo "Web server is up on port 8443 (HTTPS)"
    elif [[ -f "$CRUX_DIR/certs/cert.pem" ]]; then
        echo "HTTPS not yet on 8443 (may still be starting)"
    fi
    echo "Log: $LOG_FILE"
else
    echo "FAILED — brain not responding. Last 20 lines of log:"
    tail -20 "$LOG_FILE" 2>/dev/null || echo "(no log output)"
    exit 1
fi
