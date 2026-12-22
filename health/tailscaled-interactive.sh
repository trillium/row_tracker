#!/bin/bash
# Give tailscaled's launch daemon ProcessType Interactive, and reload it so launchd uses it.
#
#   sudo health/tailscaled-interactive.sh          add the key and reload tailscaled
#   sudo health/tailscaled-interactive.sh --undo   take the key out and reload tailscaled
#
# `tailscaled install-system-daemon` writes a plist with no ProcessType, so launchd runs
# tailscaled as a standard daemon, throttled to priority 20. Every link of the rowing chain
# on the bridge's computer crosses tailscaled: the camera pages' frames, the camera hub's
# bridge feed (even on the same computer: traffic to its own tailnet address goes through
# tailscaled) and Caddy's copy of the feed. With crew builds, simulators and VMs pushing the
# load past 500, tailscaled waited behind them for a core and frames reached the hub 14 to
# 100 s late. Interactive runs it at the normal priority, 31.
#
# Running the installer again (after a Tailscale upgrade, say) rewrites the plist without the
# key; `row health` then names it on its tailnet line. The reload restarts tailscaled, so this
# computer's tailnet connections drop for a few seconds: run it between rows.
set -euo pipefail

LABEL=com.tailscale.tailscaled
PLIST=/Library/LaunchDaemons/$LABEL.plist
PB=/usr/libexec/PlistBuddy

case "${1:-}" in
  "") want="interactive (4)" ;;
  --undo) want="daemon (3)" ;;
  *) echo "usage: sudo $0 [--undo]" >&2; exit 2 ;;
esac
if [ "$(id -u)" -ne 0 ]; then
  echo "run it as root: sudo $0 ${1:-}" >&2
  exit 2
fi
if [ ! -f "$PLIST" ]; then
  echo "no $PLIST: this computer's tailscaled is not the launch daemon kind" >&2
  exit 1
fi

spawn_type() {
  launchctl print "system/$LABEL" 2>/dev/null | awk -F' = ' '$1 ~ /^[[:space:]]*spawn type$/ {print $2; exit}'
}

if [ "$want" = "interactive (4)" ]; then
  if [ "$("$PB" -c "Print :ProcessType" "$PLIST" 2>/dev/null)" != Interactive ]; then
    "$PB" -c "Delete :ProcessType" "$PLIST" 2>/dev/null || true
    "$PB" -c "Add :ProcessType string Interactive" "$PLIST"
  fi
else
  "$PB" -c "Delete :ProcessType" "$PLIST" 2>/dev/null || true
fi
plutil -lint -s "$PLIST"

if [ "$(spawn_type)" = "$want" ]; then
  echo "tailscaled already runs as $want"
  exit 0
fi

# launchd reads ProcessType only when it loads a job, so a kickstart would keep the old class.
launchctl bootout "system/$LABEL" 2>/dev/null || true
# A bootstrap while launchd still holds the old job fails with "5: Input/output error".
for _ in $(seq 100); do
  launchctl print "system/$LABEL" >/dev/null 2>&1 || break
  sleep 0.1
done
launchctl bootstrap system "$PLIST"

got=$(spawn_type)
if [ "$got" != "$want" ]; then
  echo "launchd runs tailscaled as ${got:-nothing}, not $want" >&2
  exit 1
fi
pid=$(launchctl print "system/$LABEL" | awk -F' = ' '$1 ~ /^[[:space:]]*pid$/ {print $2; exit}')
echo "tailscaled runs as $got, pid $pid at priority $(ps -o pri= -p "$pid" | tr -d ' ')"
cli=$(command -v tailscale || true)
[ -n "$cli" ] || exit 0
state=""
for _ in $(seq 60); do
  state=$("$cli" status --json 2>/dev/null |
    /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin).get("BackendState",""))' 2>/dev/null || true)
  [ "$state" = Running ] && break
  sleep 1
done
echo "tailnet: ${state:-not answering}"
[ "$state" = Running ]
