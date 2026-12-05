#!/usr/bin/env bash
# Install the Alzeo cockpit as a systemd service. Idempotent, and safe to run alone.
# Since v1.12 install.sh runs this as its step 10/10, so a plain install leaves a
# cockpit you can open; --no-cockpit is how you opt out of that.
# Installs: qwen38-dashboard.service (DASH_BIND:DASH_PORT) and the narrow sudoers
# allowlist for the unit start/stop/restart buttons and the GPU clock cap.
# DASH_BIND defaults to 127.0.0.1 on a first install (install.sh passes the box's
# tailnet address instead when it has one, so the page opens from a laptop). Set it to reach the cockpit
# from another machine, e.g. DASH_BIND=0.0.0.0 (every interface) or
# DASH_BIND=<tailscale ip> (that interface only). The API key is the only gate, so
# keep it on a private network: a Tailscale tailnet or a LAN you trust, never the
# open internet. Whatever it is, the cockpit and the agent relay answer on the box's own
# 127.0.0.1 too (its screen, an SSH tunnel), since v1.59.1.
# A re-run keeps what the installed unit says (bind, port, agent relay) unless the
# variable is set again: an upgrade must never flip a cockpit back to loopback.
# The Agent tab's relay (DASH_AGENT_PORT, DASH_AGENT_BIND, DASH_AGENT_UPSTREAM) is
# normally set by dashboard/install-agent.sh, which calls this script.
# Remote access behind a reverse proxy (dashboard/proxy.md): DASH_MAGIC_SECRET (kept
# in a 0600 file the unit reads, never in the unit itself), DASH_MAGIC_HEADER,
# DASH_PROXY_PORT (the dedicated header-only listener the proxy points at),
# DASH_PROXY_OPEN (1 = that listener temporarily answers without the header, for
# wiring the proxy up; close with 0), DASH_PUBLIC_URL and DASH_AGENT_PUBLIC_URL
# (public URLs, CSP only).
# The sudoers file is validated with visudo -c BEFORE it lands, from a temp
# path, so a broken render can never brick sudo.
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$HERE")"
UNIT=qwen38-dashboard.service
INSTALLED="/etc/systemd/system/$UNIT"
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# As root, every path below moves to /root and what is rendered names root: the
# cockpit would run as root, on /root's key, with the allowlist handed to root, and
# keep a 0.0.0.0 bind (found in review, 2026-09-24). install.sh and install-image.sh refuse the same way;
# ALLOW_ROOT=1 is for a box whose only login is root.
if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root: it calls sudo itself for the steps that need it${SUDO_USER:+ (your login is $SUDO_USER: drop the sudo)}."
fi

# What the installed unit says, so a re-run without variables changes nothing.
installed(){ { grep -m1 -E "^Environment=$1=" "$INSTALLED" 2>/dev/null || true; } | cut -d= -f3-; }
PORT="${DASH_PORT:-$(installed COCKPIT_PORT)}"; PORT="${PORT:-30090}"
BIND="${DASH_BIND:-$(installed COCKPIT_BIND)}"; BIND="${BIND:-127.0.0.1}"
AGENT_PORT="${DASH_AGENT_PORT:-$(installed COCKPIT_AGENT_PORT)}"; AGENT_PORT="${AGENT_PORT:-0}"
AGENT_BIND="${DASH_AGENT_BIND:-$(installed COCKPIT_AGENT_BIND)}"; AGENT_BIND="${AGENT_BIND:-tailscale}"
AGENT_UPSTREAM="${DASH_AGENT_UPSTREAM:-$(installed COCKPIT_AGENT_UPSTREAM)}"; AGENT_UPSTREAM="${AGENT_UPSTREAM:-http://127.0.0.1:4096}"
# Remote access behind a reverse proxy (dashboard/proxy.md). The secret itself is not
# kept in the unit (world-readable): DASH_MAGIC_SECRET lands in a 0600 file the unit
# reads, and a re-run without it keeps the installed one, as the bind and port above.
MAGIC_HEADER="${DASH_MAGIC_HEADER:-$(installed COCKPIT_MAGIC_HEADER)}"; MAGIC_HEADER="${MAGIC_HEADER:-X-Alzeo-Auth}"
PUBLIC_URL="${DASH_PUBLIC_URL:-$(installed COCKPIT_PUBLIC_URL)}"; PUBLIC_URL="${PUBLIC_URL:-}"
AGENT_PUBLIC_URL="${DASH_AGENT_PUBLIC_URL:-$(installed COCKPIT_AGENT_PUBLIC_URL)}"; AGENT_PUBLIC_URL="${AGENT_PUBLIC_URL:-}"
PROXY_PORT="${DASH_PROXY_PORT:-$(installed COCKPIT_PROXY_PORT)}"; PROXY_PORT="${PROXY_PORT:-0}"
PROXY_OPEN="${DASH_PROXY_OPEN:-$(installed COCKPIT_PROXY_OPEN)}"; PROXY_OPEN="${PROXY_OPEN:-0}"
[[ "$PROXY_OPEN" =~ ^[01]$ ]] || die "DASH_PROXY_OPEN must be 0 or 1 (got '$PROXY_OPEN')"
[[ "$PROXY_PORT" =~ ^[0-9]+$ ]] || die "DASH_PROXY_PORT must be a number (got '$PROXY_PORT')"
if [ "$PROXY_PORT" != "0" ]; then
  [ "$PROXY_PORT" != "$PORT" ] || die "the proxy listener cannot share the cockpit port $PORT"
  [ "$PROXY_PORT" != "$AGENT_PORT" ] || die "the proxy listener cannot share the agent relay port $AGENT_PORT"
fi
[[ "$MAGIC_HEADER" =~ ^[A-Za-z0-9._-]+$ ]] || die "DASH_MAGIC_HEADER must be a plain header name, letters digits . _ - (got '$MAGIC_HEADER')"
url_ok(){ [ -z "$1" ] || [[ "$1" =~ ^https?://[^[:space:]|]+$ ]] || die "$2 must be a full http(s):// URL or empty (got '$1')"; }
url_ok "$PUBLIC_URL" DASH_PUBLIC_URL
url_ok "$AGENT_PUBLIC_URL" DASH_AGENT_PUBLIC_URL
[[ "$PORT" =~ ^[0-9]+$ ]] || die "DASH_PORT must be a number (got '$PORT')"
[[ "$AGENT_PORT" =~ ^[0-9]+$ ]] || die "DASH_AGENT_PORT must be a number (got '$AGENT_PORT')"
[ "$AGENT_PORT" != "$PORT" ] || die "the agent relay cannot share the cockpit port $PORT"
case "$BIND$AGENT_BIND$AGENT_UPSTREAM" in *'|'*|*' '*) die "bind and upstream values must not contain spaces or |" ;; esac
# The cockpit's two servers speak IPv4: DASH_BIND=:: made the unit fail at every start and
# systemd restart it forever (found in review, 2026-09-24). 0.0.0.0 is every interface.
ipv4(){ [[ "$1" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] || return 1
        local o; for o in "${BASH_REMATCH[@]:1}"; do [ "$o" -le 255 ] || return 1; done; }
ipv4 "$BIND" || die "DASH_BIND takes an IPv4 address, 0.0.0.0 for every interface (got '$BIND'): the cockpit does not serve IPv6"
# the relay's address, or several with a comma between (the tailnet's and a LAN's)
bad_agent_bind(){ die "DASH_AGENT_BIND takes an IPv4 address or 'tailscale', or several with a comma between (got '$AGENT_BIND'): the relay serves no IPv6 address but the box's own ::1"; }
case ",$AGENT_BIND," in *,,*) bad_agent_bind ;; esac
IFS=, read -r -a AGENT_BINDS <<< "$AGENT_BIND"
for a in "${AGENT_BINDS[@]}"; do [ "$a" = "tailscale" ] || ipv4 "$a" || bad_agent_bind; done

# The health probe below dials the box's own loopback, where the cockpit always answers: its
# configured address may not be there yet (Tailscale down), and the cockpit takes it when it is.
PROBE=127.0.0.1

command -v python3 >/dev/null || die "python3 required"
for f in cockpit.py agent_relay.py; do
  python3 - "$HERE/$f" <<'EOF' || die "$f does not parse"
import ast, sys
ast.parse(open(sys.argv[1]).read())
EOF
done

# True (0) when a service has to be restarted to run what is on disk: it is not running, or
# it started before the last change of one of the files it reads (see install.sh).
stale_since(){
  local unit="$1" started f; shift
  [ "$(systemctl show -p ActiveState --value "$unit" 2>/dev/null)" = "active" ] || return 0
  started="$(systemctl show -p ExecMainStartTimestamp --value --timestamp=unix "$unit" 2>/dev/null | tr -dc '0-9')"
  [ -n "$started" ] || return 0
  for f in "$@"; do
    [ -e "$f" ] && [ "$(stat -L -c %Y "$f")" -gt "$started" ] && return 0
  done
  return 1
}

# The proxy secret (dashboard/proxy.md): a 0600 file the unit reads with
# EnvironmentFile, because unit files are world-readable. Set again it replaces the
# installed one; unset on a re-run keeps what is there, like every other setting.
DASH_ENV_FILE="$HOME/.config/qwen38/dashboard.env"
if [ -n "${DASH_MAGIC_SECRET:-}" ]; then
  [[ "$DASH_MAGIC_SECRET" != *$'\n'* ]] || die "DASH_MAGIC_SECRET must be a single line"
  mkdir -p "$HOME/.config/qwen38"
  TMP_ENV="$(mktemp "$HOME/.config/qwen38/.dashboard.env.XXXXXX")"
  # keep any other KEY=VALUE lines the file holds, replace only the secret
  { { grep -v '^COCKPIT_MAGIC_SECRET=' "$DASH_ENV_FILE" 2>/dev/null || true; }
    printf 'COCKPIT_MAGIC_SECRET=%s\n' "$DASH_MAGIC_SECRET"; } > "$TMP_ENV"
  chmod 600 "$TMP_ENV"
  mv "$TMP_ENV" "$DASH_ENV_FILE"
fi

TMP_UNIT="$(mktemp)"
# removed however this ends: a die, or a failed install under set -e, between here and the rm
# below left the rendered unit in /tmp, once for every test run that took such a path (2026-10-03)
trap 'rm -f "$TMP_UNIT"' EXIT
sed -e "s|__PORT__|$PORT|g" -e "s|__BIND__|$BIND|g" -e "s|__USER__|$(id -un)|g" \
    -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__REPO_DIR__|$REPO_DIR|g" \
    -e "s|__HOME__|$HOME|g" \
    -e "s|__AGENT_PORT__|$AGENT_PORT|g" -e "s|__AGENT_BIND__|$AGENT_BIND|g" \
    -e "s|__AGENT_UPSTREAM__|$AGENT_UPSTREAM|g" \
    -e "s|__MAGIC_HEADER__|$MAGIC_HEADER|g" \
    -e "s|__PROXY_PORT__|$PROXY_PORT|g" -e "s|__PROXY_OPEN__|$PROXY_OPEN|g" \
    -e "s|__PUBLIC_URL__|${PUBLIC_URL//&/\\&}|g" -e "s|__AGENT_PUBLIC_URL__|${AGENT_PUBLIC_URL//&/\\&}|g" \
    "$HERE/qwen38-dashboard.service.template" > "$TMP_UNIT"
grep -q '__[A-Z][A-Z0-9_]*__' "$TMP_UNIT" && die "unsubstituted placeholder in unit"
DASH_CHANGED=0
cmp -s "$TMP_UNIT" "$INSTALLED" || { sudo install -m 644 "$TMP_UNIT" "$INSTALLED"; DASH_CHANGED=1; }
rm -f "$TMP_UNIT"

TMP_SUDO="$(mktemp)"
trap 'rm -f "$TMP_UNIT" "$TMP_SUDO"' EXIT
# read-only forensics wrapper (scheduler stack dump), referenced by the sudoers line below
sudo install -m 755 "$HERE/pyspy-scheduler.sh" /usr/local/bin/qwen38-pyspy-scheduler
sed -e "s|__USER__|$(id -un)|g" -e "s|__HOME__|$HOME|g" "$HERE/sudoers-cockpit.template" > "$TMP_SUDO"
sudo visudo -c -f "$TMP_SUDO" >/dev/null || die "sudoers render failed visudo check, NOT installed"
sudo install -m 440 "$TMP_SUDO" /etc/sudoers.d/qwen38-cockpit; rm -f "$TMP_SUDO"

sudo systemctl daemon-reload
sudo systemctl enable --now "$UNIT"
# enable --now leaves an already running unit alone, so a re-run with a changed
# port or bind would report success while the old process kept the old socket:
# restarted then, or when the code it imported at start changed since. Not
# otherwise: a restart drops every open page and the Agent tab's connection, and
# a run that changed nothing did it twice, install.sh then install-agent.sh (36
# cockpit starts on the reference box on 2026-09-23; found in review, 2026-09-24).
# CHANGELOG.md is read at start too: the release the page names is its first heading,
# and an update that changed only the page's static files and that file left the
# cockpit naming the release before (v1.19.0 on a box updated to v1.20.0, 2026-10-01).
# engine-inputs.py, oc-merge-limits.py (with oc-permissions.py, its relay's too) and conformity.py too: the cockpit loads them once (what
# an update owes the serving engine, the opencode limits, the box against what its clone
# recommends), and a change to one alone left the old code in memory (found in review, 2026-10-17).
# And the proxy's unit, whose ports the cockpit reads at its start (PORT=, PROXY_PORT=).
if [ "$DASH_CHANGED" -eq 1 ] || stale_since "$UNIT" "$HERE"/*.py "$REPO_DIR/oc-fit-limits.py" "$REPO_DIR/oc-merge-limits.py" "$REPO_DIR/oc-permissions.py" "$REPO_DIR/engine-inputs.py" "$REPO_DIR/conformity.py" "$REPO_DIR/boxmem.py" "$REPO_DIR/lane_registry.py" "$REPO_DIR/CHANGELOG.md" /etc/systemd/system/qwen38-keepalive.service "$DASH_ENV_FILE"; then
  sudo systemctl try-restart "$UNIT"
fi
for _ in $(seq 1 15); do
  curl -s -m 2 "http://$PROBE:$PORT/api/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -s -m 2 "http://$PROBE:$PORT/api/health" >/dev/null 2>&1 \
  || die "cockpit did not come up (journalctl -u $UNIT -n 30)"
# DASH_QUIET=1: install-agent.sh runs this again right after install.sh did, only to add
# the relay, and the whole summary came out twice at the end of every install. The relay
# line and the key warning are the news; the rest was just printed.
QUIET="${DASH_QUIET:-0}"
case "$BIND" in
  0.0.0.0|127.0.0.1) [ "$QUIET" = "1" ] || echo "Alzeo cockpit: http://$PROBE:$PORT (login = the API key)" ;;
  *) [ "$QUIET" = "1" ] || echo "Alzeo cockpit: http://$BIND:$PORT, and http://localhost:$PORT on the box's own screen (login = the API key)"
     curl -s -m 2 "http://$BIND:$PORT/api/health" >/dev/null 2>&1 \
       || echo "NOTE: it does not answer on $BIND yet, and takes that address as soon as the box has it (Tailscale up?): journalctl -u $UNIT -n 5" ;;
esac
if [ "$BIND" != "127.0.0.1" ] && [ "$BIND" != "localhost" ] && [ "$BIND" != "::1" ]; then
  [ "$QUIET" = "1" ] || echo "Bound to $BIND: reachable from other machines. The API key is the only gate."
  [ -s "$HOME/.config/qwen38/api-key" ] \
    || echo "WARNING: $HOME/.config/qwen38/api-key is missing or empty, so nobody can log in."
fi
if [ "$AGENT_PORT" != "0" ]; then
  echo "Agent relay: $AGENT_BIND:$AGENT_PORT and this box's 127.0.0.1 -> $AGENT_UPSTREAM (Agent view; a cockpit session is required)"
fi
# A GPU clock cap the cockpit keeps (its Machine view) is lifted once the cockpit is stopped and before its
# sudoers lines go: left, it held until the next reboot, with nothing left to say it. The line looks for the
# file when it is run, not when it is printed: a cap chosen after this install is lifted too, and a cap set by
# hand outside the cockpit is left alone.
GPU_CAP_FILE="$HOME/.config/qwen38/cockpit-gpu-clock.json"
REMOVE="sudo systemctl disable --now $UNIT; [ -f $GPU_CAP_FILE ] && sudo /usr/bin/nvidia-smi -rgc; rm -f $GPU_CAP_FILE; sudo rm -f $INSTALLED /etc/sudoers.d/qwen38-cockpit /usr/local/bin/qwen38-pyspy-scheduler"
[ -f /etc/systemd/system/opencode-web.service ] && REMOVE="$REMOVE; sudo systemctl disable --now opencode-web.service; sudo rm -f /etc/systemd/system/opencode-web.service"
[ "$QUIET" = "1" ] || echo "Remove with: $REMOVE"
