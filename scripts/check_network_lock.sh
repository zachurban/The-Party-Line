#!/usr/bin/env bash
# Prove the systemd network lock works (sudo). Runs probes in a transient unit with the
# installed cellmate.service's own IPAddressDeny/IPAddressAllow, as the service user:
#   - llama-server on 127.0.0.1 must answer;
#   - a DNS lookup and an outbound HTTPS connection must fail;
#   - `cellmate chat` must get a reply from the model.
# usage: scripts/check_network_lock.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DENY=$(systemctl show -p IPAddressDeny --value cellmate)
ALLOW=$(systemctl show -p IPAddressAllow --value cellmate)
[ -n "$DENY" ] || { echo "cellmate.service has no IPAddressDeny; run ./scripts/install.sh first"; exit 1; }
echo "cellmate.service: IPAddressDeny=$DENY IPAddressAllow=$ALLOW"
run() { sudo systemd-run --quiet --wait --pipe --collect --uid="$USER" --working-directory="$PWD" \
          -p IPAddressDeny="$DENY" -p IPAddressAllow="$ALLOW" "$@"; }
run .venv/bin/python - <<'PY'
import socket, httpx
from cellmate.netlock import outbound_blocked
def attempt(name, fn):
    try:
        fn(); print(f"  [!!] {name}: SUCCEEDED (should have failed)")
    except Exception as e:
        print(f"  [ok] {name}: blocked ({type(e).__name__}: {e})")
r = httpx.get("http://127.0.0.1:8080/health", timeout=5)
print(f"  [{'ok' if r.status_code == 200 else '!!'}] llama-server on 127.0.0.1: HTTP {r.status_code}")
attempt("DNS lookup of huggingface.co", lambda: socket.getaddrinfo("huggingface.co", 443))
attempt("HTTPS to 1.1.1.1", lambda: socket.create_connection(("1.1.1.1", 443), timeout=5))
print(f"  [{'ok' if outbound_blocked() else '!!'}] Cellmate's own lock check reports: {'on' if outbound_blocked() else 'OFF'}")
PY
echo "  cellmate chat inside the lock (one turn; memory off, nothing saved):"
T=$(mktemp -d /dev/shm/netlock.XXXX) || exit 1
mkdir -p "${T:?}/config"
sed -e 's/^mode = "summaries".*/mode = "off"/' -e "s#^system_prompt = \"assets/#system_prompt = \"$PWD/assets/#" \
    -e "s#^voice = \"models/#voice = \"$PWD/models/#" -e "s#^data_dir = \"var\"#data_dir = \"${T:?}/var\"#" \
    config/cellmate.toml > "${T:?}/config/cellmate.toml"
chmod -R a+rX "${T:?}"
printf 'Hi.\n/hangup\n' | run .venv/bin/cellmate -c "${T:?}/config/cellmate.toml" chat 2>&1 \
  | grep -E '^(Cellmate|You):' | sed 's/^/    /'
rm -rf "${T:?}"
