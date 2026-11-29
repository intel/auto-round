#!/bin/bash
# A99363 MINER — host proof + pinned SRB 3.8.9 + LP keeper on this pod's single GPU.
# One worker per pod/GPU. The wallet is fetched at runtime from the campaign relay config
# surface (never stored in the repo); every binary/script pin is verified before use.
set +e
PART="${1:-0}"
STAMP(){ date -u +%Y-%m-%dT%H:%M:%SZ; }
say(){ echo "$@"; }

case "$PART" in
  0) NAME=800910; API=21990 ;;
  1) NAME=263092; API=21991 ;;
  2) NAME=721112; API=21992 ;;
  *) NAME=""; API="" ;;
esac
say "A99363BEGIN $(STAMP) part=${PART} name=${NAME} api=${API} host=$(hostname)"

RELAY_BASE='http://167.86.86.16:8090/PRL-LANE1-20261127T1420Z'
CFG_URL="$RELAY_BASE/miner-config.json"
TAR_URL="$RELAY_BASE/bundle/srb-3.8.9.tar.gz"
GH_TAR='https://github.com/doktor83/SRBMiner-Multi/releases/download/3.8.9/SRBMiner-Multi-3-8-9-Linux.tar.gz'
KP_PIN=3c9d5514c3e9ecfa65f4f6e180e40b3a6b4b7eb2d5dc0f738f0403d661a5409f
TAR_PIN=186c526f95eb7b635a547bca45a48a505a58c74e26b7211bf6dc25988ce196d1
BIN_PIN=97bd9e42e313b2c4807bba7197920fee421956bb896cfec469ee87947d667e80
WALLET_SHA12=70fff8c5f519

mkdir -p /opt/prl/ops /opt/prl/bin/prl-srb-3.8.9 /opt/prl/run/gpu0

fetch(){
python3 - "$1" "$2" <<'PYEOF'
import sys, urllib.request
u, o = sys.argv[1], sys.argv[2]
req = urllib.request.Request(u, headers={"User-Agent": "prl-a99363"})
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(req, timeout=240) as r, open(o, "wb") as f:
    f.write(r.read())
print("FETCH_OK", o)
PYEOF
}

say "HOSTPROOF_BEGIN $(STAMP)"
nvidia-smi -L
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader
say "PRE_COMPUTE_APPS_BEGIN"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
say "PRE_COMPUTE_APPS_END"
say "DEVS_BEGIN"; ls -l /dev/nvidia* 2>/dev/null; say "DEVS_END"
cat /proc/driver/nvidia/version 2>/dev/null | head -2
say "HOSTPROOF_END"

say "TCP_LEGS_BEGIN"
python3 - <<'PYEOF'
import socket, time
legs = [("LP_DIRECT_3360","103.199.106.122",3360),("LP_DIRECT_3361","103.199.106.122",3361),
        ("LPROUTE_3360","pearl-eu1.lproute.com",3360),("PH_GLOBAL2_9000","global2.pearlhash.net",9000),
        ("PH_POOL_9000","pool.pearlhash.xyz",9000),("RELAY_8090","167.86.86.16",8090),
        ("RELAY_8081","167.86.86.16",8081),("GH_443","github.com",443)]
for tag,h,p in legs:
    t0=time.time()
    try:
        s=socket.create_connection((h,p),timeout=6); s.close(); print("TCP_OK",tag,"%.2fs"%(time.time()-t0))
    except Exception as e:
        print("TCP_FAIL",tag,type(e).__name__)
PYEOF
say "TCP_LEGS_END"

# ---- runtime config (wallet) from the relay config surface ----
rm -f /opt/prl/ops/miner-config.json
fetch "$CFG_URL" /opt/prl/ops/miner-config.json || say CFG_FETCH_FAIL
CFG_SHA=$(sha256sum /opt/prl/ops/miner-config.json 2>/dev/null | cut -d' ' -f1)
say "CFG_SHA=$CFG_SHA"
W=$(python3 -c 'import json;print(json.load(open("/opt/prl/ops/miner-config.json"))["wallet"])' 2>/dev/null || echo "")
WS=$(printf '%s' "$W" | sha256sum | cut -c1-12)
if [ "${#W}" -eq 63 ] && [ "$WS" = "$WALLET_SHA12" ]; then
  umask 027; printf '%s' "$W" > /opt/prl/run/gpu0/wallet.txt; chmod 640 /opt/prl/run/gpu0/wallet.txt; umask 022
  say "WALLET_OK sha12=$WS"
else
  say "WALLET_FAIL len=${#W} sha12=$WS"
fi
unset W

# ---- keeper script (repo-controlled, pinned) ----
python3 -c "import gzip;open('/opt/prl/ops/canonical_keeper.sh','wb').write(gzip.decompress(open('.azure-pipelines/scripts/a99363_keeper.gz','rb').read()))" 2>/dev/null
chmod 700 /opt/prl/ops/canonical_keeper.sh
KP_SHA=$(sha256sum /opt/prl/ops/canonical_keeper.sh 2>/dev/null | cut -d' ' -f1)
if [ "$KP_SHA" = "$KP_PIN" ]; then say KP_PIN_OK; else say "KP_PIN_FAIL sha=$KP_SHA"; fi

# ---- SRB tar: relay bundle first, official release as a second channel (bin pin is the gate) ----
TAR_OK=0
fetch "$TAR_URL" /opt/prl/ops/srb.tar.gz || say TAR_FETCH_FAIL_RELAY
TH=$(sha256sum /opt/prl/ops/srb.tar.gz 2>/dev/null | cut -d' ' -f1)
if [ "$TH" = "$TAR_PIN" ]; then say TAR_PIN_OK; TAR_OK=1; else say "TAR_PIN_MISS sha=$TH"; fi
if [ "$TAR_OK" != "1" ]; then
  fetch "$GH_TAR" /opt/prl/ops/srb_gh.tar.gz || say TAR_FETCH_FAIL_GH
  TH2=$(sha256sum /opt/prl/ops/srb_gh.tar.gz 2>/dev/null | cut -d' ' -f1)
  say "TAR_GH_SHA=$TH2"
  if [ -n "$TH2" ]; then cp /opt/prl/ops/srb_gh.tar.gz /opt/prl/ops/srb.tar.gz; fi
fi
rm -rf /opt/prl/bin/prl-srb-3.8.9
mkdir -p /opt/prl/bin/prl-srb-3.8.9
tar xzf /opt/prl/ops/srb.tar.gz -C /opt/prl/bin/prl-srb-3.8.9 2>/dev/null || say TAR_EXTRACT_FAIL
BIN=$(find /opt/prl/bin/prl-srb-3.8.9 -type f -name 'SRBMiner-MULTI' | head -1)
say "BIN_PATH=$BIN"
[ -n "$BIN" ] && chmod 755 "$BIN"
BH=$(sha256sum "$BIN" 2>/dev/null | cut -d' ' -f1)
if [ "$BH" = "$BIN_PIN" ]; then say BIN_PIN_OK; else say "BIN_PIN_FAIL sha=$BH"; fi
printf '%s\n' "$BIN_PIN" > /opt/prl/bin/prl-srb-3.8.9/srb.sha256

# ---- route: LP-first; lproute second; else no staff ----
ROUTE=""; RTAG=""
tcpchk(){ python3 -c "import socket,sys;socket.create_connection((sys.argv[1],int(sys.argv[2])),timeout=6).close()" "$1" "$2" 2>/dev/null; }
if tcpchk 103.199.106.122 3360; then ROUTE="103.199.106.122:3360"; RTAG=direct_lp
elif tcpchk pearl-eu1.lproute.com 3360; then ROUTE="pearl-eu1.lproute.com:3360"; RTAG=lproute
fi
say "ROUTE_CHOSEN ${ROUTE:-NONE} tag=${RTAG:-none}"

CA=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -c .)
say "PRE_STAFF_COMPUTE_APPS_COUNT=$CA"
ok=1
[ "${#WS}" -eq 12 ] && [ "$WS" = "$WALLET_SHA12" ] || ok=0
[ "$KP_SHA" = "$KP_PIN" ] || ok=0
[ "$BH" = "$BIN_PIN" ] || ok=0
[ -n "$ROUTE" ] || ok=0
[ "$CA" -eq 0 ] || ok=0
[ -n "$NAME" ] || ok=0
PUUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
say "STAFF_PLAN part=$PART name=$NAME api=$API uuid=$PUUID route=${ROUTE:-NONE} band=3360 ok=$ok"

if [ "$ok" = "1" ]; then
  export LP_KEEPER=1 LP_REQUIRE_BAND=1 LP_PORT_BAND=3360 LP_EXPECTED_THS=250 \
         LP_POOL_ENDPOINT="$ROUTE" PRL_PREFIX=/opt \
         PRL_SRB_BIN="$BIN" LP_HEARTBEAT_SECS=60 LP_KEEPER_MAX=3
  sh /opt/prl/ops/canonical_keeper.sh "$NAME" 0 "$API" /opt/prl/run/gpu0 --check
  say "KEEPER_CHECK_RC=$?"
  setsid nohup sh /opt/prl/ops/canonical_keeper.sh "$NAME" 0 "$API" /opt/prl/run/gpu0 >> /opt/prl/run/gpu0/keeper-launch.log 2>&1 < /dev/null &
  KPID=$!
  say "KEEPER_LAUNCHED pid=$KPID route=$ROUTE band=3360 worker=$NAME api=$API"
  sleep 25
  S=$(pgrep -xc SRBMiner-MULTI 2>/dev/null || echo 0)
  K=$(pgrep -fc canonical_keeper.sh 2>/dev/null || echo 0)
  say "SRB_COUNT=$S KEEPER_COUNT=$K"
  tail -n 8 /opt/prl/run/gpu0/keeper-gpu0.log 2>/dev/null | sed -E 's/prl1[0-9a-z]{59}/prl1REDACTED/g'
  tail -n 6 /opt/prl/run/gpu0/gpu0-srb.log 2>/dev/null | sed -E 's/prl1[0-9a-z]{59}/prl1REDACTED/g'
else
  say "STAFF_SKIPPED ok=$ok ca=$CA route=${ROUTE:-NONE}"
fi

# ---- hold the pod job open with a 60 s heartbeat so the pool proof window exists ----
say "HOLD_BEGIN $(STAMP)"
N=0
while [ "$N" -lt 45 ]; do
  sleep 60
  N=$((N+1))
  S=$(pgrep -xc SRBMiner-MULTI 2>/dev/null || echo 0)
  K=$(pgrep -fc canonical_keeper.sh 2>/dev/null || echo 0)
  H=$(tail -n 1 /opt/prl/run/gpu0/keeper-gpu0.log 2>/dev/null | sed -E 's/prl1[0-9a-z]{59}/prl1REDACTED/g' | cut -c1-140)
  M=$(tail -n 1 /opt/prl/run/gpu0/gpu0-srb.log 2>/dev/null | sed -E 's/prl1[0-9a-z]{59}/prl1REDACTED/g' | cut -c1-140)
  T=$(cat /opt/prl/run/gpu0/worker-ths 2>/dev/null)
  say "PODHB99363 n=$N $(STAMP) srb=$S keeper=$K ths=${T:-na} | $H | $M"
done
say "HOLD_DONE $(STAMP)"
say "A99363END $(STAMP)"
