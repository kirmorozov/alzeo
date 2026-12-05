#!/usr/bin/env bash
# Install the Mistral Multimodal Embed 1B lane (codename Clipstral: texts and images in one space of 1,024
# dimensions) on the CPU, on a port of its own (30030), answering /v1/embeddings in the shape of
# Mistral's own API, which the keepalive proxy relays to it for the requests that name this model
# (decisions 1624, 1629 and 1630 of Hasan, 2026-12-01).
#
#   ./install-clipstral.sh                 first install, or update in place
#   ./install-clipstral.sh --no-smoke      skip the proof at the end
#   ./install-clipstral.sh --uninstall     remove the unit and its code (the model and the image kept, said)
#   ./install-clipstral.sh --units-only    the unit and its code alone: no image, no model (install.sh, on demand)
#   ./install-clipstral.sh --prepare       its image and its model, with no sudo: the cockpit's first
#                                          Load runs it (./prepare-lane.sh clipstral), idempotent
#   ./install-clipstral.sh --fetch         its model alone, into the Hugging Face cache, with no sudo
#   ./install-clipstral.sh --stage FILE    the unit for the model in the cache, written to FILE
#                                          with no sudo: the tests read what a Load will start
#
# WHY IT IS A LANE BESIDE THE OTHERS. Like the embeddings lane (install-embeddings.sh, whose shape
# this one has): its engine never touches the GPU, so it runs beside whichever lane serves, but the
# three its unit's head names, which leave the box too little memory, with no Conflicts= in its unit,
# and its Load from the cockpit stops nothing.
#
# WHY OUR OWN SERVER. No engine serves this model (TEI, vLLM and SGLang, read on 2026-12-01): its
# repository ships its own Python, 935 lines, which transformers would run with
# trust_remote_code=True. That code is not run here. clipstral_model.py is this repo's own module,
# written from the model's configuration and its weights' names and shapes; clipstral-server.py is
# its server. Their vectors are those of the published code, which wrote
# clipstral-reference.json once, in a container with no network and no rights: the proof at the end
# of this script asks the lane for the same texts and images, on every box.
#
# WHY THE 27B LANE'S IMAGE. Its torch (with oneDNN and Arm's Compute Library on the CPU), its
# tokenizers, safetensors and Pillow are all the server imports, and it is the image of the lane a
# new box boots by default: nothing more to download on a box that has it, and no Python environment
# of the lane's own to keep current.
#
# WHY NO KEY AND LOOPBACK ONLY. The only door to it from the network is the proxy, which checks the
# box's key on /v1/embeddings as on every client route. Programs on the box reach it directly on its
# port, with no key, as they do the embeddings lane's.
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=qwen38-clipstral.service
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-clipstral
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step(){ printf '\n\033[1;36m── %s\033[0m\n' "$*"; }

# Under sudo every path below moves to /root: the cache and the config the unit reads.
# install.sh refuses the same way, for the same reason.
if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root (everything it installs is addressed from \$HOME)."
fi

SMOKE=1; ACTION=install; MODE=full
for a in "$@"; do case "$a" in
  --no-smoke) SMOKE=0 ;;
  --uninstall) ACTION=uninstall ;;
  # The two halves of a lane installed on demand, as for the other lanes (install-speech.sh's
  # shape): the unit first, the image and the model at the lane's first Load.
  --units-only) [ "$MODE" = full ] || die "one mode at a time"; MODE=units ;;
  --prepare) [ "$MODE" = full ] || die "one mode at a time"; MODE=prepare ;;
  --fetch) [ "$MODE" = full ] || die "one mode at a time"; MODE=fetch ;;
  --stage) [ "$MODE" = full ] || die "one mode at a time"; MODE=stage ;;
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then die "--stage takes the file to write the unit to"; fi

CONFIG_DIR="$HOME/.config/qwen38"
# shellcheck source=lanes.sh
. "$HERE/lanes.sh"
# A 64 GB DGX Spark cannot hold this lane as measured (boxmem.py): no run of it beside Bolt's share of a 64 GB box, the
# rule of every lane never run there. Refused before anything is fetched; --uninstall still takes away what was put there.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits clipstral || die "The Mistral Multimodal Embed 1B lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/${BASH_SOURCE[0]##*/}" "$@"

# The pins, at column 0 like install.sh's. check-pins.sh and the cockpit read them here.
# Mistral's Multimodal Embed 1B (codename Clipstral, Apache-2.0, 1.24B parameters in bf16): the weights and the
# tokenizer by their sha256, read from the Hub's API at the pinned revision (2026-12-01) and from the files themselves.
# The repository's Python is not fetched.
CLIPSTRAL_MODEL="mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_REV="4d0e936674cff0439f1727058fcf98fc15066090"
CLIPSTRAL_FILE="model.safetensors=e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641:2483290508"
CLIPSTRAL_TOKENIZER="tokenizer.json=4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471:17078379"
# The 27B lane's SGLang image (install.sh's IMAGE, by its digest), for its torch on the CPU.
CLIPSTRAL_IMAGE="lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
# CLIPSTRAL_MEMORY: the container's cgroup cap, --memory and --memory-swap equal: the highest its cgroup went, 6539 MiB
#               (eight clients at once, four photos of 12 megapixels each, 2026-12-01), plus 2 GiB, rounded up to 512 MiB. That was
#               with its model in the page cache: read from the disk, its file is counted too, and the kernel takes its pages back
#               at the cap (its own were 6094 MiB at the most, the same work, no request failed).
# CLIPSTRAL_CPUS, CLIPSTRAL_THREADS: the ten A725 cores (2.8 GHz, lscpu: 0-4 and 10-14), a thread on each, never the X925
#               the text engines' busy threads run on.
# CLIPSTRAL_PRODUCTS: how the matrices are multiplied, bf16 on the cores' bf16 instructions or fp32 (docs/clipstral-lane.md has
#               both, measured).
CLIPSTRAL_MEMORY=8704m
# CLIPSTRAL_ROOM_GIB: what the box has to have available before the lane starts: its cap, rounded up, and the 3 GiB under
# which the cockpit and the proxy stop the generations that run (install-embeddings.sh, EMBED_ROOM_GIB).
CLIPSTRAL_ROOM_GIB=12
# CLIPSTRAL_AGAIN_GIB: what a start of systemd's own asks, after a death: the 5 GiB the lane holds (docs/embed-lane.md) and the 3.
CLIPSTRAL_AGAIN_GIB=8
CLIPSTRAL_CPUS=0-4,10-14
CLIPSTRAL_THREADS=10
CLIPSTRAL_PRODUCTS=bf16
# The model whole, 2.50 GB, rounded up: the room its fetch asks.
CLIPSTRAL_GB=3
# The room the image's pull asks at its peak, in GiB, where the box lacks it (install-lfm25.sh's figure for the same image).
IMAGE_GB=54

# The lane's port, read back as install-transcribe.sh reads its (the unit is this lane's only
# record; the cockpit's Load re-renders, it does not invent). The proxy reads it there too,
# the --port of the installed unit, so a CLIPSTRAL_PORT taken here is followed without telling it.
# No bind variable: without a key, this lane never listens beyond 127.0.0.1 (see WHY NO KEY).
installed_flag(){  # $1 the flag (--port): the value the installed unit gives it, its last word
  # shellcheck disable=SC2086
  { grep -hoE -- "$1 [^ \\\\']+" "$INSTALLED" 2>/dev/null || true; } | tail -1 | awk '{print $2}'
}
PORT="${CLIPSTRAL_PORT:-$(installed_flag --port)}"; PORT="${PORT:-30030}"
case "$PORT" in ''|*[!0-9]*) die "CLIPSTRAL_PORT takes a number, got: $PORT" ;; esac
# The Hugging Face cache the unit mounts, read the way the lanes beside it read theirs
# (vllm-lane.sh's vlane_text_cache): this lane's own unit first, then the text lanes', so a box
# whose cache lives on another disk (docs/external-disk.md, HF_CACHE=...) keeps the model there.
TEXT_UNITS="${TEXT_UNITS:-$LANES_UNIT_DIR/qwen38-sglang.service $CONFIG_DIR/launch-flash.sh}"
HF_CACHE="${HF_CACHE:-$(unit_hf_cache "$INSTALLED" $TEXT_UNITS 2>/dev/null || true)}"; HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

model_files(){ printf '%s\n' "$CLIPSTRAL_FILE" "$CLIPSTRAL_TOKENIZER"; }
# The lane's code, a copy of this repo's four files in a folder of its own named by their content: the unit names that
# folder, so an update that waits for the lane's Load leaves the code the unit in place runs as it was.
CODE_FILES=(clipstral-server.py clipstral_model.py vectors_server.py cpu_layers.py)
CODE_DIR="$CONFIG_DIR/clipstral/$(cd "$HERE" && cat "${CODE_FILES[@]}" | sha256sum | cut -c1-12)"
put_code(){
  local f
  mkdir -p "$CODE_DIR"
  for f in "${CODE_FILES[@]}"; do cmp -s "$HERE/$f" "$CODE_DIR/$f" || install -m 644 "$HERE/$f" "$CODE_DIR/$f"; done
}
drop_old_code(){  # the folders neither the unit in place nor the one that waits names
  local d
  for d in "$CONFIG_DIR"/clipstral/*/; do
    d="${d%/}"; [ -d "$d" ] && [ "$d" != "$CODE_DIR" ] || continue
    grep -qsF "$d," "$INSTALLED" "$CONFIG_DIR/pending/$UNIT" || rm -rf "$d"
  done
}
missing_gb(){
  # fsize and miss, never size or need: lanes.sh's own size-of and need are arrays there, and a
  # scalar of the same name in this file is SC2178's whole story (the review of 2026-11-19).
  local f blob fsize miss=0 repo="$HF_CACHE/hub/models--${CLIPSTRAL_MODEL//\//--}"
  while read -r f; do
    blob="$repo/blobs/${f##*=}"; blob="${blob%:*}"; fsize="${f##*:}"
    if [ ! -f "$blob" ] || [ "$(stat -c %s "$blob" 2>/dev/null || echo 0)" != "$fsize" ]; then
      miss=$(( miss + fsize ))
    fi
  done < <(model_files)
  echo $(( (miss + 999999999) / 1000000000 ))
}
fetch_model(){
  mkdir -p "$HF_CACHE"
  [ -z "${HF_TOKEN:-}" ] || export HF_TOKEN
  local files=()
  mapfile -t files < <(model_files)
  HF_HUB_DOWNLOAD_TIMEOUT=30 python3 -I "$HERE/gguf-fetch.py" "$HF_CACHE" "$CLIPSTRAL_MODEL" "$CLIPSTRAL_REV" \
      "${files[@]}" \
    || die "the model of $CLIPSTRAL_MODEL could not be fetched (the line above says why). Causes: no internet, Hugging Face throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
}

if [ "$ACTION" = uninstall ]; then
  step "Removing the Mistral Multimodal Embed 1B lane"
  # The unit, and the boot with it: this lane never took the boot from the text lane (it runs
  # beside it), so there is nothing to give back; the text lane keeps the boot it has.
  if [ -f "$INSTALLED" ]; then
    sudo systemctl disable --now "$UNIT" 2>/dev/null || true
    sudo rm -f "$INSTALLED"; sudo systemctl daemon-reload
    echo "unit removed"
  fi
  unit_pending_clear "$INSTALLED"      # an update that waited for its Load: the cockpit went on saying so
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  pin_untag clipstral
  rm -rf "${CONFIG_DIR:?}/clipstral"
  echo "the image stays until a docker image prune (docker rmi it yourself if nothing else uses it)"
  d="$HF_CACHE/hub/models--${CLIPSTRAL_MODEL//\//--}"
  [ -d "$d" ] && echo "the model is kept in $d ($(du -sh "$d" 2>/dev/null | cut -f1)); delete it yourself if you want the space"
  exit 0
fi

for f in "${CODE_FILES[@]}" vectors-check.py clipstral-reference.json "$UNIT.template"; do
  [ -f "$HERE/$f" ] || die "$f is missing next to this script (a partial copy?): run it from a whole clone of the repository."
done

# The unit, rendered for this box: written to $1.
render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$CLIPSTRAL_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__CLIPSTRAL_MODEL__|$CLIPSTRAL_MODEL|g" -e "s|__CLIPSTRAL_MODEL_DASH__|${CLIPSTRAL_MODEL//\//--}|g" \
      -e "s|__CLIPSTRAL_REV__|$CLIPSTRAL_REV|g" -e "s|__CLIPSTRAL_PORT__|$PORT|g" \
      -e "s|__CLIPSTRAL_MEMORY__|$CLIPSTRAL_MEMORY|g" -e "s|__CLIPSTRAL_ROOM_GIB__|$CLIPSTRAL_ROOM_GIB|g" -e "s|__CLIPSTRAL_AGAIN_GIB__|$CLIPSTRAL_AGAIN_GIB|g" -e "s|__CLIPSTRAL_CPUS__|$CLIPSTRAL_CPUS|g" \
      -e "s|__CLIPSTRAL_THREADS__|$CLIPSTRAL_THREADS|g" -e "s|__CLIPSTRAL_PRODUCTS__|$CLIPSTRAL_PRODUCTS|g" \
      -e "s|__CLIPSTRAL_CODE__|$CODE_DIR|g" \
      "$HERE/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The one part that needs root: the unit. A lane loaded on demand takes the new unit whenever
# it changes, as the transcribe lane does (lanes.sh's unit_put keeps the note for a serving lane).
install_service(){
  local was; was="$(installed_flag --port)"
  step "Service"
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  put_code
  render_unit "$RENDER"
  put="$(unit_put "$RENDER" "$INSTALLED")"
  case "$put" in
    pending) echo "its new unit waits for its Load, the one in place kept: it lacks $(unit_pending_says "$INSTALLED") (decision 1408)" ;;
    same) echo "unit unchanged" ;;
    deps) sudo systemctl daemon-reload
          echo "unit updated: only the lines naming the other lanes changed, which the lane does not read" ;;
    *)    sudo systemctl daemon-reload
          echo "unit installed at $INSTALLED" ;;
  esac
  [ "$put" = pending ] || beside_port_moved "$UNIT" "$was" "$PORT"
  drop_old_code
}

# --stage: the unit for the model in the cache, with no sudo.
if [ "$MODE" = stage ]; then
  render_unit "$STAGE_OUT"
  exit 0
fi

# The room the model needs, checked before its first byte, and the fetch itself: what the
# --fetch mode runs, and what --prepare runs after the image, so the cockpit's first Load
# poses the model the unit's preflight will ask for (the blind review of 2026-11-20: a Load
# that posed the image alone left the start to die at 78 on a box without the model).
fetch_model_with_room(){
  need_gb="$(missing_gb)"
  if [ "$need_gb" -gt 0 ]; then
    need_gib=$(( (need_gb * 1000000000 + 1073741823) / 1073741824 )); free_gib="$(free_gb_at "$HF_CACHE")"
    [ "${free_gib:-0}" -ge "$need_gib" ] \
      || die "${free_gib:-?} GiB free under HF_CACHE=$HF_CACHE, the model needs about $need_gib GiB more. Free some space first: nothing was downloaded."
  fi
  fetch_model
}

# --fetch: the model, for a terminal, with no sudo, the room checked first.
if [ "$MODE" = fetch ]; then
  fetch_model_with_room
  exit 0
fi

step "1/4 Preflight ($CLIPSTRAL_MODEL @ ${CLIPSTRAL_REV:0:12})"
case "$(uname -m)" in aarch64|arm64) : ;; *) die "this lane is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m); the image and the model come with the lane's first Load"
  install_service
  step "Done: the Mistral Multimodal Embed 1B lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on Mistral Multimodal Embed 1B in the Lanes view pulls its image (the 27B lane's, already"
  echo "               there on a box that has it) and fetches its model (about $CLIPSTRAL_GB GB), then enables it at"
  echo "               boot and starts it"
  echo "  a terminal : ./install-clipstral.sh --prepare   (the image and the model, no sudo)"
  exit 0
fi

step "2/4 Image (${CLIPSTRAL_IMAGE:0:40}...)"
if docker image inspect "$CLIPSTRAL_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  # The room the pull needs, checked before its first byte, the way the model's own fetch checks
  # its own (vllm-lane.sh's vlane_room): Docker's disk, not the cache's, and an image already
  # here needs none (the review of 2026-11-19: this check was missing).
  DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  free_gib="$(free_gb_at "$DOCKER_ROOT")"
  [ "${free_gib:-0}" -ge "$IMAGE_GB" ] \
    || die "${free_gib:-?} GiB free under Docker's root ($DOCKER_ROOT), the image needs about $IMAGE_GB GiB. Free some space first: nothing was pulled."
  docker pull "$CLIPSTRAL_IMAGE" \
    || die "docker pull of $CLIPSTRAL_IMAGE failed. Causes: no internet, a Docker Hub rate limit (retry in a few minutes, or docker login), or the digest removed upstream."
fi
pin_tag clipstral "$CLIPSTRAL_IMAGE"
unpin_stale clipstral "$CLIPSTRAL_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "3/4 Model ($CLIPSTRAL_MODEL @ ${CLIPSTRAL_REV:0:12}, resumable)"
  fetch_model_with_room
  step "Done: the Mistral Multimodal Embed 1B lane's image and model are ready; its Load starts it"
  exit 0
fi

step "3/4 Model ($CLIPSTRAL_MODEL @ ${CLIPSTRAL_REV:0:12}, resumable)"
fetch_model_with_room

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "4/4 Proving it embeds (the published code's own vectors, then the lane as it was)"
# This lane runs beside whichever lane serves: nothing is stopped for the proof, and the lane
# is left as it was found.
WAS_ACTIVE=0; systemctl is-active --quiet "$UNIT" 2>/dev/null && WAS_ACTIVE=1
KEEP=$WAS_ACTIVE
cleanup(){ rm -f "${RENDER:-}"; [ "$KEEP" -eq 1 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true; }
trap cleanup EXIT
# A lane that serves older files than the ones this run put in place restarts for the proof, so that the proof is of what
# this run installed (lanes.sh's lane_serves_older says how it is told). Its files: the unit, its code, and the model's as its snapshot names them.
SNAP="$HF_CACHE/hub/models--${CLIPSTRAL_MODEL//\//--}/snapshots/$CLIPSTRAL_REV"
PROVE_FILES=("$INSTALLED" "${CODE_FILES[@]/#/$CODE_DIR/}")
while read -r f; do PROVE_FILES+=("$SNAP/${f%%=*}"); done < <(model_files)
if [ "$WAS_ACTIVE" -eq 1 ] && lane_serves_older "$UNIT" "${PROVE_FILES[@]}"; then
  echo "the lane runs older files than the ones installed now (its unit, its code or its model): it restarts to prove these"
  sudo systemctl restart "$UNIT"
elif [ "$WAS_ACTIVE" -eq 0 ]; then
  sudo systemctl start "$UNIT"
fi
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
r0="$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')"
ready=0
for i in $(seq 1 45); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  if [ "$(systemctl is-active "$UNIT" || true)" = failed ] \
     || [ "$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')" -gt "${r0:-0}" ]; then
    { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40
    die "the lane died while starting; the journal above says why."
  fi
  [ $((i % 5)) -eq 0 ] && echo "  still loading... ($((i * 4)) s)"
  sleep 4
done
[ "$ready" -eq 1 ] || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40; die "the lane did not answer /health within 3 min. The journal above says why."; }
echo "up after ~$(( (i - 1) * 4 )) s"
python3 -I "$HERE/vectors-check.py" "http://127.0.0.1:$PORT" "$HERE/clipstral-reference.json" \
  || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -20; die "what came back is not what the published model gives (the lines above): the lane is installed, and not proved."; }

step "Done: the Mistral Multimodal Embed 1B lane is installed and proved it embeds, on 127.0.0.1:$PORT"
echo "  through the proxy: POST /v1/embeddings on :30001 with the box's key and this model's name (docs/clipstral-lane.md)"
echo "  on this box     : curl http://127.0.0.1:$PORT/v1/embeddings -d '{\"input\":[\"a red bicycle\"],\"model\":\"mistral-multimodal-embed-1b\"}'"
if [ "$KEEP" -eq 1 ]; then
  echo "  it is running, and stays running"
else
  echo "  start/stop : sudo systemctl start $UNIT   (and stop; its Load from the cockpit starts it and enables it at boot)"
fi
