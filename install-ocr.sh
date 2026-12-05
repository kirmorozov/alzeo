#!/usr/bin/env bash
# Install the OvisOCR3 lane: documents read on this box (PDFs, scans, photos), as text, tables and formulas, page by page, by an OCR
# model on the GPU beside the lane that serves, on a port of its own (30032) answering Mistral's /v1/ocr, which the keepalive
# proxy relays to it with the box's key, and the cockpit's OCR view (decisions 1653 to 1657 of Hasan, 2026-12-02).
#
#   ./install-ocr.sh                 first install, or update in place
#   ./install-ocr.sh --no-smoke      skip the proof at the end
#   ./install-ocr.sh --uninstall     remove the unit and its code (the model and the image kept, said)
#   ./install-ocr.sh --units-only    the unit and its code alone: no image, no model (install.sh, on demand)
#   ./install-ocr.sh --prepare       its image, its model and its PDF reader, with no sudo: the cockpit's
#                                    first Load runs it (./prepare-lane.sh ocr), idempotent
#   ./install-ocr.sh --fetch         its model and its PDF reader alone, with no sudo
#   ./install-ocr.sh --stage FILE    the unit for what the box holds, written to FILE with no sudo:
#                                    the tests read what a Load will start
#
# WHY A LANE BESIDE EVERY LANE. Reading a document while an agent works on it is the point (the OCR view's "Save for the
# agent"), and stopping the text lane for a scan would stop every client of the box. The model is small (0.8B), and its share
# of the GPU's memory is fixed by its unit (its weights and a KV cache of OCR_TOKENS tokens), so it starts beside the lane
# that serves when the box has the room (OCR_ROOM_GIB), and its unit's head refuses it otherwise, with the reason. What it
# holds, a text lane loaded after it does not get (docs/ocr-lane.md).
#
# WHY TWO HALVES. The engine is SGLang, in the image named below, serving the model on loopback. The front is this repo's
# ocr-server.py, standard library alone, on the host: it answers /v1/ocr in Mistral's shape, sends each page to the engine
# with the prompts the model was trained with (read in the model's own folder), and turns its answers into Markdown, tables,
# formulas and blocks placed on the page. A document's bytes are opened in a container of their own for each document
# (ocr_pages.py, pdfium for a PDF, Pillow for a picture), with no network, no right, an unprivileged user and its memory
# capped: what a crafted file can do there ends with that container, and the engine sees only the pictures it drew.
#
# WHY NO KEY AND LOOPBACK ONLY. The only door to it from the network is the proxy, which checks the box's key on /v1/ocr as
# on every client route. Programs on the box reach it directly on its port, with no key, as they do the embeddings lanes.
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=qwen38-ocr.service
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-ocr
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
# A 64 GB DGX Spark cannot hold this lane as measured (boxmem.py): never run beside Bolt's share of a 64 GB box, the rule of
# every lane never run there. Refused before anything is fetched; --uninstall still takes away what was put there.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits ocr || die "The OvisOCR3 lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/${BASH_SOURCE[0]##*/}" "$@"

# The pins, at column 0 like install.sh's. check-pins.sh and the cockpit read them here.
# ATH-MaaS's OvisOCR3 (Apache-2.0), 0.8B, a Qwen3.5 model with its vision encoder: Markdown, structured blocks with their place
# on the page, formulas in LaTeX, tables, and fields read by name. The weights and the tokenizer by their sha256, the small files
# by their git oid, read from the Hub's API at the pinned revision and from the files themselves (2026-12-02); the five prompts
# the front sends, from the model's own folder. The repository's Python (document_crosspage.py) is not fetched nor run.
OCR_MODEL="ATH-MaaS/OvisOCR3"
OCR_REV="5b252386ba615bd464a5a26597560eaba87dae5c"
OCR_TITLE="OvisOCR3"
OCR_SERVED="ovisocr3"
OCR_RECIPE="ovis"
OCR_FILES_PINNED=(
  "model.safetensors=aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600:1706030528"
  "tokenizer.json=5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42:12807982"
  "config.json=1a7c9746b1d0d102bb59bfeb4dcf2069d6ce799e:2908"
  "tokenizer_config.json=fae3ce993e07c092ad024dde45e592379fde91bb:16709"
  "vocab.json=0aa0ce0658d60ac4a5d609f4eadb0e8e43514176:6722759"
  "merges.txt=a494e019ca1502219fd0128658b979e5f05ae8e8:3353259"
  "chat_template.jinja=0ef09f214eaa6d9bca297988afc1454b5827b2c7:7755"
  "generation_config.json=ee48912a6865fa1fbd4c1886b318d6193283bedf:147"
  "preprocessor_config.json=2ea84a437d448ff71b08df68fdd949d5cc4ebb64:390"
  "video_preprocessor_config.json=3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe:385"
  "prompts/document_structured.txt=573ab264b0034c1a4e15a113ef800b3be1a01025:1110"
  "prompts/document_markdown.txt=96ab0d3161576c3393d53e2991956eebae2fa61c:512"
  "prompts/plain_ocr.txt=ac0cf5ae6fc6fcdd98804795e49525badc6012bb:419"
  "prompts/formula_recognition.txt=d141a9281e1e7add8660ece2a375f17e7938c4db:898"
  "prompts/kie_fields.txt=cf0a7eed6625e8bde17940267be185f47461c7ac:243"
)
# SGLang 1.0.0's image, by its digest: it serves the model (Qwen3_5ForConditionalGeneration), and its Python and Pillow run the
# drawing containers.
OCR_IMAGE="lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
# pypdfium2 (Apache-2.0 or BSD-3-Clause), the Python binding of PDFium (BSD-3-Clause), Chrome's PDF library: its wheel for
# aarch64 by its sha256 and its size, read from PyPI's API (2026-12-02). It is unpacked into a folder of its own, which the
# drawing containers mount read-only; nothing is installed in the image or on the host's Python.
PDF_WHEEL="pypdfium2-5.15.2-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"
PDF_WHEEL_URL="https://files.pythonhosted.org/packages/03/1f/7a18e64c50049dce8512239bcdb9f8469d0a0c352dd42ae85b6b01d143f8/$PDF_WHEEL"
PDF_WHEEL_SHA256="dd46e93c0c3a73f6cea8489baff6d77a5d0759dd53fbbce0aeb49c91830176fc"
PDF_WHEEL_SIZE=3887212
# The engine's share of the memory: --mem-fraction-static high enough that SGLang starts beside a lane that leaves it what it
# needs, and --max-total-tokens, the KV cache it allocates whatever is free: OCR_TOKENS tokens, OCR_PARALLEL pages read at
# once, each of OCR_CONTEXT tokens at the most (a page of 8.3 million pixels is about 8,100 tokens of picture).
# Measured on the reference box on 2026-12-02 at 12:34, beside the 27B then serving (docs/ocr-lane.md): the lane's own share,
# whatever serves beside, 10.7 GiB once ready beside it, 11.3 alone, and 12.4 at its peak, eight pages read at once.
OCR_FRACTION=0.88
OCR_TOKENS=131072
OCR_CONTEXT=32768
OCR_PARALLEL=8
# OCR_MEMORY: the engine container's cgroup cap, --memory and --memory-swap equal: its host memory (CUDA's allocations are not
#             counted there).
OCR_MEMORY=12g
# OCR_ROOM_GIB: what the box has to have available before the lane starts: what it takes at its peak, rounded up, and the 3 GiB
# under which the cockpit and the proxy stop the generations that run (MEM_FLOOR_GIB).
OCR_ROOM_GIB=16
# OCR_HOLDS_GIB: what the lane holds, GPU and host, rounded up: its unit's refusal beside a lane that leaves the box too little
# says it, and the cockpit's (BESIDE_HOLDS_GIB): its peak.
OCR_HOLDS_GIB=13
# OCR_AGAIN_GIB: what a start of systemd's own asks, after a death: what the lane holds, and the 3.
OCR_AGAIN_GIB=16
# OCR_CPUS: the drawing containers' cores, the ten A725 (lscpu: 0-4 and 10-14), never the X925 the engines' busy threads run on.
OCR_CPUS=0-4,10-14
# The model and the reader whole, 1.73 GB, rounded up: the room their fetch asks.
OCR_GB="2"
# The room the image's pull asks at its peak, in GiB, where the box lacks it: the 27B lane's image, the same digest
# (SGLang 1.0.0's: 38.5 GB unpacked, 16.8 GB to download, 51.6 GiB at the peak with the containerd store's copy,
# measured 2026-12-03), asked as install.sh counts it (DOCKER_NEED_GB) and prepare-lane.sh pulls it (pull_image 27b).
IMAGE_GB=54

# The lane's ports, read back from the installed unit (the unit is this lane's only record): the front's, whose line comes
# first in its ExecStart, and the engine's, after the front's --engine. The proxy and the cockpit read the front's there too
# (after ocr-server.py), so an OCR_PORT taken here is followed without telling them. No bind variable: without a key, this
# lane never listens beyond 127.0.0.1.
installed_flag(){  # $1 the flag (--port): the value the installed unit gives it first, the front's
  # shellcheck disable=SC2086
  { grep -hoE -- "$1 [^ \\\\']+" "$INSTALLED" 2>/dev/null || true; } | head -1 | awk '{print $2}'
}
PORT="${OCR_PORT:-$(installed_flag --port)}"; PORT="${PORT:-30032}"
ENGINE_PORT="${OCR_ENGINE_PORT:-$(installed_flag --engine | sed -n 's|^http://127\.0\.0\.1:||p')}"; ENGINE_PORT="${ENGINE_PORT:-30034}"
for p in "$PORT" "$ENGINE_PORT"; do case "$p" in ''|*[!0-9]*) die "OCR_PORT and OCR_ENGINE_PORT take a number, got: $p" ;; esac; done
[ "$PORT" != "$ENGINE_PORT" ] || die "OCR_PORT and OCR_ENGINE_PORT are both $PORT: the front and the engine need a port each"
# The Hugging Face cache the unit mounts, read the way the lanes beside it read theirs: this lane's own unit first, then the
# text lanes', so a box whose cache lives on another disk (docs/external-disk.md, HF_CACHE=...) keeps the model there.
TEXT_UNITS="${TEXT_UNITS:-$LANES_UNIT_DIR/qwen38-sglang.service $CONFIG_DIR/launch-flash.sh}"
HF_CACHE="${HF_CACHE:-$(unit_hf_cache "$INSTALLED" $TEXT_UNITS 2>/dev/null || true)}"; HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

# The files the unit's head checks, by their path in the snapshot.
check_files(){ local f; for f in "${OCR_FILES_PINNED[@]}"; do printf '%s ' "${f%%=*}"; done; }
# The lane's code, a copy of this repo's three files in a folder of its own named by their content: the unit names that
# folder, so an update that waits for the lane's Load leaves the code the unit in place runs as it was.
CODE_FILES=(ocr-server.py ocr_models.py ocr_pages.py)
CODE_DIR="$CONFIG_DIR/ocr/$(cd "$HERE" && cat "${CODE_FILES[@]}" | sha256sum | cut -c1-12)"
# The PDF reader, unpacked from its wheel into a folder named by the wheel's digest.
PDF_LIB="$CONFIG_DIR/ocr/pdfium-${PDF_WHEEL_SHA256:0:12}"
put_code(){
  local f
  mkdir -p "$CODE_DIR"
  for f in "${CODE_FILES[@]}"; do cmp -s "$HERE/$f" "$CODE_DIR/$f" || install -m 644 "$HERE/$f" "$CODE_DIR/$f"; done
  # the guard its unit runs before the engine starts (engine-preflight.sh, "beside"), as every engine lane's installer puts it
  cmp -s "$HERE/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh" \
    || install -m 755 "$HERE/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh"
  # the engine's compiled kernels: made here, the user's, before docker would make it root's
  mkdir -p "$CONFIG_DIR/ocr-cache"
}
running_code_dir(){  # the code folder the unit's process in service runs the front from: its MainPID's command line names it
  local pid arg
  pid="$(systemctl show -p MainPID --value "$UNIT" 2>/dev/null)" || return 0
  case "$pid" in ''|0|*[!0-9]*) return 0 ;; esac
  arg="$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -oE '[^[:space:]]*/ocr-server\.py' | head -1)" || return 0
  [ -n "$arg" ] || return 0
  printf '%s\n' "${arg%/ocr-server.py}"
}
drop_old_code(){  # the folders neither the unit in place nor the one that waits names, nor the one the front in service reads from
  local d running
  running="$(running_code_dir)"
  for d in "$CONFIG_DIR"/ocr/*/; do
    d="${d%/}"; [ -d "$d" ] && [ "$d" != "$CODE_DIR" ] && [ "$d" != "$PDF_LIB" ] && [ "$d" != "$running" ] || continue
    grep -qsF "$d/" "$INSTALLED" "$CONFIG_DIR/pending/$UNIT" || rm -rf "$d"
  done
}
missing_gb(){
  local f blob fsize miss=0 repo="$HF_CACHE/hub/models--${OCR_MODEL//\//--}"
  for f in "${OCR_FILES_PINNED[@]}"; do
    blob="$repo/blobs/${f##*=}"; blob="${blob%:*}"; fsize="${f##*:}"
    if [ ! -f "$blob" ] || [ "$(stat -c %s "$blob" 2>/dev/null || echo 0)" != "$fsize" ]; then
      miss=$(( miss + fsize ))
    fi
  done
  [ -f "$PDF_LIB/pypdfium2/__init__.py" ] || miss=$(( miss + PDF_WHEEL_SIZE * 3 ))
  echo $(( (miss + 999999999) / 1000000000 ))
}
fetch_model(){
  mkdir -p "$HF_CACHE"
  [ -z "${HF_TOKEN:-}" ] || export HF_TOKEN
  HF_HUB_DOWNLOAD_TIMEOUT=30 python3 -I "$HERE/gguf-fetch.py" "$HF_CACHE" "$OCR_MODEL" "$OCR_REV" "${OCR_FILES_PINNED[@]}" \
    || die "the model of $OCR_MODEL could not be fetched (the line above says why). Causes: no internet, Hugging Face throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
}
# The PDF reader: the wheel downloaded beside its folder, checked by its sha256 and its size before a byte of it is unpacked,
# unpacked into a folder of its own that takes its name only once whole.
fetch_pdf(){
  [ ! -f "$PDF_LIB/pypdfium2/__init__.py" ] || return 0
  local tmp sum
  mkdir -p "$CONFIG_DIR/ocr"
  tmp="$(mktemp -d "$CONFIG_DIR/ocr/.pdfium-XXXXXX")"
  curl -fsSL --retry 3 --max-time 300 -o "$tmp/$PDF_WHEEL" "$PDF_WHEEL_URL" \
    || { rm -rf "$tmp"; die "the PDF reader's wheel could not be downloaded from PyPI ($PDF_WHEEL_URL): no internet, or PyPI moved it. Re-running tries again."; }
  sum="$(sha256sum "$tmp/$PDF_WHEEL" | cut -c1-64)"
  if [ "$sum" != "$PDF_WHEEL_SHA256" ] || [ "$(stat -c %s "$tmp/$PDF_WHEEL")" != "$PDF_WHEEL_SIZE" ]; then
    rm -rf "$tmp"; die "the PDF reader's wheel is not the one pinned (sha256 $sum): nothing of it was unpacked."
  fi
  python3 -I -m zipfile -e "$tmp/$PDF_WHEEL" "$tmp/lib" || { rm -rf "$tmp"; die "the PDF reader's wheel could not be unpacked."; }
  [ -f "$tmp/lib/pypdfium2/__init__.py" ] || { rm -rf "$tmp"; die "the PDF reader's wheel holds no pypdfium2 package."; }
  chmod -R a+rX,go-w "$tmp/lib"
  rm -rf "$PDF_LIB"; mv "$tmp/lib" "$PDF_LIB"; rm -rf "$tmp"
  echo "the PDF reader is in $PDF_LIB"
}

if [ "$ACTION" = uninstall ]; then
  step "Removing the $OCR_TITLE lane"
  # The unit, and the boot with it: this lane never took the boot from the text lane (it runs beside it), so there is nothing
  # to give back; the text lane keeps the boot it has.
  if [ -f "$INSTALLED" ]; then
    sudo systemctl disable --now "$UNIT" 2>/dev/null || true
    sudo rm -f "$INSTALLED"; sudo systemctl daemon-reload
    echo "unit removed"
  fi
  unit_pending_clear "$INSTALLED"
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  pin_untag ocr
  rm -rf "${CONFIG_DIR:?}/ocr"
  # the engine's compiled kernels, written by its container as root: what a plain rm cannot remove is said
  rm -rf "${CONFIG_DIR:?}/ocr-cache" 2>/dev/null \
    || echo "NOTE: part of $CONFIG_DIR/ocr-cache is root's (the engine's compiled kernels): sudo rm -rf --one-file-system $CONFIG_DIR/ocr-cache"
  echo "the image stays until a docker image prune (docker rmi it yourself if nothing else uses it)"
  d="$HF_CACHE/hub/models--${OCR_MODEL//\//--}"
  [ -d "$d" ] && echo "the model is kept in $d ($(du -sh "$d" 2>/dev/null | cut -f1)); delete it yourself if you want the space"
  exit 0
fi

for f in "${CODE_FILES[@]}" ocr-check.py engine-preflight.sh "$UNIT.template"; do
  [ -f "$HERE/$f" ] || die "$f is missing next to this script (a partial copy?): run it from a whole clone of the repository."
done

# The unit, rendered for this box: written to $1.
render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$OCR_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__OCR_TITLE__|$OCR_TITLE|g" -e "s|__OCR_MODEL_DASH__|${OCR_MODEL//\//--}|g" -e "s|__OCR_REV__|$OCR_REV|g" \
      -e "s|__OCR_FILES__|$(check_files)|g" -e "s|__OCR_SERVED__|$OCR_SERVED|g" -e "s|__OCR_RECIPE__|$OCR_RECIPE|g" \
      -e "s|__OCR_PORT__|$PORT|g" -e "s|__OCR_ENGINE_PORT__|$ENGINE_PORT|g" \
      -e "s|__OCR_FRACTION__|$OCR_FRACTION|g" -e "s|__OCR_TOKENS__|$OCR_TOKENS|g" -e "s|__OCR_CONTEXT__|$OCR_CONTEXT|g" \
      -e "s|__OCR_PARALLEL__|$OCR_PARALLEL|g" -e "s|__OCR_MEMORY__|$OCR_MEMORY|g" \
      -e "s|__OCR_ROOM_GIB__|$OCR_ROOM_GIB|g" -e "s|__OCR_AGAIN_GIB__|$OCR_AGAIN_GIB|g" -e "s|__OCR_HOLDS_GIB__|$OCR_HOLDS_GIB|g" -e "s|__OCR_CPUS__|$OCR_CPUS|g" \
      -e "s|__OCR_CODE__|$CODE_DIR|g" -e "s|__OCR_PDF_LIB__|$PDF_LIB|g" \
      "$HERE/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The one part that needs root: the unit. A lane loaded on demand takes the new unit whenever
# it changes (lanes.sh's unit_put keeps the note for a serving lane).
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

# --stage: the unit for what the box holds, with no sudo.
if [ "$MODE" = stage ]; then
  render_unit "$STAGE_OUT"
  exit 0
fi

# The room the model and the reader need, checked before their first byte, and the fetch itself: what --fetch runs, and what
# --prepare runs after the image, so the cockpit's first Load poses what the unit's head will ask for.
fetch_with_room(){
  need_gb="$(missing_gb)"
  if [ "$need_gb" -gt 0 ]; then
    need_gib=$(( (need_gb * 1000000000 + 1073741823) / 1073741824 )); free_gib="$(free_gb_at "$HF_CACHE")"
    [ "${free_gib:-0}" -ge "$need_gib" ] \
      || die "${free_gib:-?} GiB free under HF_CACHE=$HF_CACHE, the model needs about $need_gib GiB more. Free some space first: nothing was downloaded."
  fi
  fetch_model
  fetch_pdf
}

if [ "$MODE" = fetch ]; then
  fetch_with_room
  exit 0
fi

step "1/4 Preflight ($OCR_MODEL @ ${OCR_REV:0:12})"
case "$(uname -m)" in aarch64|arm64) : ;; *) die "this lane is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m); the image, the model and the PDF reader come with the lane's first Load"
  install_service
  step "Done: the $OCR_TITLE lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on $OCR_TITLE in the Lanes view pulls its image (SGLang's, already there on a box"
  echo "               whose 27B lane runs it), fetches its model and its PDF reader (about $OCR_GB GB), then"
  echo "               enables it at boot and starts it"
  echo "  a terminal : ./install-ocr.sh --prepare   (the image, the model and the reader, no sudo)"
  exit 0
fi

step "2/4 Image (${OCR_IMAGE:0:40}...)"
if docker image inspect "$OCR_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  free_gib="$(free_gb_at "$DOCKER_ROOT")"
  [ "${free_gib:-0}" -ge "$IMAGE_GB" ] \
    || die "${free_gib:-?} GiB free under Docker's root ($DOCKER_ROOT), the image needs about $IMAGE_GB GiB. Free some space first: nothing was pulled."
  docker pull "$OCR_IMAGE" \
    || die "docker pull of $OCR_IMAGE failed. Causes: no internet, a Docker Hub rate limit (retry in a few minutes, or docker login), or the digest removed upstream."
fi
pin_tag ocr "$OCR_IMAGE"
unpin_stale ocr "$OCR_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "3/4 Model ($OCR_MODEL @ ${OCR_REV:0:12}, resumable) and PDF reader"
  fetch_with_room
  step "Done: the $OCR_TITLE lane's image, model and PDF reader are ready; its Load starts it"
  exit 0
fi

step "3/4 Model ($OCR_MODEL @ ${OCR_REV:0:12}, resumable) and PDF reader"
fetch_with_room

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "4/4 Proving it reads (a page of known text, drawn from a PDF, then the lane as it was)"
# This lane runs beside whichever lane serves: nothing is stopped for the proof, and the lane is left as it was found.
WAS_ACTIVE=0; systemctl is-active --quiet "$UNIT" 2>/dev/null && WAS_ACTIVE=1
KEEP=$WAS_ACTIVE
cleanup(){ rm -f "${RENDER:-}"; [ "$KEEP" -eq 1 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true; }
trap cleanup EXIT
# A lane that serves older files than the ones this run put in place restarts for the proof, so that the proof is of what this
# run installed (lanes.sh's lane_serves_older). Its files: the unit, its code, the reader and the model's.
SNAP="$HF_CACHE/hub/models--${OCR_MODEL//\//--}/snapshots/$OCR_REV"
PROVE_FILES=("$INSTALLED" "${CODE_FILES[@]/#/$CODE_DIR/}" "$PDF_LIB/pypdfium2/__init__.py" "$CONFIG_DIR/engine-preflight.sh")
for f in "${OCR_FILES_PINNED[@]}"; do PROVE_FILES+=("$SNAP/${f%%=*}"); done
if [ "$WAS_ACTIVE" -eq 1 ] && lane_serves_older "$UNIT" "${PROVE_FILES[@]}"; then
  echo "the lane runs older files than the ones installed now (its unit, its code, its reader or its model): it restarts to prove these"
  sudo systemctl restart "$UNIT"
elif [ "$WAS_ACTIVE" -eq 0 ]; then
  sudo systemctl start "$UNIT"
fi
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
r0="$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')"
ready=0
for i in $(seq 1 90); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  if [ "$(systemctl is-active "$UNIT" || true)" = failed ] \
     || [ "$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')" -gt "${r0:-0}" ]; then
    { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40
    die "the lane died while starting; the journal above says why."
  fi
  [ $((i % 10)) -eq 0 ] && echo "  still loading... ($((i * 4)) s)"
  sleep 4
done
[ "$ready" -eq 1 ] || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40; die "the lane did not answer /health within 6 min. The journal above says why."; }
echo "up after ~$(( (i - 1) * 4 )) s"
python3 -I "$HERE/ocr-check.py" "http://127.0.0.1:$PORT" \
  || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -20; die "the lane did not read the page as written (the lines above): it is installed, and not proved."; }

step "Done: the $OCR_TITLE lane is installed and proved it reads, on 127.0.0.1:$PORT"
echo "  the cockpit : its OCR view (drop PDFs, scans or photos)"
echo "  through the proxy: POST /v1/ocr on :30001 with the box's key (docs/ocr-lane.md)"
if [ "$KEEP" -eq 1 ]; then
  echo "  it is running, and stays running"
else
  echo "  start/stop : sudo systemctl start $UNIT   (and stop; its Load from the cockpit starts it and enables it at boot)"
fi
