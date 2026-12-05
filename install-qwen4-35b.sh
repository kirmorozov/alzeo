#!/usr/bin/env bash
# Install the Qwen4 35B-A3B lane: Qwen's Qwen4-35B-A3B (a mixture of experts, 35B with 3B active per token, a window of
# 1,048,576 tokens; text, images and video in, text out), in RadixArk's NVFP4 of it with RadixArk's DFlash2 draft, served
# by SGLang on the text lanes' port behind the proxy and its key. Idempotent, and safe to run alone.
#
#   ./install-qwen4-35b.sh                 first install, or update in place
#   ./install-qwen4-35b.sh --no-smoke      skip the proof at the end
#   ./install-qwen4-35b.sh --uninstall     remove the unit (the checkpoint and the image kept, said)
#   ./install-qwen4-35b.sh --units-only    the unit alone: no image, no checkpoint (install.sh, on demand)
#   ./install-qwen4-35b.sh --prepare       its image, pulled with no sudo: the cockpit's first Load
#                                          runs it (./prepare-lane.sh qwen4-35b)
#   ./install-qwen4-35b.sh --stage FILE    the unit for this box, written to FILE with no sudo:
#                                          switch-model.sh qwen4-35b installs FILE, once it has fetched the
#                                          checkpoint in the lane's image
#
# install.sh runs this on every plain install, like the other lanes; ./install.sh --no-qwen4-35b leaves it out of the
# run that passes it. It takes 47.7 GB of weights (the checkpoint, Qwen's tokenizer inside it, and its 0.8 GB draft) and
# an SGLang image of its own (37.8 GB unpacked); when the disk does not have the room, this refuses before downloading
# anything.
#
# WHY SGLANG, AND THIS IMAGE. Qwen4 is in no SGLang release yet: SGLang's cookbook serves it from the lmsysorg/sglang:qwen4
# image, pinned here by the digest of its arm64 build, with the cookbook's DGX Spark recipe (docs/qwen4-35b-lane.md says
# each flag and what the reference box measured with it), and Qwen's card names SGLang first among the engines for it.
# The weights are RadixArk's NVFP4 (the routed experts in NVFP4, everything else as Qwen published it), the checkpoint
# the cookbook's DGX Spark recipe names, and RadixArk's DFlash2 draft, the one of the recipe's DFlash2 arm. The checkpoint
# carries Qwen's tokenizer code as RadixArk copied it from Qwen's repository (the path the cookbook and Qwen's card
# recommend): it renders a conversation as Qwen's own does, and refuses an argument it does not know, which SGLang never
# passes it (it hands Qwen4's tokenizer its three thinking arguments alone).
#
# ONE ENGINE AT A TIME. The unit says so with Conflicts=: starting it stops whichever lane serves, and starting
# another lane stops it.
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=qwen38-qwen4-35b.service
# where systemd reads the units, the one variable lanes.sh and vllm-lane.sh read the other units by
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-qwen4-35b
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step(){ printf '\n\033[1;36m── %s\033[0m\n' "$*"; }

# Under sudo every path below moves to /root: the cache, the config and the key the unit
# reads. install.sh refuses the same way, for the same reason.
if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root (everything it installs is addressed from \$HOME)."
fi

SMOKE=1; ACTION=install; MODE=full
for a in "$@"; do case "$a" in
  --no-smoke) SMOKE=0 ;;
  --uninstall) ACTION=uninstall ;;
  # The two halves of a lane installed on demand, as for the other lanes: --units-only puts in what needs root (the
  # unit, its start scripts) and nothing heavy, and --prepare pulls the lane's image as the user, with no sudo, when
  # the cockpit first loads the lane. The checkpoint comes with that Load's switch, as for any Load.
  --units-only) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install: one at a time"; MODE=units ;;
  --prepare) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install: one at a time"; MODE=prepare ;;
  --stage) [ "$MODE" = full ] || die "--stage is a mode of its own"; MODE=stage ;;
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then die "--stage takes the file to write the unit to"; fi

CONFIG_DIR="$HOME/.config/qwen38"
# the text lane the box comes back to, one record shared with switch-model.sh (lanes.sh)
# shellcheck source=lanes.sh
. "$HERE/lanes.sh"
# A 64 GB DGX Spark cannot hold this lane as measured (boxmem.py): its weights alone take 44.7 GiB once loaded on a 128 GB
# box, and no 64 GB run was made. Refused there before anything is fetched; --uninstall still takes away what was put.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits qwen4-35b || die "The Qwen4 35B-A3B lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/${BASH_SOURCE[0]##*/}" "$@"
# what the SGLang lanes' installers share: the engine's cache and port, the uninstall, the service, the preflight
# and the room, the fetch, the proof (most of it vllm-lane.sh's)
# shellcheck source=sglang-lane.sh
. "$HERE/sglang-lane.sh"
VLANE=qwen4-35b; VLANE_SHORT="Qwen4 35B-A3B"

# The pins, at column 0 like install.sh's. switch-model.sh, check-pins.sh and the cockpit read them here.
# The image SGLang's cookbook serves Qwen4 with (lmsysorg/sglang:qwen4), by the digest of its arm64 build, the one the
# reference box ran it on (2026-12-04): SGLang 0.5.24.dev1+gcd1dc28, transformers 5.19.0, torch 2.14.1 on CUDA 13.0.
QWEN4_35B_IMAGE="lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf"
# RadixArk's NVFP4 of Qwen4-35B-A3B (Apache-2.0), at the revision measured on 2026-12-04: the routed experts of the 40
# layers in NVFP4, the n-gram table in FP8, everything else (attention, the shared experts, the vision tower, the MTP
# head, which this lane leaves unused: its draft is RadixArk's DFlash2) as Qwen published it.
QWEN4_35B_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
QWEN4_35B_REV="7d83fac3c8f038eebf69d6373e332853fb5001a7"
# RadixArk's DFlash2 draft for it (395M parameters in BF16, five layers that read the target's layers 19, 23, 27, 31 and
# 35; its card), the draft SGLang's cookbook gives Qwen4-35B-A3B, at the revision measured on 2026-12-04.
QWEN4_35B_DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
QWEN4_35B_DRAFT_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
# The two repositories at these revisions, 46,920,516,696 and 790,333,844 bytes (their files on the reference box and
# the Hub's API, 2026-12-04), 47.71 GB (10^9 bytes) together, rounded up: the room their fetch asks.
QWEN4_35B_GB="48"
LOCAL_IMAGE="$QWEN4_35B_IMAGE"
MODEL="$QWEN4_35B_REPO"; MODEL_REV="$QWEN4_35B_REV"; WEIGHTS_GB="$QWEN4_35B_GB"
# Its pull at its peak: 37.8 GB unpacked (docker image inspect on the reference box) and 16.3 GB to download (its arm64
# build on Docker Hub, read 2026-12-04), which the containerd image store (Docker 29's default on a new install) keeps
# beside it, 50.4 GiB; ceil(x 1.02) + 1 as df -BG rounds up (install-lfm3.sh counts its image so).
IMAGE_GB=53

# The text lanes' cache and port: this lane is one of them for the proxy (vllm-lane.sh).
vlane_engine_env "${QWEN4_35B_PORT:-}"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Qwen4 35B-A3B lane"
  vlane_uninstall_unit
  vlane_uninstall_clients
  slane_uninstall_runtime "$QWEN4_35B_REPO" "$QWEN4_35B_DRAFT_REPO"
  exit 0
fi

# The unit, rendered for this box: written to $1.
render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$QWEN4_35B_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__MODEL__|$QWEN4_35B_REPO|g" -e "s|__REV__|$QWEN4_35B_REV|g" \
      -e "s|__TOKENIZER__|/root/.cache/huggingface/hub/models--${QWEN4_35B_REPO//\//--}/snapshots/$QWEN4_35B_REV|g" \
      -e "s|__DRAFT__|$QWEN4_35B_DRAFT_REPO|g" -e "s|__DRAFT_REV__|$QWEN4_35B_DRAFT_REV|g" \
      -e "s|__ENGINE_BIND__|$ENGINE_BIND|g" -e "s|__PORT__|$PORT|g" \
      "$HERE/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The lane's caches, made as this user so that docker does not make them as root when it mounts them: the kernels
# SGLang, FlashInfer and Triton compile and tune at the engine's first start (/root/.cache/sglang in the container),
# kept from one start to the next, and the tokenizer's code transformers copies (HF_MODULES_CACHE).
QWEN4_35B_CACHES=("$CONFIG_DIR/$VLANE-cache" "$CONFIG_DIR/$VLANE-cache/sglang" "$CONFIG_DIR/$VLANE-cache/hf_modules")

# Step 4, the one part that needs root: the unit and its start scripts. A function, since a lane installed on
# demand (--units-only) takes it straight after the preflight.
install_service(){
  step "4/5 Service"
  slane_service_files "${QWEN4_35B_CACHES[@]}"
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  render_unit "$RENDER"
  vlane_put_unit "$RENDER"
  # Installed, not switched to: the lane this box serves stays the lane it serves.
  echo "installed as a lane of its own. Switch to it like any lane:"
  echo "  the cockpit: Load on Qwen4 35B-A3B in the Lanes view"
  echo "  a terminal : ./switch-model.sh qwen4-35b, then the commands it prints"
}

# The checkpoint and the draft, in the lane's image (vllm-lane.sh's fetch, ckpt-fetch.py), both pinned as refs/main: the
# unit names each revision, runs with HF_HUB_OFFLINE=1, and SGLang's speculative hook reads the draft's config by its
# name, through refs/main, which a download by commit never writes (as the Liquid AI LFM2.5 24B-A2B lane's draft).
fetch_files(){
  vlane_fetch "$QWEN4_35B_REPO" "$QWEN4_35B_REV" pin
  vlane_fetch "$QWEN4_35B_DRAFT_REPO" "$QWEN4_35B_DRAFT_REV" pin
}

# --stage: the unit for this box, for switch-model.sh, with no sudo, its cache folders made first (docker would make
# them as root).
if [ "$MODE" = stage ]; then
  mkdir -p "${QWEN4_35B_CACHES[@]}"
  render_unit "$STAGE_OUT"
  exit 0
fi

step "1/5 Preflight (Qwen4 35B-A3B: $QWEN4_35B_REPO @ ${QWEN4_35B_REV:0:12}, $QWEN4_35B_DRAFT_REPO @ ${QWEN4_35B_DRAFT_REV:0:12})"
vlane_preflight engine-preflight.sh engine-secrets.sh ckpt-fetch.py
vlane_room "$QWEN4_35B_IMAGE" "$QWEN4_35B_REPO" "$QWEN4_35B_DRAFT_REPO"
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m), key present; the image and the checkpoint come with the lane's first Load"
  install_service
  step "Done: the Qwen4 35B-A3B lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on Qwen4 35B-A3B in the Lanes view pulls its image (16.3 GB to download), fetches its"
  echo "               checkpoint and its draft (about $QWEN4_35B_GB GB), then starts it"
  echo "  a terminal : ./install-qwen4-35b.sh --prepare, then ./switch-model.sh qwen4-35b and the commands it prints"
  exit 0
fi

step "2/5 Image (${QWEN4_35B_IMAGE:0:40}...)"
if docker image inspect "$QWEN4_35B_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  docker pull "$QWEN4_35B_IMAGE" \
    || die "docker pull of $QWEN4_35B_IMAGE failed. Causes: no internet, a Docker Hub rate limit (retry in a few minutes, or docker login), or the digest removed upstream."
fi
# its local tag, so that a docker image prune leaves it alone, and the tags of the images it was pinned to before
# go (lanes.sh)
pin_tag qwen4-35b "$QWEN4_35B_IMAGE"
unpin_stale qwen4-35b "$QWEN4_35B_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "Done: the Qwen4 35B-A3B lane's image is ready; its Load fetches the checkpoint and starts it"
  exit 0
fi

step "3/5 Checkpoint and draft ($QWEN4_35B_REPO @ ${QWEN4_35B_REV:0:12}, $QWEN4_35B_DRAFT_REPO @ ${QWEN4_35B_DRAFT_REV:0:12}, resumable)"
fetch_files

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "5/5 Proving it serves (a reply and a tool call, then the box goes back to the lane it was serving)"
# Its reasoning off, as Qwen's tokenizer takes it (reasoning_effort off, enable_thinking false: the one pair of the two
# that says off), so that the reply is the reply.
VLANE_SERVED=qwen4-35b-a3b; VLANE_KWARGS='{"reasoning_effort":"off","enable_thinking":false}'; VLANE_REPLY_TOKENS=256
VLANE_PARSERS="the qwen4 tool-call parser is"; VLANE_BOOT="about 10 min (longer at its first start)"; VLANE_WAIT_MIN=25
vlane_prove

step "Done: the Qwen4 35B-A3B lane is installed and proved it serves on $ENGINE_BIND:$PORT"
