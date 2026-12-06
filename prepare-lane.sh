#!/usr/bin/env bash
# The heavy half of a lane installed on demand, as the user, with no sudo: what the cockpit's
# first Load of the lane runs before its switch. The image, video and MiniMax-H3-Image lanes' runtime (a venv and
# SGLang Diffusion, the video lane's Turbo adapter) and the Kolibri, Nemotron, Qwen3.8 Flash-Next FP4-Local and Ornith
# lanes' images (one image for the two Nemotron lanes, one for Qwen3.8 Flash-Next FP4-Local and Ornith), and llama.cpp's
# image for the Qwen3.8 Flash-Next Unsloth GGUF and NVIDIA Nemotron Transcribe lanes, the 27B lane's SGLang image for
# the Liquid AI LFM2.5 24B-A2B lane, vLLM's own nightly image for the Liquid AI LFM3 lane, and SGLang's
# inkling-2-mini image for the Inkling 2 Mini lane, SGLang's qwen4 image for the Qwen4 35B-A3B lane, and
# the 27B lane's SGLang image for the pplx-embed v1 0.6B and Mistral Multimodal Embed 1B lanes, each by its own
# installer's --prepare; their
# checkpoint comes with the Load's switch, as for any Load. The
# other text lane, beside the lane that serves: the image its launcher (flash) or unit (27B)
# runs, the checkpoint of the target it serves (the switch's own fetch, ./switch-model.sh
# <target> --fetch), and what that lane builds or keeps beside it: the flash lane's reduced
# draft vocabulary (lanes.sh), which its launcher takes at its next start, and the 27B's DFlash2
# draft, its config set for the window the unit serves. Each download is refused before its
# first byte when its room is not there.
#
#   ./prepare-lane.sh image|video|kolibri|nemotron|nemotron-super|flash-local|flash-local-dflash2|ornith-122b|flash-unsloth|image-h3|transcribe|lfm25|lfm3|inkling|qwen4-35b|embeddings|clipstral|ocr
#   ./prepare-lane.sh flash|27b [<target>]
#
# The target is the one the Load loads, for the two lanes whose preparation fetches a
# checkpoint: flash, flash-nvda or flash-uncensored; stock, uncensored, fp8, uncensored-fp8, arete or daisyrose.
# Without one, the target the launcher or unit serves. The preparation fetched that one only,
# the default on a new box, and the Load's switch then fetched the target loaded (found in
# review, 2026-10-15). The lane and the target are arguments of their own: the cockpit's
# actions never build one argument out of a parameter (dashboard/tests/test_cockpit_http.py
# holds them to that).
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage(){ echo "usage: ./prepare-lane.sh <image|video|kolibri|nemotron|nemotron-super|flash-local|flash-local-dflash2|ornith-122b|flash-unsloth|image-h3|transcribe|lfm25|lfm3|inkling|qwen4-35b|embeddings|clipstral|ocr> | <flash|27b> [<target>]" >&2; exit 2; }
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
section(){ printf '\n\033[1;36m── %s\033[0m\n' "$*"; }
case "${1:-}" in
  image|video|kolibri|nemotron|nemotron-super|flash-local|flash-local-dflash2|ornith-122b|flash-unsloth|image-h3|transcribe|lfm25|lfm3|inkling|qwen4-35b|embeddings|clipstral|ocr) [ "$#" -eq 1 ] || usage ;;
  flash|27b) [ "$#" -le 2 ] || usage ;;
  *) usage ;;
esac
TARGET="${2:-}"
# the one-argument form spells the lane's target, not the lane: both targets of the Flash
# FP4-Local lane run its own image (install-flash-local.sh says how the target is served),
# so the preparation is the lane's, with the target told to the installer, whose room for
# the pair counts the drafter's download too
if [ "$1" = flash-local-dflash2 ]; then export FLASH_LOCAL_VARIANT=dflash2; set -- flash-local; fi

# What a launcher or unit says. head -1 each time: -m1 stops at the first line, and -o prints
# every match on it (the flash lane's draft vocabulary line names its file twice).
arg_of(){  # $1 file, $2 flag: the value the file gives that flag
  { grep -m1 -oE -- "$2 [^ ]+" "$1" || true; } | head -1 | cut -d' ' -f2
}
mount_of(){  # $1 file, $2 the container path: the host folder mounted there
  { grep -m1 -oE -- "-v [^ :]+:$2( |$)" "$1" || true; } | head -1 | sed -e 's/^-v //' -e "s|:$2 *\$||"
}
# The switch the Load runs next reads an image named name:tag or name@sha256:... and serves its
# pin for any other word: an image named with no tag was pulled here, then the switch died on a
# pin the box did not have (found in review, 2026-10-15).
image_as_the_switch_reads(){  # $1 the launcher or the unit, $2 the image it names (none: said after)
  case "$2" in
    ""|*:*) ;;
    *) die "$1 names its image as $2, with no tag or digest: the switch reads name:tag or name@sha256:... only (hand-edited? ./install.sh writes it again)" ;;
  esac
}
room_or_die(){  # $1 GiB (df -BG counts the free space so), $2 a path on the disk it goes to, $3 what for
  local free; free="$(free_gb_at "$2")"
  [ "${free:-0}" -ge "$1" ] || die "need ~$1 GiB free under $2 for $3; found ${free:-unknown} GiB. Free some space, then Load the lane again: what came already is kept."
}
pull_image(){  # $1 image, $2 the lane (its local tag), $3 the room its pull needs in GiB
  local name="$2"; [ "$2" = 27b ] && name=27B
  section "The $name lane's image (${1:0:40})"
  if docker image inspect "$1" >/dev/null 2>&1; then
    echo "already here"
  else
    room_or_die "$3" "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)" "its image"
    docker pull "$1" || die "docker pull of $1 failed (no internet, or a Docker Hub rate limit: retry in a few minutes)"
  fi
  pin_tag "$2" "$1"
}
pins_or_die(){  # the pins install.sh declares, the one place they are, each checked defined
  local v
  eval "$(grep -E '^(FLASH(_NVDA|_UNC)?|STOCK|UNC|FP8|UNCFP8|ARETE|DAISYROSE)_(REPO|REV)=' "$HERE/install.sh" || true)"
  for v in FLASH_REPO FLASH_REV FLASH_NVDA_REPO FLASH_NVDA_REV FLASH_UNC_REPO FLASH_UNC_REV \
           STOCK_REPO STOCK_REV UNC_REPO UNC_REV FP8_REPO FP8_REV UNCFP8_REPO UNCFP8_REV ARETE_REPO ARETE_REV \
           DAISYROSE_REPO DAISYROSE_REV; do
    eval "[ -n \"\${$v:-}\" ]" || die "install.sh no longer defines $v (repo layout changed?)"
  done
}

prepare_flash(){
  local launch="$CONFIG_DIR/launch-flash.sh" img model hf ple map target rev why pend="" want
  [ -f "$launch" ] || die "the flash lane is not installed on this box (no $launch): ./install.sh installs it"
  # an update left its new launch script waiting for this Load (install.sh, decision 1408): what it reads is what this
  # prepares; the cockpit puts it in place next (apply_pending). Toward another target than the waiting one's, this
  # Load prepares the asked target instead, and the switch clears the wait (c59e015): the launcher in place is the
  # one read, never a checkpoint the wait reads and no unit will serve (third review of v1.52.0, 2026-11-19, GLM 5.3)
  if [ -f "$CONFIG_DIR/pending/launch-flash.sh" ]; then
    pend=1
    if [ -n "$TARGET" ]; then
      case "$TARGET" in
        flash|"$FLASH_REPO") _w="$FLASH_REPO" ;;
        flash-nvda|"$FLASH_NVDA_REPO") _w="$FLASH_NVDA_REPO" ;;
        flash-uncensored|"$FLASH_UNC_REPO") _w="$FLASH_UNC_REPO" ;;
        *) die "$TARGET is not a flash lane target (flash, flash-nvda or flash-uncensored)" ;;
      esac
      [ "$_w" = "$(arg_of "$CONFIG_DIR/pending/launch-flash.sh" --model-path)" ] || pend=""
      unset _w
    fi
    if [ -n "$pend" ]; then
      launch="$CONFIG_DIR/pending/launch-flash.sh"
      echo "the flash lane's update waits for this Load: preparing what its new launch script reads ($(unit_pending_says qwen38-flash.service))"
    fi
  fi
  # its image and its checkpoint (223 GB in all) for a lane that cannot start on a GB10 outside
  # its ATS addressing mode (issue #54): said before the first byte
  if why="$(flash_cannot_start)"; then die "the flash lane cannot start on this box: $why"; fi
  img="$(engine_image "$launch")"; model="$(arg_of "$launch" --model-path)"; hf="$(mount_of "$launch" /root/.cache/huggingface)"
  ple="$(mount_of "$launch" /ple)"
  # a flag where the image should be: a launcher edited by hand left another word there, and its
  # pull failed as if the internet were down
  case "$img" in -*) img="" ;; esac
  image_as_the_switch_reads "$launch" "$img"
  if [ -z "$img" ] || [ -z "$model" ] || [ -z "$hf" ]; then
    die "$launch names no image, model or cache where this expects it (hand-edited?): ./install.sh writes it again"
  fi
  # When an update waits, this Load prepares what its new launcher reads: its own target, not the one the
  # card proposed (read from the launcher in place), never a checkpoint the wait does not read (review of
  # v1.52.0, 2026-11-19, GLM 5.3: the card's target won, and the Load fetched 136 GB for a target the
  # waiting launcher does not serve, then apply_pending refused it).
  want="$model"; [ -z "$pend" ] && want="${TARGET:-$model}"
  case "$want" in
    flash|"$FLASH_REPO") target=flash; model="$FLASH_REPO"; rev="$FLASH_REV" ;;
    flash-nvda|"$FLASH_NVDA_REPO") target=flash-nvda; model="$FLASH_NVDA_REPO"; rev="$FLASH_NVDA_REV" ;;
    flash-uncensored|"$FLASH_UNC_REPO") target=flash-uncensored; model="$FLASH_UNC_REPO"; rev="$FLASH_UNC_REV" ;;
    *) if [ -n "$TARGET" ]; then die "$TARGET is not a flash lane target (flash, flash-nvda or flash-uncensored)"; fi
       die "the flash launcher serves $model, which no flash target names: ./switch-model.sh flash points it at one" ;;
  esac
  # When an update waits, the revision prepared is the one the waiting launcher names in its --revision,
  # not the pin's: the pin may have moved since the wait was posed (a newer checkout, without a re-run
  # of ./install.sh), or a MODEL_REV= install posed the wait, and each Load would otherwise fetch and
  # patch the pin's revision while the wait keeps asking for its own, forever (seventh pass of the
  # v1.52.0 reviews, 2026-11-19).
  if [ -n "$pend" ]; then rev="$(arg_of "$launch" --revision)"; [ -n "$rev" ] || rev=main; fi
  # what it downloads, summed on each disk before the first byte (lanes.sh room_per_disk); each
  # part checks its own room again as it comes
  local img_need=49 table_need=0
  if docker image inspect "$img" >/dev/null 2>&1; then img_need=0; fi
  if [ -n "$ple" ] && ! ls "$ple"/ple_table_*.bin >/dev/null 2>&1; then table_need=50; fi
  room_per_disk "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)|$img_need|its image" \
                "$hf|$(ckpt_room_gb flash "$hf" "$model" "$rev")|its checkpoint and its caches" \
                "${ple:-$hf}|$table_need|its PLE table, 47.7 GiB written at every boot"
  pull_image "$img" flash 49     # its peak, as install.sh counts it (DOCKER_NEED_GB)
  # The fetch goes into the cache the launcher that waits mounts ($hf, read above from it when an
  # update waits): the switch reads the one the invocation in place mounts when no HF_CACHE is
  # passed, and a cache moved by a re-run of install with HF_CACHE= would then get the download
  # while the waiting launcher kept reading the other one, and the Load would loop (sixth review
  # of v1.52.0, 2026-11-19, GLM 5.3: the image, video and image-h3 switches already read the
  # waiting unit's cache, the two text lanes did not). MODEL_REV carries the revision read above:
  # the waiting launcher's own when an update waits, the pin's otherwise (seventh pass, 2026-11-19).
  MODEL_REV="$rev" HF_CACHE="$hf" bash "$HERE/switch-model.sh" "$target" --fetch
  # The switch's steps after the fetch (the new revision's chat template, its config patched for the
  # window the waiting launcher serves) are NOT run here: they run when the waiting launcher is put in
  # place (the cockpit's apply_pending, lanes.sh's patch_served_checkpoint), never now, while the
  # launcher in place still serves the same snapshot with another window (seventh pass of the v1.52.0
  # reviews, 2026-11-19: a patch here left a 1M lane that no longer loads if it restarts before the
  # pose).
  # The PLE table its launcher writes at every boot, 47.7 GiB in PLE_DIR, needs its room there,
  # counted after the checkpoint when the two share a disk (install.sh asks for both at once).
  if [ -n "$ple" ] && ! ls "$ple"/ple_table_*.bin >/dev/null 2>&1; then
    room_or_die 50 "$ple" "the flash lane's PLE table (47.7 GiB, written at every boot)"
  fi
  map="$({ grep -m1 -oE 'token-map-[0-9]+\.pt' "$launch" || true; } | head -1)"
  if [ -n "$map" ]; then
    section "The flash lane's reduced draft vocabulary"
    map="${map#token-map-}"
    flash_token_map "$img" "$hf" "$model" "$rev" "${map%.pt}" "its checkpoint did not come: re-run ./prepare-lane.sh flash" \
      || die "building the reduced draft vocabulary failed (the lines above say why): this Load stops here, and a Load again tries again (./prepare-lane.sh flash $target in a terminal)"
  fi
  printf '\n\033[1;32m── Done: the flash lane is prepared; its Load switches to it and starts it\033[0m\n'
}

prepare_27b(){
  local unit=/etc/systemd/system/qwen38-sglang.service img model draft drev hf target trepo trev tok=() pend="" want
  [ -f "$unit" ] || die "the 27B lane is not installed on this box (no $unit): ./install.sh installs it"
  # an update left its new unit waiting for this Load (lanes.sh's unit_put, decision 1408): what that unit reads (its
  # image, its draft) is what this prepares; the cockpit puts it in place next (apply_pending). Toward another target
  # than the waiting one's, this Load prepares the asked target instead, and the switch clears the wait (c59e015):
  # the unit in place is the one read, never a checkpoint the wait reads and no unit will serve (third review of
  # v1.52.0, 2026-11-19, GLM 5.3)
  if [ -f "$CONFIG_DIR/pending/qwen38-sglang.service" ]; then
    pend=1
    if [ -n "$TARGET" ]; then
      case "$TARGET" in
        stock|"$STOCK_REPO") _w="$STOCK_REPO" ;;
        uncensored|"$UNC_REPO") _w="$UNC_REPO" ;;
        fp8|"$FP8_REPO") _w="$FP8_REPO" ;;
        uncensored-fp8|"$UNCFP8_REPO") _w="$UNCFP8_REPO" ;;
        arete|"$ARETE_REPO") _w="$ARETE_REPO" ;;
        daisyrose|"$DAISYROSE_REPO") _w="$DAISYROSE_REPO" ;;
        *) die "$TARGET is not a 27B lane target (stock, uncensored, fp8, uncensored-fp8, arete or daisyrose)" ;;
      esac
      [ "$_w" = "$(arg_of "$CONFIG_DIR/pending/qwen38-sglang.service" --model-path)" ] || pend=""
      unset _w
    fi
    if [ -n "$pend" ]; then
      unit="$CONFIG_DIR/pending/qwen38-sglang.service"
      echo "the 27B lane's update waits for this Load: preparing what its new unit reads ($(unit_pending_says /etc/systemd/system/qwen38-sglang.service))"
    fi
  fi
  img="$(engine_image "$unit")"; model="$(arg_of "$unit" --model-path)"; hf="$(mount_of "$unit" /root/.cache/huggingface)"
  draft="$(arg_of "$unit" --speculative-draft-model-path)"; drev="$(arg_of "$unit" --speculative-draft-model-revision)"
  case "$img" in -*) img="" ;; esac                  # a flag where the image should be, as for the flash lane
  image_as_the_switch_reads "$unit" "$img"
  if [ -z "$img" ] || [ -z "$model" ] || [ -z "$hf" ]; then
    die "$unit names no image, model or cache where this expects it (hand-edited?): ./install.sh writes it again"
  fi
  # as for the flash lane: when an update waits, this Load prepares what its new unit reads, its own target
  # (review of v1.52.0, 2026-11-19, GLM 5.3)
  want="$model"; [ -z "$pend" ] && want="${TARGET:-$model}"
  case "$want" in
    stock|"$STOCK_REPO") target=stock; trepo="$STOCK_REPO"; trev="$STOCK_REV" ;;
    uncensored|"$UNC_REPO") target=uncensored; trepo="$UNC_REPO"; trev="$UNC_REV" ;;
    fp8|"$FP8_REPO") target=fp8; trepo="$FP8_REPO"; trev="$FP8_REV" ;;
    uncensored-fp8|"$UNCFP8_REPO") target=uncensored-fp8; trepo="$UNCFP8_REPO"; trev="$UNCFP8_REV" ;;
    arete|"$ARETE_REPO") target=arete; trepo="$ARETE_REPO"; trev="$ARETE_REV" ;;
    daisyrose|"$DAISYROSE_REPO") target=daisyrose; trepo="$DAISYROSE_REPO"; trev="$DAISYROSE_REV" ;;
    *) if [ -n "$TARGET" ]; then die "$TARGET is not a 27B lane target (stock, uncensored, fp8, uncensored-fp8, arete or daisyrose)"; fi
       die "the 27B unit serves $model, which no 27B target names: ./switch-model.sh stock points it at one" ;;
  esac
  # When an update waits, the revision prepared is the one the waiting unit names in its --revision,
  # not the pin's: the pin may have moved since the wait was posed (a newer checkout, without a re-run
  # of ./install.sh), or a MODEL_REV= install posed the wait, and each Load would otherwise fetch and
  # patch the pin's revision while the wait keeps asking for its own, forever (seventh pass of the
  # v1.52.0 reviews, 2026-11-19).
  if [ -n "$pend" ]; then trev="$(arg_of "$unit" --revision)"; [ -n "$trev" ] || trev=main; fi
  # by its name, a target given by its repo or a typo checked as one was refused as too big, and the
  # unit's own target was not checked at all (found in review, 2026-10-23)
  [ "$(box_mem_class)" != 64 ] || target_fits "$target" \
    || die "The $target target needs a 128 GB DGX Spark, and this box is a 64 GB one."
  # what it downloads, summed on each disk before the first byte, as for the flash lane; the
  # checkpoint's 45 hold its DFlash2 draft, as install.sh counts them (5 more for it here asked
  # 98 where install.sh asks 93, found in review, 2026-10-15)
  local img_need=48
  if docker image inspect "$img" >/dev/null 2>&1; then img_need=0; fi
  room_per_disk "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)|$img_need|its image" \
                "$hf|$(ckpt_room_gb 27b "$hf" "$trepo" "$trev")|its checkpoint, its DFlash2 draft and their caches"
  pull_image "$img" 27b 54       # its peak, as install.sh counts it (DOCKER_NEED_GB)
  if [ -n "$draft" ]; then
    section "The 27B lane's DFlash2 draft ($draft @ ${drev:-main})"
    draft_in_cache "$unit" || room_or_die 5 "$hf" "its DFlash2 draft"
    # in the lane's own image, as install.sh fetches it; a token goes by name, never on a command line
    if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; tok=(-e HF_TOKEN); fi
    # --init: a job the cockpit stops takes its container with it (switch-model.sh says why)
    docker run --rm --init --network host --user "$(id -u):$(id -g)" --entrypoint python3 \
      -e HF_HOME=/hf -e HF_HUB_DOWNLOAD_TIMEOUT=30 -e HF_HUB_DISABLE_XET=1 ${tok[@]+"${tok[@]}"} \
      -v "$HERE/ckpt-fetch.py:/opt/qwen38/ckpt-fetch.py:ro" -v "$hf":/hf \
      "$img" /opt/qwen38/ckpt-fetch.py "$draft" "${drev:-main}" --offline-first --refs-main fill \
      || die "the DFlash2 draft did not come (no internet, or HuggingFace throttling: set HF_TOKEN, or Load again: downloads resume)"
    # Its config carries the YaRN patch when the unit serves the 1M window, or the draft crashes
    # at load; the switch patches the target's (install.sh does both, at once).
    if grep -q -- '--context-length 1010000' "$unit"; then
      python3 "$HERE/patch-yarn.py" "$hf" "$draft" "${drev:-main}" || die "YaRN patch failed on the DFlash2 draft"
    else
      python3 "$HERE/patch-yarn.py" --restore "$hf" "$draft" "${drev:-main}" || die "YaRN restore failed on the DFlash2 draft"
    fi
  fi
  # The fetch goes into the cache the unit that waits mounts ($hf, read above from it when an
  # update waits): the switch reads the one the invocation in place mounts when no HF_CACHE is
  # passed, and a cache moved by a re-run of install with HF_CACHE= would then get the download
  # while the waiting unit kept reading the other one, and the Load would loop (sixth review of
  # v1.52.0, 2026-11-19, GLM 5.3: the image, video and image-h3 switches already read the waiting
  # unit's cache, the two text lanes did not). MODEL_REV carries the revision read above: the
  # waiting unit's own when an update waits, the pin's otherwise (seventh pass, 2026-11-19).
  MODEL_REV="$trev" HF_CACHE="$hf" bash "$HERE/switch-model.sh" "$target" --fetch
  # The switch's steps after the fetch (the new revision's config patched for the window the waiting
  # unit serves, Arete's KV declaration, the chat template from its own snapshot) are NOT run here:
  # they run when the waiting unit is put in place (the cockpit's apply_pending, lanes.sh's
  # patch_served_checkpoint), never now, while the unit in place still serves the same snapshot with
  # another window (seventh pass of the v1.52.0 reviews, 2026-11-19: a patch here left a 1M lane
  # that no longer loads if it restarts before the pose).
  printf '\n\033[1;32m── Done: the 27B lane is prepared; its Load switches to it and starts it\033[0m\n'
}

case "$1" in
  image|video|kolibri|nemotron|nemotron-super|flash-local|ornith-122b|flash-unsloth|image-h3|transcribe|lfm25|lfm3|inkling|qwen4-35b|embeddings|clipstral|ocr)
    # its checkpoint comes with its switch, as for any Load: no target here (the Flash
    # FP4-Local lane's second target names the lane, the alias above)
    CONFIG_DIR="$HOME/.config/qwen38"; REPO_DIR="$HERE"
    # shellcheck source=lanes.sh
    . "$HERE/lanes.sh"
    # A lane a 64 GB DGX Spark cannot hold has no unit there, and ./install.sh leaves it out: said
    # so, rather than sent to an install that never installs it (found in review, 2026-10-23)
    [ "$(box_mem_class)" != 64 ] || lane_fits "$1" || die "The $1 lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
    _unit="qwen38-$1.service"
    [ "$1" = embeddings ] && _unit=qwen38-embed.service   # the embed lane's unit is the short name (install-embeddings.sh)
    [ -f "/etc/systemd/system/$_unit" ] || die "the $1 lane is not installed on this box (no unit): ./install.sh installs its units"
    exec bash "$HERE/install-$1.sh" --prepare ;;
  flash|27b)
    CONFIG_DIR="$HOME/.config/qwen38"; REPO_DIR="$HERE"
    # shellcheck source=lanes.sh
    . "$HERE/lanes.sh"
    # A 64 GB DGX Spark holds neither the flash lane nor the 27B's FP8 targets (boxmem.py): refused
    # before an image or a checkpoint is pulled, as the cockpit's Load runs this before its switch,
    # which refused them only after (found in review, 2026-10-23). The lane here, the 27B's target in
    # prepare_27b, once it is known by its name, its repo or the unit's own
    [ "$(box_mem_class)" != 64 ] || lane_fits "$1" || die "The $1 lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
    # a terminal opened before the account joined the docker group: on with the group (lanes.sh)
    docker_session bash "$HERE/${BASH_SOURCE[0]##*/}" "$@"
    pins_or_die
    if [ "$1" = flash ]; then prepare_flash; else prepare_27b; fi ;;
  *) usage ;;
esac
