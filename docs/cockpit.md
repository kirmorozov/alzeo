# The cockpit

The full tour. The README carries the short version: what the cockpit is, how it is installed, what it binds to, and the table of its views. This is everything else, starting with what it looks like.

## Installing it, and what it binds to

A local dashboard for this stack: what is served right now, whether it is
healthy for real, and the handful of actions you would otherwise type by hand.
A stdlib backend (cockpit.py and six modules beside it), no pip and no venv. Since v1.12 `install.sh`
installs it as step 10/10, once the engine has answered a real generation, and
prints its URL as the last thing it says. You do not run anything else:

```bash
curl -fsSL https://get.alzeo.ai | bash
# ... ends with:  ▶ OPEN THE COCKPIT:  http://<address>:30090
#                 on this box's own screen: http://localhost:30090
# the login is the API key from ~/.config/qwen38/api-key
```

On a first install it binds the box's **tailnet address** when there is one, so
the page opens from your laptop or your phone over a private network, and
`127.0.0.1` otherwise. Since v1.59.1 it answers on the box's own `127.0.0.1`
whatever that address is, so `http://localhost:30090` opens it on the box's own
screen and through an SSH tunnel, and an address that is not there yet (Tailscale
slower than the cockpit at boot) no longer ends it: the box is served at once, the
address as soon as it exists, and a banner says which one does not answer.
A re-run never changes the bind: `install-dashboard.sh`
converges on the installed unit, so an upgrade cannot flip a reachable cockpit
back to loopback. Install it alone, or change the bind, with the same script:

```bash
dashboard/install-dashboard.sh          # DASH_PORT=30090 by default
```

To open a loopback-bound cockpit from another machine, set `DASH_BIND` and
re-run it:

```bash
DASH_BIND=0.0.0.0 dashboard/install-dashboard.sh        # every interface
DASH_BIND=$(tailscale ip -4) dashboard/install-dashboard.sh   # that interface only
```

Then browse `http://<the box's tailnet or LAN address>:30090`. The login is the
same API key, over plain HTTP: the session cookie is `HttpOnly` and
`SameSite=Strict`, every mutating POST carries a CSRF token and a login posted by a page of
another site is refused before it counts as one of the five tries a minute, but there is no
TLS, so this belongs on a tailnet or a LAN you trust and never on the open
internet. On an already installed cockpit, change it in place:

```bash
sudo systemctl edit qwen38-dashboard    # [Service] Environment=COCKPIT_BIND=0.0.0.0
sudo systemctl restart qwen38-dashboard
```

That moves the page only. The Agent view's relay keeps its own address,
`COCKPIT_AGENT_BIND`, which a re-run of `dashboard/install-agent.sh` keeps too: set it in
the same drop-in (`Environment=COCKPIT_AGENT_BIND=tailscale`, or an address), or re-run
that script with `AGENT_BIND=`.

Behind a reverse proxy it gets a second way in: nginx proxy manager does the
Basic-auth at the edge and injects a header carrying a shared secret
(`DASH_MAGIC_SECRET`), and a request that presents it reads as signed in, page and
Agent relay alike, while the direct path keeps asking for the API key. A dedicated
header-only listener (`DASH_PROXY_PORT`, 30095 by convention) is what the proxy
points at; one host there is enough for the whole status view (the engine and the
keepalive proxy are read server-side, never by the browser); a second, `30091`, is
the Agent view only. The recipe, both access paths and the rotation notes are in
[`dashboard/proxy.md`](../dashboard/proxy.md).

From a computer that is on neither the tailnet nor an address the cockpit answers on, an SSH
tunnel carries both ports, the cockpit's and the agent relay's:

```bash
ssh -N -L 30090:127.0.0.1:30090 -L 30091:127.0.0.1:30091 <you>@<the box>   # then http://localhost:30090
```

When these ports are taken on that computer (another box's tunnel), any two that follow each
other do: `-L 31090:127.0.0.1:30090 -L 31091:127.0.0.1:30091`, then `http://localhost:31090`. In
NVIDIA Sync, which keeps a port's number on both sides, it is two custom entries (Settings, Custom,
Add New), port 30090, opened in the browser, and port 30091.

The cockpit talks to the engine and to the proxy where the proxy's unit says they answer, read at
its start with the unit's drop-ins: `PORT=` and `PROXY_PORT=` of the installer, and a certificate
named in `QWEN38_TLS_CERT` (a proxy that speaks TLS is spoken to over TLS on loopback). The unit's
`COCKPIT_ENGINE` and `COCKPIT_PROXY` win where they are set.

## What it looks like

![The cockpit's Now view: one pool of unified memory and what holds it, the lanes in their rack with their makers' marks and the serving one edged in green, and below them the requests and the timeline](img/cockpit-now.png)

*Now: one pool of unified memory, lanes that take turns in it, and which one holds the box. The timeline is the engines' own state transitions, including the kernel's GPU-allocation refusals that precede the memory edge on this hardware.*

![The Lanes view: each lane with its maker's mark, every version it can load in one row of buttons with the one serving marked in green, its Load or Stop button, its facts and its last five boots](img/cockpit-lanes.png)

*Lanes: each lane with what it serves, its engine, what its boot takes here and one button that loads it: switch, stop, start, each step asking first and showing its command. More, on a card, has the rest: its checkpoint, its last boots and the KV pool each one won. The bar over them shows one kind of lane, or the installed ones, and goes to the one that serves.*

A lane installed on demand says so on its card (built at its first Load): its Load builds it first,
as you, with no sudo (`./prepare-lane.sh <lane>`, with the target it loads for the two Qwen lanes,
whose preparation fetches that checkpoint), then switches, stops and starts. Its Start, which starts
the unit as it is with no switch, appears once a Load has switched to it: before, the unit had no
checkpoint or chat template to run.

The sheet of a Load says what it downloads before the first click: the checkpoint not here (its size),
begun (the rest of it) or on the box, as Library reads it, and the room on its disk, with a warning when
it does not fit. "Start at boot" makes a prepared lane the one the box starts, with its switch alone:
nothing stops. "Do not start at boot", on the boot lane, leaves the box with none.

![The Traffic view: the running, waiting and KV counters, the requests the keepalive proxy relayed with client, route, size, duration and outcome, and the abandoned-request guard](img/cockpit-traffic.png)

*Traffic: both sides of the wire. The feed is what the proxy relayed; the guard is whether any client walked away from an answer the engine is still generating. The Running and Waiting counters come from the engine itself, and when it counts requests in flight that the proxy did not relay (a client that talks to :30000 directly, a bench), the view says so in place of the empty table's message, the badge follows the engine's count and names where it was read, and with rows present a note says how many of the engine's in-flight requests went direct. The NVIDIA Nemotron Transcribe lane's in-flight requests are read on its own port (llama.cpp's `/metrics`, with the box's key in the header, read by the cockpit and never sent to the browser) and shown beside the table, with their port, while the lane serves.*

![The Video view with the 27B lane holding the box: the button that loads MiniMax-H3, then the mode, examples, prompt, length, size and speed of a call, beside where the video appears](img/cockpit-video.png)

*Video: MiniMax-H3 on this box. While another lane holds the box, the view says which one and loads the video lane with one button; what a call costs here shows before it is made.*

Deep indigo is the default: a violet night, two quiet halos of light drifting behind flat panels, and
colour kept for meaning: green is ready and serving, amber on its way, red broken, grey idle,
blue memory and information, the accent for the controls; a reading that is fine wears none. Each
lane carries its maker's mark on its bay and its card in Lanes, and its own hue on its share of the
pool, and a lane's versions are all in sight, one button each. The line of light at the foot of the
head is the lane that holds the box, from any view: its hue while it serves, filling as it loads,
amber as it stops, red when it is broken.

Nothing on the page moves because a value, a state or a duration changed (since v1.60.0): a value
has a place of its own, sized for the longest it takes, and a text too long for its place is cut and
says the whole of itself under the mouse. What the cockpit has to say is one line under the head,
always there: the gravest notice and how many there are, and a press (or Enter) opens the whole of
each over the page. An error said in a corner stays until it is closed.
`node dashboard/tests/stability-check.mjs` feeds the page the life of a box and measures its boxes in
a browser, at four widths and in the three themes: none may move by more than half a pixel. The
lightning button in the head is Tools: the actions on the text engine, and the diagnostics bundle for
a load that failed.

The backdrop is decoration
and behaves like it:
the browser draws it at a quarter of its width and height and 8 frames a second at most,
pauses it in a hidden tab and under the Agent's fullscreen frame, keeps it still for a system
that asks for reduced motion, leaves it out under forced colours, and shows the same light in
CSS where WebGL is missing. Every text measured on every view meets WCAG AA contrast (4.5:1,
3:1 for large text), on a desktop and a phone over the backdrop's whole drift (v1.27.0). Fonts,
marks and scripts are all served by the box: the page fetches nothing from elsewhere.

Settings, in the Cockpit panel, has a Theme choice with three themes: Deep indigo, the default;
Graphite, a near-black room with a cyan accent and flat surfaces; and Paper, the same room in
daylight. Graphite and Paper keep the indigo's two moving halos, in neutral greys (black into
dark grey, white into light grey). The choice is kept in this browser, like the rail, and
changes the tokens, the meta theme-color and the backdrop together. No theme comes from the
network and no server state follows it: two browsers on the same box may show different
themes.

## What it does that a terminal does not

- **Lane state that is not a lie.** A wedged SGLang still answers `/health`, so
  the cockpit runs a real generation canary and reports `ready`, `loading`,
  `wedged` or `stopped` from that, with the served checkpoint named from the
  unit rather than guessed. On a vLLM lane vLLM's own `/health` decides instead,
  and each step of its boot is read from its log under its
  own name (the Liquid AI LFM3 lane's: the checkpoint, the compile and the tuning of
  its NVFP4 kernels, the CUDA graphs, then its KV cache sized to its share).
- **A start that says where it is, and when it barely moves.** See
  [A start, watched](#a-start-watched): its usual time on this box and how many starts that is
  the median of, what it reads from the disk and takes in memory, the last line of its log, and
  a banner when nothing of it moves.
- **Where a client sends its requests.** The Now view's "Connect a client" panel gives
  the OpenAI address (`http://<the address you opened the cockpit by>:30001/v1`) and the
  Anthropic one, the model that serves and where the key is, never the key itself, each
  ready to copy. Opened on the box, it lists the addresses another machine reaches it
  by, the tailnet's first; on a proxy that listens on the box alone (`PROXY_BIND=127.0.0.1`)
  it says so and how to open it, with a certificate it says https, and with client keys
  on it asks for one, as the proxy then refuses any other (the cockpit's own calls, Smoke and
  Decide, go with the key labelled `cockpit`, [clients](clients.md#optional-per-client-identity-v616)).
  Its test request reads the key
  from its file through a descriptor, never from curl's arguments, and `claude-local`
  sets Claude Code up for the lane that serves ([clients](clients.md)).
- **Belts.** A host `MemAvailable` floor that aborts generations before the box
  reaches the memory edge, and a counter of the kernel's `NVRM` allocation
  refusals, which is how the memory-edge behaviour in the flash section was
  found in the first place.
- **A long prompt, said while it is computed.** A prompt the prefix cache
  cannot serve is computed whole before its first token, 19 min for 494,089
  tokens on the Ornith lane, and vLLM counts no prompt token until it is done.
  Since v1.40.7 a request in flight shows how long it has been so in the
  Traffic view, and on the vLLM lanes the Now and Traffic views say how much
  of its prompt is computed, from the KV cache it fills, with a floor of the
  time left ("at least", never a promise: docs/ornith-lane.md). It follows a
  prompt only from an admission vLLM's counters prove to be one request, says
  it only while it runs alone, and says no floor once another request has
  shared the engine with it. A banner
  says when a client sent a long prompt again after leaving it without an
  answer, with what widens that client's timeout (docs/clients.md).
- **Actions, one at a time.** Unit start/stop/restart, lane switch (the same
  `switch-model.sh` you would run), cache flush, abort-all, smoke probe. Every
  action is audited to `~/.config/qwen38/cockpit-audit.log` with its exact argv.
- **Recipes and drift.** Every target as data, derived from `install.sh` and the lane
  templates so a recipe cannot drift from what the installer renders, compared flag by
  flag against the invocation actually running on the box. Since v1.8.5 that comparison
  covers value-less flags too (`switch.--sleep-on-idle: recipe true, installed false` is
  what the panel said the morning the flash lane was caught spinning a core).
- **Zombie guard.** A client that gives up leaves the engine decoding unless something
  stops it, so the Traffic view reads both sides of the wire: the engine's own flood
  lines grouped by request, worst first, with the span between a request's first and
  last line, which is the dead decode; what the proxy did about it over the same window
  (aborted, drained, the longest drain, aborts the engine never answered); the version
  of the **running** proxy from its startup banner; and whether the engine accepts the
  proxy's request id at all, because without that an abandoned answer can only be
  drained. See the v1.8.4 and v1.8.5 changelog entries.
- **Requests the proxy never saw, said as such.** The Requests table is the proxy's
  journal alone, so a bench or a script on :30000 directly counted in Running/Waiting
  but appeared nowhere in the table. The badge now follows the engine's count, its
  tooltip names the source (engine on :30000, proxy on :30001, Transcribe lane on its
  own port), and the view says "N requests are running on the engine, sent to :30000
  directly" instead of claiming no traffic. An engine that has not answered counts
  nothing.
- **Jobs.** Every action above, the opencode fit and the diagnostics bundle run
  as supervised one-at-a-time jobs with live output, instead of commands you
  type blind into a terminal. Benchmarks are not among them: `./bench.sh` and
  `./bench-matrix.sh` run in a terminal (BENCHMARKS.md).
- **Housekeeping.** Inventory of everything the repo ever put on the box and
  what each item costs in bytes (read-only, every row of `./uninstall.sh --list`;
  what takes room is deleted one item at a time from Library, **Storage** below;
  `./uninstall.sh` removes the stack and prints the commands that reclaim the
  rest), the opencode integration state (limits per lane, default
  model, launcher) with the one action that writes there, fitting those limits
  to the pool the engine actually booted with, and the repo itself (version,
  branch, head, a dirty working tree, whether a newer release is out, and a link to the release notes). There
  is no panel for the API key, which is what you log in with; the diagnostics
  bundle masks it.
- **Checkpoints.** Library lists every lane's checkpoints, the text lanes', the image
  and video lanes', Kolibri's, the two Nemotron lanes' (their drafters too), Qwen3.8 Flash-Next FP4-Local's, Ornith's, the Qwen3.8 Flash-Next Unsloth GGUF lane's (its draft too), the NVIDIA Nemotron Transcribe lane's, the two Liquid AI lanes' (LFM2.5's draft too), the Inkling 2 Mini lane's and the Qwen4 35B-A3B lane's, in the caches the lanes read (each lane's unit says
  which), each revision pinned or stray, with what it holds on disk. A stray revision
  is one no pin, no installed unit and no ref names: the line says what deleting it
  frees, or why it stays (a ref names it, and a load by name reads it), and one button
  deletes the ones it offers, after a sheet that names each. Each goes with its
  snapshot and the blobs only it links to, never a blob another revision shares; the
  job scans again before it deletes, and the page sends no name and no path. Below, each target a
  Load can switch to says whether its checkpoint is on disk (whole for what its lane
  serves), begun or not downloaded, and Download fetches it where its lane is installed and built:
  `./switch-model.sh <target> --fetch`, the switch's own fetch (the cache first, resumable,
  its room checked), which changes nothing else, no unit, no boot, no engine. The Load of FP4-Local or of the Unsloth
  GGUF lane while it serves without being the boot lane sets the clients' limits for the window its unit starts with,
  `./switch-model.sh <target> --clients`, and nothing else: no unit, no boot, and opencode's default model stays.
- **Storage (v1.51.0).** Library opens on each disk the stack uses: what is free, and what the models, Docker's
  images (every project's, as `docker system df` counts them) and the lanes' runtimes, tables and caches hold there. The
  models are counted on the disk each file really is (a repository folder can be a link to another disk), a blob that two
  repositories share once. What takes room has a Delete, each after a sheet that shows the server's plan:
  - **A repository** of a cache the lanes read (a lane's checkpoint, a drafter, another model), beside its name, with
    every revision of it: what it frees on which
    disk, and, for each cached revision, whether the Hub still serves every file as it is here (the configs the
    installers rewrite, such as YaRN's `config.json`, read as rewritten here, the original kept beside them is what is
    compared). When it does not, the sheet names what would be lost and its button reads "Delete it anyway". A blob of
    the cache's shared store goes only when every repository its `.refs` names goes. The part a lane loads alone stays:
    MiniMax-H3's `text_encoder/`, while MiniMax-H3-Image's checkpoint is whole. The lanes whose next Load downloads it
    again are named.
  - **An engine image**, with every name it has here (FP4-Local and Ornith run one image), by `docker rmi`, never `-f`:
    it frees the layers no other image has (docker's own count), and the sheet says whether its registry still serves
    its digest, or its lane builds it here. One left by its lane's own tag alone (`qwen38-pinned:...`, what a `docker rmi`
    of its digest leaves) is listed too.
  - **A lane's runtime** (the image, MiniMax-H3-Image and video lanes' venvs: only what its installer put there, as
    `uninstall.sh` removes it, since the lane's folder can be shared with other work; what the lane made, its
    `outputs/`, stays)
    and **the diffusion runtime's caches** of its first start: the lane's next Load builds it again, the next start
    writes them again.
  - **A flash lane's table (v1.59.1)**: the flash lane's PLE table (47.7 GiB, in `PLE_DIR`, `~/flashnext-ple`), which its
    launcher removes and writes again at each start, and the FP4-Local lane's copies of its n-gram table (32 GB, in
    `~/flash-local-ple` or `FLASH_LOCAL_PLE_DIR`, when the cache is on another disk). Only the files that launcher removes
    (`ple_table_*.bin` and their `.complete`) and the copies the lane lists (`.qwen38-ple-copies`) go: the folder can be
    one of yours. The flash lane's next start writes its table again, and needs that room free then. FP4-Local's next
    Load copies its table again, each file checked by its sha256; until then that lane does not start, and an update
    leaves it so.

  Two kinds are listed with no Delete, and say why. A lane's **compile cache** (`~/.config/qwen38/<lane>-cache`, from
  100 MiB up) is written by its engine as root, in its container: its row has the command that deletes it in a terminal,
  with the lane stopped, to copy (`sudo find <the cache> -mindepth 1 ! -user <you> -delete`); the lane's next start builds
  it again. The **speech lane**'s models and runtime have no Load to bring them back: `./install-speech.sh` does, as an
  update does.

  A Delete is refused while anything uses what it would remove: a lane that serves or starts with it, a running
  container (another project's too), a process whose command line names it, or that holds or maps one of its files (a
  checkpoint loaded by mmap keeps only its mapping), and for an
  image any container that starts from it, a stopped one too; and while docker or systemd does not answer, as whether
  something uses it is then not known. The job plans again when it is confirmed, asks the Hub
  or the registry again, and says the disk's free space after. A lane whose checkpoint, image or runtime went shows
  "not downloaded" or "not prepared", and its Load gets it back.

  **An update that waits for a lane's Load (v1.52.0).** An update downloads nothing large: when a lane's new release
  reads an image, a checkpoint, a draft or a runtime the box lacks, its new unit waits in `~/.config/qwen38/pending/`
  and the lane serves the release it served, at its next boot too. Its card says "An update waits for its Load, which
  downloads ...", and the Lanes view's badge reads "update". Its Load downloads what it lacks, puts the new unit in place
  (the 27B's by the cockpit, from its fixed staging path; a lane beside it by its own switch) and restarts the lane.

  **What another project of the box keeps.** `~/.config/qwen38/library-keep` names, one per line, a repository
  (`owner/name`) or an image (one of its names, a digest reference by 12 characters of its digest or more, or its id),
  then `# who uses it`. Library shows each "kept for ..." with no Delete, and the server refuses its Delete. Any
  project that shares the box writes its own lines:

  ```
  RadixArk/Qwen3.8-27B-NVFP4  # GTA, the live streams' brain
  lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97  # GTA
  ```

On a phone the rail is a drawer behind the menu button, controls are 44 px
targets, and the Agent view opens fullscreen (see "On a phone" below): the whole
box is operable from a hand.

**The privileged surface, stated plainly.** The unit actions need root, so the
installer writes `/etc/sudoers.d/qwen38-cockpit`: an exact argv allowlist,
no wildcard or regular expression (a CI step refuses `*`, `?`, `[` and `^` on its lines), validated with `visudo -c`
from a temp file before it lands so a bad render can never brick sudo. It covers
start/stop/restart and enable/disable of this repo's units, `daemon-reload`, the
writes `switch-model.sh` performs, one read-only forensics wrapper, kernel
journal reads, and the GPU clock cap (`nvidia-smi -lgc 0,<MHz>` at its three caps,
and `nvidia-smi -rgc`). `./uninstall.sh` removes it along with the unit and the wrapper.
If that surface is more than you want, do not install the cockpit: nothing else
in this repo depends on it.

**Self-restart is off by default** (`COCKPIT_AUTOHEAL=0` in the unit). This repo
spends a whole section on how a GB10 box freezes, so an engine that restarts
itself is not something an install should decide for you. Arm it once you know
what a wedge looks like on your box:

```bash
sudo systemctl edit qwen38-dashboard    # [Service] Environment=COCKPIT_AUTOHEAL=1
                                        # and Environment=COCKPIT_AUTOHEAL_GRACE=600
                                        # to keep a wedge up for forensics first
```

Remove it with `./uninstall.sh` (which takes the whole stack) or on its own:

```bash
sudo systemctl disable --now qwen38-dashboard
# a GPU clock cap the cockpit keeps (Machine view) is lifted: it holds until the next reboot otherwise
[ -f ~/.config/qwen38/cockpit-gpu-clock.json ] && sudo /usr/bin/nvidia-smi -rgc
rm -f ~/.config/qwen38/cockpit-gpu-clock.json
sudo rm -f /etc/systemd/system/qwen38-dashboard.service \
           /etc/sudoers.d/qwen38-cockpit /usr/local/bin/qwen38-pyspy-scheduler
sudo systemctl daemon-reload
```

## A start, watched

Since v1.59.1 a lane that starts says more than its stage, in the Lanes and Now views, the head
and the lane's own view. What it needs is read from files already there (the lane's cgroup,
`/proc/meminfo`) and from the GPU panel's one nvidia-smi query: no process more.

- **Its usual time.** The median of the starts this box recorded for that target, and how many
  they are ("about 1 min 20 left (median of 12 starts)"). Past it, "at its usual time". Past a
  quarter more than the median (30 s more on a short start), and more than every start recorded
  but the slowest by a tenth, **longer than usual**: on the reference box, 26 of the 733 starts
  of three months. With none recorded, the reference box's time stands in, and twice that
  (two minutes more at the least) is long.
- **What it does.** The bytes its container read from the disk and its checkpoint's size, the
  memory taken since the start (and what the last start took once ready), both with their rate,
  the GPU's use and power, and the last line of its log with its age (keys and tokens masked).
- **Barely moving.** While its weights load: for a minute, no log line, under 4 MiB/s of disk,
  of its own memory and of GPU memory, the GPU at rest, and either a fault beside it (the GPU's
  clock held low, an Xid in the kernel log) or its usual time past. Each of these must have been
  read: a box whose cgroups or nvidia-smi cannot be is told "longer than usual" at most. A
  compile, a graph capture, a warm-up and the start guard's wait for memory are never said to
  barely move. The red banner gives the facts unlike a start that served (the clock and what the
  driver says limits it, Xid errors and refused allocations since this start, a driver or kernel
  that is not the one this lane last started under, GPU memory another program holds, a slow
  disk), a pace when there is one, and what to do, with two buttons: its journal, its stop.
- **What a start leaves behind.** One that served is kept with its driver and kernel; one that
  was stopped or died before is on its lane's card ("Last start: stopped after 7 min 33 s while
  loading its weights, barely moving, NVIDIA driver 615.71.09") until one serves, and in the
  timeline. Both are in `~/.config/qwen38/cockpit-history.json` under keys of their own, which
  an older cockpit leaves as they are.

The case it comes from, 2026-11-29 on the reference box: under NVIDIA driver 615.71.09 the
Inkling 2 Mini lane sat in its weights for 7 min 33 s, then 6 min 41 s (232 s is usual), at
3 MiB/s where a start under 595.99.02 loads at 155, the GPU at 942 MHz and 5 W with the reason
bit 0x400 set, and the page said "about 0 s left". Under 595.99.02 the clock stayed at 942 MHz,
with no reason given, until the box's power was cut for a minute; the weights loaded at their
usual pace all the same. Replayed on what was recorded, the two starts are said within 40 s of
their weights for the clock and 72 s for not moving; the seven normal starts of the same lanes
under 595, and 306 weight loads and 16 days of serving of the month before, never.

**The GPU's clock.** The Machine view says what the driver says limits the GPU's clock, by NVML's
names (bit 0x400 is the reliability policy and 0x200 the board limit policy, named since NVML
13.5; a bit with no name known is given by its number), the driver's version and the kernel's. At
rest, idle and the software power cap, which a resting GB10 sets at 208 MHz, are not limits. A
lane that loads or answers while the clock stays under 40 % of its maximum for half a minute gets
an amber banner: a GB10 whose lane loads or serves reads 1,989 MHz at the least, capped at 2,000.

## The GPU clock cap

Since v1.47.0 the Machine view caps the GPU's clock: **None**, the factory setting and the
default, or 2,400, 2,200 or 2,000 MHz. A cap is a ceiling with no floor
(`nvidia-smi -lgc 0,<MHz>`), and None lifts it (`nvidia-smi -rgc`); each goes through its exact
line of the sudoers allowlist, after the sheet that shows the command. nvidia-smi applies it at
once, "regardless if an app is running" in its own words, so a generation in flight goes on at
the new clock. The view shows the clock nvidia-smi reads and, for each cap, what it cost and gave here:

| Cap | Clock read | tok/s, 4 streams | GPU watts | Hottest zone | tok/s, 1 stream | Prefill, tok/s |
|---|---|---|---|---|---|---|
| None | 2,502 MHz | 105.74 | 46.6 W | 92.6 °C | 56.20 | 2,078 |
| 2,400 MHz | 2,387 MHz | 105.87 | 35.9 W | 90.2 °C | 56.22 | 2,073 |
| 2,200 MHz | 2,190 MHz | 103.77 | 28.1 W | 86.6 °C | 55.50 | 2,027 |
| 2,000 MHz | 1,989 MHz | 103.15 | 22.8 W | 84.4 °C | 54.62 | 2,004 |
| None, again at the end | 2,494 MHz | 105.02 | 47.7 W | 93.2 °C | 56.38 | 2,080 |

*The reference box, 2026-11-11: the Qwen3.8 Flash-Next FP4-Local lane at 4 streams, the same
work at each cap, 48 answers of 1,200 tokens.* At 2,400 MHz the lane answered as fast as with no
cap (105.87 tok/s, against 105.74 and 105.02 for the two runs without one) for 10.7 W less on the
GPU and 2.4 °C less at the box's hottest zone; at 2,000 MHz it gave up 2.59 tok/s at 4 streams (2.4 %)
for less than half the GPU's watts and 8.2 °C less.

The clock nvidia-smi reads can lag behind a change of cap (still the old one 2 s after it on the reference box), up to
a minute. On the reference box an idle GPU still read 2,502 MHz two seconds after a cap of 2,000 MHz was set, and still
1,989 MHz just after that cap was lifted; after 51 to 111 s of rest, idle at 7 to 12 W, it read 2,392 MHz under a cap
of 2,400, 2,197 under 2,200, 1,989 under 2,000, and 2,411 MHz with no cap (51 s after the cap was lifted). Under driver
595.99.02 a GPU at rest reads its own idle clock instead, whatever the cap: 208 MHz at 3.8 W (2026-11-30). So a reading
above the cap just after it is set is not a cap that failed, and the view says one that stays more than 3 % above it two
minutes after. nvidia-smi can also refuse a cap and exit 0 ("Setting locked GPU clocks is not supported ...", "Treating
as warning and moving on."): that is said as the refusal it is, not as a cap that holds.

What this does not say yet: one lane was measured, a text one, with one run per cap (None twice,
first and last), and the image, video and 27B lanes are not measured. The watts are the GPU's
alone, as nvidia-smi reads them, not the whole box's. nvidia-smi warns, at each cap it sets, that
the persistence mode is disabled: on a box where nothing holds the GPU any more, the driver may
lose the cap, and the view would still say it is set. Not verified: the reference box keeps its
GPU active with its desktop. The cap set again at the cockpit's start was run from a start of the
cockpit, not from a cold boot of the box: if nvidia-smi cannot answer yet when the cockpit starts,
that try fails, the view says the kept cap is not set, and a click sets it.

MiniMax-H3-Image, not a lane yet then, was measured the same day,
one image at a time (10 at 2048x2048 and 3 at 4736x3552 per cap, no cap again at the end): 2,400
MHz changed nothing, and 2,000 MHz cost 8 % more time per image (16.86 s against 15.58 s, and 89.15
s against 82.87 s) for 28 to 34 % fewer GPU watts and a box's hottest zone at 87.7 °C against 97.0
°C at 2048x2048. Diffusion pays the cap more than text does.

A cap does not survive a reboot of the machine. The cockpit keeps the one you chose in
`~/.config/qwen38/cockpit-gpu-clock.json` and sets it again at its start, which is at boot, as a
job like any other (the dock and the Jobs list say "again at the cockpit's start"). Until that
job has run, or when it fails, the view says the cap is kept and not set, never that it holds.
When nvidia-smi does not answer within 20 s, at the start or at a click, the view says the cap
in effect is not known: the cockpit stops waiting, but nvidia-smi runs as root, out of its
reach, and may still set or lift the cap. None removes the file. The cockpit knows only the caps
it set: nvidia-smi's clock query gives the clock and the GPU's maximum (3,003 MHz on the
reference box), not a cap, so a cap set by hand outside the cockpit is not read back, and with
none set from the cockpit the view says just that.

A machine without `/usr/bin/nvidia-smi` offers no cap, and says why; None stays on while the
cockpit keeps a cap there, and forgets it without running anything. On a box whose sudoers
allowlist predates the cap, sudo refuses the call: the view says so, and the cockpit's installer
(`./dashboard/install-dashboard.sh` in the checkout) writes the four lines. `./install.sh` runs
it too, unless it leaves the cockpit out (`--no-cockpit`, `--no-service`, `--no-start`).
`./uninstall.sh` lifts the cap the cockpit keeps and removes its file, once the cockpit is
stopped and before its sudoers lines go.

## The Decide view: the typed-decisions endpoint, from a browser

`POST /v1/systemone` answers probabilities instead of text, and until this view the only way
to see one was curl. The view is the console for it, and it exercises the whole contract:

- **five prefilled examples**, one per shape the endpoint is actually used for: routing a
  support ticket, choosing an agent's next tool, moderating a comment, extracting a field,
  and an eight-option choice, the likely cause of an engine crash (labelled A to H: the
  labels only turn to two letters past 26 options)
- **an editor for all three question types**, with options and levels you can add and remove,
  so a question you are about to put in production can be tried before it is
- **the answer drawn as the distribution it is**: a bar per option, the pick and its
  confidence, and for a score the level the number lands on
- **the headers the contract has no room for**: how many branches the call fanned out to, how
  much of the model's first-token probability landed on a label, and how many tokens the
  radix cache served
- **the same call as a curl** that updates as you type and copies in one click, because the
  point of the view is the request, not the view

The measured comparison against the hosted Jev, task by task, is in BENCHMARKS.md.

The serving key never reaches the page. The browser sends the state and the questions to the
cockpit, and the cockpit calls the proxy with the key it already holds; a test asserts that a
body naming its own path or upstream changes neither. Availability is probed rather than
assumed, so a box whose proxy predates v6.19 is told why instead of looking broken.

**Image** is next to it: since v1.18.0 it drives Qwen-Image 2.1, the third lane, when that lane
serves (generation, editing with up to ten references, native RGBA; see
[docs/image-lane.md](image-lane.md)). **Video** drives MiniMax-H3, the fourth lane, when that lane
serves (text to video with joint video-and-audio, first/last-frame conditioning; see
[docs/video-lane.md](video-lane.md)).

## The Transcription view: speech to text, from a browser

**Transcription** drives the NVIDIA Nemotron Transcribe lane when it serves (see
[docs/transcribe-lane.md](transcribe-lane.md)). The lane answers on its own port (30036) with the
box's key, so the view never talks to it directly: the browser sends the audio file to the
cockpit's `POST /api/transcribe`, and the cockpit relays it to `/v1/audio/transcriptions` with the
key it reads from `~/.config/qwen38/api-key`, the way the image and video routes relay to their
lanes. The key is in neither the page nor any answer; a test asserts it.

- **an audio file, dropped or picked**, or **recorded from the microphone** in the browser. The
  lane reads wav, mp3 and flac (what its server sniffs at its pinned llama.cpp revision), so a
  file in anything else is refused in the page with the ffmpeg line that converts it; nothing is
  converted server-side. The microphone needs a secure context (HTTPS or localhost), so on the
  plain HTTP the cockpit is often served on, the button is disabled and says why, with no error,
  and with the SSH tunnel that brings the page to localhost.
  A recording is encoded as WAV (16 kHz mono PCM16) in the browser, because MediaRecorder gives
  webm or ogg, which the lane refuses.
- **the language**: detected by default, or chosen in a short list (French, English, and the
  other languages NVIDIA's card puts at its "Leading" level), sent as the two or three letter
  code the lane's server puts in its prompt.
- **the transcript**, with the same Copy button as the other fields, a `.txt` download, and the
  same call as a curl (the key read on the box, never printed). There is no `.srt`: the lane's
  answer at its pinned revision is `{"text": ...}` only, with no segments or timestamps, and any
  `response_format` but `json` is refused by its server.
- **the lane on demand**, like the other lanes: the card in the view says whether it serves, and
  offers the same Load journey as the Lanes view when it does not.
- **a bounded file**: 64 MiB of decoded audio (about 33 minutes at the 16 kHz mono the page
  records), refused before it is read, because the cockpit process shares the box's unified memory
  with the lane; one transcription at a time, as the lane serves one request at a time.

## The OCR view: documents read, from a browser

**OCR** drives the OvisOCR3 lane, which reads documents on the GPU beside the lane that serves when the box
holds both, in its turn otherwise (see [docs/ocr-lane.md](ocr-lane.md)). The browser sends each document to the cockpit's `POST /api/ocr`, and the
cockpit relays it to the lane's `/v1/ocr` on loopback, streaming its pages back as they are read; the lane
needs no key there, so none is sent, and the page holds none.

- **documents, dropped, picked, pasted or photographed**: PDFs and pictures (PNG, JPEG, WebP, TIFF), several
  at once, read one after the other as soon as they come. A HEIC photo or an Office file is refused in the
  page with what to do (save it as JPEG, as PDF).
- **what to read**: the modes the lane serves (text, tables and formulas placed on the page; Markdown; the
  text alone; the formulas; fields by name), and which pages, counted from 1.
- **each page beside what was read on it**, its blocks outlined on the page and lit together when the pointer
  is on one of them; the text as headings, lists, tables and formulas, or as its Markdown or JSON. A model's
  answer is never HTML of the page's: it is built node by node, its tables from their cells' text alone.
- **what leaves**: Copy (a page, or every page), `.md` and `.json` downloads, a `.csv` for each table (a cell a
  spreadsheet would run as a formula gets a quote first), Save for the agent (the Markdown in
  `~/ocr/<name>.md`, read and write for you alone, never replacing a file), and the same call as a command to
  run on the box (the key read there, never printed).
- **bounded**: 64 MiB a document, two documents relayed at once from every browser together (the next one
  waits its turn), because the cockpit holds a body while its pages are read.
- **the text lane back**: when no text lane serves (the OCR lane's Load stopped it, the box holding not both),
  the view says so and offers to load that lane again, or the boot lane; that Load stops the OCR lane first
  when the two do not fit. Nothing restarts by itself.

## The Speech card: the speech lane, started and stopped from the Lanes view

Under the lanes of the rack, the **Lanes** view has a card for the [speech lane](speech-lane.md)
since v1.58.0. That lane runs on the CPU beside whichever lane serves, so it is no lane of the
rack: it takes no turn on the GPU, has no Load and no boot to follow. The card says its unit's
state (running, stopped, failed, not installed), where its routes listen (`127.0.0.1:30024` unless
its installer was told otherwise, without a key), its recognizer and its default voice, and
whether it starts with the box. Its buttons are a unit's: **Start Speech** and **Stop Speech**
(`systemctl start` and `stop` of `qwen38-speech.service`, never blocked by the lane that serves),
**Start with the box** or **Do not start with the box** (`systemctl enable` and `disable`: it
holds 2.5 to 4.2 GB of host memory once running, by its recognizer, so that stays your choice), and **Journal**,
which opens its journal in the Logs view. Each asks first, with the command in sight, like every
action of the cockpit. The cockpit relays none of its audio routes: programs on the box reach
them, another machine through an SSH tunnel ([speech-lane.md](speech-lane.md)).

## Being told there is a newer version

A box that runs an old release does not know it. The answer existed from v1.6 in the
Library view, printed after a button press, which means it reached whoever already
suspected there was news. Since v1.15.2 the cockpit volunteers it: every six hours it
asks GitHub whether a newer release is published, and if there is one the banner strip
says so with the command that installs it, and a button that copies it. The Settings view
carries the same line permanently, next to the repo's own version, and the command with its
button: the one command of the README in its long form, get.sh from GitHub itself (get.alzeo.ai
redirects to that file, and a box already installed trusts no new party for its updates), run
from the checkout so that it updates that clone
(`./install.sh` alone fetches nothing: it installs the release already there again).

Two details decide whether this is useful or irritating. It compares version **numbers**,
not strings, so `v1.15.0` is correctly newer than `v1.9.0`, and it only speaks when the
published version is **strictly newer** than the installed one, because a box that
develops this repo is regularly ahead of the newest tag and would otherwise be nagged
forever. The installed release is the one the last `./install.sh` that ended well wrote
down in `~/.config/qwen38/installed.json` (since v1.36.0), not what the git tags or the
checkout's CHANGELOG.md say: the one-liner fetched main and no tag until v1.20.2, so a box it
updated described itself as the release it was first cloned at, and a `git pull` with no
install moved the CHANGELOG while the services ran the release before. A box no run of
v1.36.0 or later recorded says so ("before v1.36.0"), and a clone that moved on since the
last run is said to be ahead of what its services run. A box with no network says "latest
release unknown" rather than raising an alarm, and stops asking for a while instead of
spending a request every collection.

An install that runs is said as one (since v1.37.5). `./install.sh` keeps a file in
`~/.config/qwen38` while it lasts (`install-running.<pid>.json`: its process, the time that
process started, and the release it installs), and the cockpit believes it while that very
process lives, so a pid the system gives again later is not taken for it. The strip then says
"Installing v1.37.5." and since when, and holds back, while the run lasts, the banners that ask
for an update, for a run of the installer or for a restart of the cockpit; once it ends, the page
says what is left. An update of 1 h 45 on a new box, 144 GB of video to fetch, had run under the
orange banner that asked to run the installer. The next run removes the file of a run killed
outright.

Every command a banner asks to run sits apart from its sentence, with a button that copies it
(since v1.37.5). The Copy buttons work over plain HTTP too: a box opened by its LAN or Tailscale
address is no secure context for the browser, which gives such a page no clipboard API, and
every Copy button there said the browser refused. They copy through a selected text field there.

The same strip carries the other staleness a running cockpit can have: a `git pull`
under a live process leaves it serving new HTML against the Python it imported at start,
so its controls and its checks disagree. The banner names the files that changed and the
one command that fixes it.

And the staleness of the engine that serves. An update rewrites a lane's unit (what it runs
and how), a script the unit runs or the image it names, and leaves that engine serving, so a
box keeps answering through an update: what the update brought applies at the lane's next
start. The cockpit asks `engine-inputs.py`, the rule the installers go by, whether the engine
started after every input it reads was written (every 30 seconds, each `systemctl` or `docker`
call bounded at 5 s; for the vLLM lanes, also the auth middleware their installer counts too),
and when it did not, the strip says so and what changed, and the lane's card offers "Restart
<lane> to apply the update", a Load of one step: the restart alone, which leaves the lane enabled
at boot as it is. Nothing is said while a switch waits for its restart (the strip says what the
next start loads, and that Load applies both) or while the engine boots. The image and video
lanes' runtime, which their installer rebuilds, is not in this check yet: their installer says
when its restart is owed. The `[Unit]` lines that name the other lanes, which an added lane
rewrites in every unit, are not an input: the installers keep the unit's date when only they
change, and no restart is asked for them.

And the settings a box runs behind on (since v1.36.0). A value that only an older release's
default put on the box (the engine on every interface before v1.17.0, the native window before
v1.12.1, the flash lane's context tier before v1.19.0, the BF16 drafter before v1.9.0) stayed
there for good, said once in an update's output; the next update moves it to today's default,
unless the operator chose it. The cockpit reads the box against what its clone recommends, the
list every run prints before its first step (`./install.sh --plan` prints it alone and changes
nothing), and when the next update moves something the strip says so in orange, with what it
moves. Settings lists each difference, why it stays (recorded as a choice, never a default, a
setting of the site) or the variable that keeps it. Neither a box as recommended nor one that
differs by its operator's choices alone gets a banner: a choice is not a delay, and Settings caps
it in plain. While a setting differs that is not the site's, Settings also gives the command that
brings the box to the recommended state, choices included: the update's one command with
`-s -- --recommended`.

`COCKPIT_UPDATE_CHECK=0` turns the outbound check off. SECURITY.md names it as the one
request this stack makes that the operator did not type.

## On a phone

The cockpit is built for a hand as well as for a desk, and that is checked with a finger
rather than assumed. Below 980 px the rail is a drawer behind the menu button at the top
left: a tap opens it, a tap on a view shows that view and closes it, and a tap beside it or
Escape closes it. The head keeps what is serving and the engine actions, and the cards
stack. On a phone the request log shows one card per request, outcome beside time, and the
Library's wide tables stack into cards whose lines carry their column's name. Controls are
at least 44x44 CSS px, every form control is 16 px or larger (iOS Safari zooms the whole
page when a smaller one takes focus and never zooms back), heights use `dvh`, and the page
keeps clear of what an iPhone reserves: the notch or island in landscape, the home
indicator at the foot.

![The cockpit on a phone, with the drawer open over the Now view: the rail's eleven views in three groups, Operate, Create and Maintain](img/cockpit-phone.png)

The Agent view opens **fullscreen on a phone**, because there the view is the frame:
opencode gets the whole screen, held to the safe area, and **Back to the cockpit** brings
the rest back. That choice is remembered per device, so leaving fullscreen once makes the
embedded frame the default from then on; embedded, the frame fills what is left under the
view's buttons, or takes a screen and scrolls under the head when too little is. It never
opens fullscreen when the panel cannot load (a relay bound to another address, a stopped
server): covering the explanation with a blank frame would leave nothing to act on.

Two browser checks hold this. `dashboard/tests/touch-check.mjs` runs in CI against a
cockpit of its own: real touch events on five touch screens (four iPhone sizes and an iPad)
and a laptop, every rail item tapped where a finger lands, every control of every view
audited for anything covering it, and the safe areas emulated. It exists because every
earlier check switched views with `click()` from script, which ignores what covers an
element: on a phone the drawer's veil covered every rail item while every check stayed
green (found on the reference box's phone, 2026-09-30). `dashboard/tests/mobile-check.mjs`
runs against a live box, taps the same way, and measures the layout on four iPhone
geometries, the Agent view in both of its modes included. Run it against the address the
phone uses, so the Agent view behaves the way it does in a hand:

```bash
node dashboard/tests/touch-check.mjs                                          # a cockpit of its own
node dashboard/tests/mobile-check.mjs http://<the box's tailnet address>:30090
```

## The Agent view: opencode in the browser, behind the cockpit login

Since v1.7.0 the cockpit can hold opencode's own web interface, so a session on the
box runs from the laptop without a terminal: sessions, the project picker, file
diffs, the terminal panel, the same config, plugins, skills and MCP servers as the
`oc` command. Since v1.12 `install.sh` installs it with the cockpit whenever
opencode is on your PATH, and since v1.18.3 the installer puts the pinned opencode there
when there is none (docs/opencode.md); when it still is not, the installer says so
and skips that one view rather than failing an install that is otherwise up. Run
it by hand after installing opencode, or to retune it:

```bash
dashboard/install-agent.sh
```

Two pieces land, and the shape is the security model:

- **`opencode-web.service`** runs `opencode serve` as you on `127.0.0.1:4096`
  (`OPENCODE_PORT=`), with Basic credentials generated once into
  `~/.config/qwen38/opencode-web.env` (mode 0600). Nothing else ever reaches it,
  and the password never leaves the box. The unit carries your PATH and the same
  output-token cap as the `oc` launcher, so long thinking is not cut at 32,000.
- **The relay** inside the cockpit process listens on the box's own `127.0.0.1` (and `::1`) and on the
  address it is given, or on several, a comma between them (port `AGENT_PORT=30091`). Installed without `AGENT_BIND=`, that address is the tailnet's
  when the cockpit binds every interface or the tailnet, none beside the loopback when the cockpit
  is on loopback, and the cockpit's own address otherwise, so a cockpit bound to a
  LAN address puts the relay on the LAN too; `AGENT_BIND=` sets any other. Each address has a
  state of its own: the loopback answers while Tailscale is down, and a tailnet address that
  comes, goes or changes is followed.
  The relay answers a request only with a valid cockpit session cookie, refuses any
  foreign `Origin` and shows opencode its own in place of the browser's (opencode
  gives its terminal only to a page of its own host or of loopback), strips the
  cookie before forwarding, adds the credentials, and streams everything back:
  plain answers, the event stream, the WebSocket of the terminal panel. Its
  responses carry `frame-ancestors` naming the cockpit, so no other page can frame
  the interface.

The browser therefore sees one host for the cockpit and the relay (cookies ignore
ports): the Agent view frames the interface with no second login and no Basic-auth
prompt, which Chrome would block inside a cross-origin frame anyway. The one rule is that the
host the cockpit was opened by leads to the relay too:

| You open the cockpit by | The Agent view |
|---|---|
| `localhost` or `127.0.0.1` on the box's own screen | opens |
| the tailnet address, or the box's MagicDNS name | opens |
| an SSH tunnel or NVIDIA Sync | opens when the tunnel carries port 30091 too, on 30091 or on the port after the cockpit's |
| a proxy that speaks TLS (`tailscale serve`, Caddy, nginx) | opens when it carries the relay too, over https, on port 30091 or on the port after the page's (444 after 443) |
| the LAN address or the `.local` name, with the relay on the tailnet | says so, with what opens it: the tailnet address, the SSH command, the box's own screen |
| `[::1]` on the box's own screen | opens as `localhost`, where the cockpit sends on: a page's content policy has no name for an IPv6 address |
| another IPv6 literal | nothing: but for `::1`, the cockpit and the relay serve IPv4 only |

Since v1.59.1 the view frames nothing it has not reached: it asks the relay who it is
(`GET /__cockpit/relay`, an answer the cockpit's own pages alone can read), first without the session, and
frames it when it is this cockpit's. Before, it framed a grey screen by `localhost` on the box's own display, and
through a tunnel whatever program held that port on the computer, with the session. Out of reach, it says why and
what opens it, and opens by itself within 5 s once that is done.

The relay is not opened on a LAN by default, the agent behind it running commands as you over plain HTTP:
`AGENT_BIND=tailscale,<the box's LAN address> dashboard/install-agent.sh` puts it there beside the tailnet, and
`AGENT_BIND=<the box's LAN address>` in place of it, on a LAN you trust. A release before v1.60.0 reads one
address there and opens nothing on two: give it back one before going back to such a release.

A proxy in front has to pass WebSocket and the `Host` header as it came (nginx: `proxy_set_header Host $http_host;`):
the relay refuses an `Origin` that is not its own host, and lets a page frame it on the host the cockpit was opened by.

What the view shows: the state of the server and the relay, the served opencode
version and, after `opencode upgrade`, that a newer binary is installed with a
**Restart server** button (systemd restart, through the same exact-argv sudoers
allowlist as the other units, three more lines). **Fullscreen** makes the
interface cover the whole browser window; **Back to the cockpit** (drag it wherever
it is least in the way) or Escape brings the cockpit back, and a reload comes back the
way it was left. Prefer it to opening more browser tabs: every browser tab of the interface holds one permanent
event stream, browsers allow six connections per origin, and a sixth tab freezes
them all (the interface handles any number of sessions in one tab). **Open in a
new tab** still exists for a second screen. The Logs view reads the server's journal.

Permissions are opencode's own. Its defaults (opencode 1.18, 1.19) allow most tool
calls and ask before a tool touches a path outside the session's project and
when the same call repeats three times; the interface shows those prompts. For
the autonomy of the `oc` launcher's `--yolo` (a flag `opencode serve` rejects),
install with `AGENT_AUTO=1`: the unit then carries `OPENCODE_PERMISSION` set to
allow everything, which opencode honours, followed by this repo's shell and webfetch rules for
Alibaba Cloud's hosts and the cloud metadata addresses (v1.40.4, webfetch since v1.57.0). opencode merges it after the rules of your
config, `deny` included, so its `"*"` overrides them, unless your config has a
`"*"` of its own (that exception is 1.x's: on OpenCode 2 it overrides every deny of your
configs, SECURITY.md). On OpenCode 2 the web app's own **Auto-accept permissions** (its Settings,
General) approves what would be asked and keeps your deny rules: prefer it to `AGENT_AUTO=1`
when your configs deny anything ([agents-and-network.md](agents-and-network.md)). Your `opencode.json` gets those rules when it
is this repo's copy or lists its providers ([agents-and-network.md](agents-and-network.md)).
The view says which mode the running server applies. Re-runs remember the choice;
`AGENT_AUTO=0` turns it back off.

```bash
AGENT_AUTO=1 dashboard/install-agent.sh
```

Variables: `OPENCODE_PORT` (4096), `AGENT_PORT` (30091), `AGENT_BIND` (an address,
or `tailscale`, or several with a comma between), `AGENT_AUTO` (0 or 1), `AGENT_OUTPUT_TOKEN_MAX` (the output
ceiling; by default `./oc-limits.sh --max-out`, the largest limit any target asks for), `AGENT_PATH` (the PATH the service gets; yours by
default, plus the directories of the installed one, less what an editor's session puts on
its terminal's PATH, such as VS Code's remote CLI, since v1.22.7; an `AGENT_PATH` you set
is taken as given on that run). A re-run of either script keeps
what it finds installed unless a variable says otherwise: `install-agent.sh` both
ports, the relay's address, `AGENT_AUTO` and the service's PATH (since v1.18.7;
before, every `./install.sh` put them back on the defaults), and
`dashboard/install-dashboard.sh` the relay settings, the bind and the port. Remove
with:

```bash
sudo systemctl disable --now opencode-web.service
sudo rm -f /etc/systemd/system/opencode-web.service
DASH_AGENT_PORT=0 dashboard/install-dashboard.sh       # the cockpit without the relay
```

A browser check holds the view against a real opencode, in CI: `dashboard/tests/agent-bench.mjs`
fetches the opencode release `install.sh` pins (checked against its sha256), runs it on loopback with
a HOME, a config and a password of its own, and drives it through a dry-run cockpit whose relay answers
on 127.0.0.2, as a box's relay answers on its tailnet address: the relay's gate, the Agent tab, the
phone layer in the page opencode sends, and a terminal with a command run in it. A browser counts
127.0.0.2 as a secure context and an http:// tailnet address not: the page asked as from the tailnet
(no Sec-Fetch headers) is checked from node, but an API a browser keeps to secure contexts is not. opencode starts with
the command line of the unit `install-agent.sh` writes, so a flag a release refuses fails there first. It
needs Chrome; `AGENT_BENCH_TARBALL` lets it use a release already downloaded, and
`AGENT_BENCH_OPENCODE=<binary>` tries another release before it is pinned (OpenCode 2.1.3 does not start
with the unit's `--log-level INFO`, found that way on 2026-10-23). `dashboard/tests/agent-check.mjs` runs the same kind of checks against a live box:

```bash
node dashboard/tests/agent-bench.mjs                                          # its own opencode and cockpit
AGENT_BENCH_PIN=2 node dashboard/tests/agent-bench.mjs                        # the same, on the 2.x pin (the default)
node dashboard/tests/agent-check.mjs http://<the box's tailnet address>:30090
```

[Back to the README](../README.md)
