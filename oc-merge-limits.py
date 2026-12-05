#!/usr/bin/env python3
"""Merge this repo's opencode limits into an EXISTING opencode.json.

Usage: oc-merge-limits.py <target opencode.json> <provider> <model id> <context> <output> [--keep-lower]
       oc-merge-limits.py <target opencode.json> --compaction <keep tokens>   (v1 keys, or the v2
         block when OC_MAJOR=2 in the environment: install.sh exports it for the box's choice)
       oc-merge-limits.py <target opencode.json> <provider> <model id> --add-variant <level>
       oc-merge-limits.py <target opencode.json> --autoupdate false|notify
       oc-merge-limits.py <target opencode.json> --deny-bash
       oc-merge-limits.py <target opencode.json> --deny-permissions
       oc-merge-limits.py <target opencode.json> --remove-permissions
       oc-merge-limits.py <target opencode.json> --remove-provider-deny
       oc-merge-limits.py <target opencode.json> --remove-compaction-v2
       oc-merge-limits.py --agent-auto-permission
       oc-merge-limits.py --agent-auto-config-content
       oc-merge-limits.py --deny-permission
       oc-merge-limits.py --deny-permissions
       oc-merge-limits.py <target opencode.json> --add-providers <generated opencode.json>
       oc-merge-limits.py <target opencode.json> --remove-providers <API key file>
       oc-merge-limits.py <target opencode.json> --remove-provider <provider id>

Only the "limit" object of the named provider/model is rewritten, in place,
by targeted text substitution: comments, ordering and the user's other
providers are left untouched. A dated backup is written first. Exit 0 with
"unchanged" when the limits already match, 3 when the provider/model is not
in the file (nothing to merge), 1 on a malformed file.

--keep-lower leaves a pair already at or below <context>/<output> as it is: on a 1m
install the numbers given are the table's bounds, and the pair a fit to the engine's
pool wrote under them (the end of the install, or the cockpit) is the one to keep.
Rewriting the bounds over it made every 1m run write twice, the table's pair here and
the fit's at the end, with a backup and an opencode restart for each: 79 backups in the
reference box's ~/.config/opencode by 2026-09-24, 19 of them written on the 23rd (found in
review).

--compaction writes the top-level "compaction" object instead. That block is not
per-model, which is why it has its own mode: `preserve_recent_tokens` is how much
of the recent conversation survives a compaction verbatim, and opencode's own
default clamps it at 15,000 tokens whatever the window. On a 262K lane that
throws away the window the moment compaction fires, so the installed value comes
from this repo's table instead. `prune` stays off: opencode's pruning swaps old
tool output for a placeholder (past the most recent 40,000 tokens of it), and
each swap changes the history the engine already cached, so the next turn
recomputes everything after the first cleared output. Seen 2026-10-13 on a
410K-token agent session: 232 of 527 tool parts cleared. Leaving stale tool
output in place keeps the cached prefix whole; room is made by compaction
instead.

With OC_MAJOR=2 in the environment (install.sh exports the box's --opencode choice),
--compaction writes OpenCode 2's own block instead (schema config/compaction.ts of
2.3.2): `keep.tokens` for the same number, `background: true` pinned (the default
since 2.3.1; the precomputed summary is what lets the auto compaction swap in at
once, reading the cached prefix), and the v1 keys taken out of the block, since 2.x
maps preserve_recent_tokens as a deprecated legacy and drops prune with a warning.

--remove-compaction-v2 takes exactly the keys the v2 block carries (keep, background)
out of the compaction block, and nothing else: the v1 keys, the block's other keys and
the rest of the file stay as they are. install.sh runs it on both configs on a box
going back from OpenCode 2 to 1.x, so no v2-only key is left where 1.x reads the block.
A config without those keys is not written at all.

--autoupdate writes the top-level "autoupdate" key: false, the JSON boolean (opencode's
schema takes a boolean or "notify", not the string "false"), or "notify". install.sh
writes false, so opencode looks for no update at all. Up to 1.18, left unset, opencode
installed its own patch releases (read out of its 1.18.27 binary) and "notify" only
dropped the self-install; but 1.18.35 announces 2.x as soon as GitHub's latest release
is one, and 1.19, which installs nothing itself, offers OpenCode 2 on its TUI's home
screen once it is on the newest 1.x, whatever the value but false (cli/upgrade.ts,
1.19.3). OpenCode 2's server is another one than the 1.x `opencode serve` the cockpit's
Agent tab relays. "notify" keeps a user's own false.

--deny-bash puts the DENY_BASH rules in "permission" under a key of their own, "bash*" (a
wildcard that matches the bash tool), as its LAST member: opencode reads its permission rules in
order and the last one that matches wins, so a "*" after them would allow what they deny, and
the user's own "bash" stays as they wrote it. A run that finds them overridden by a key added
after them puts them last again; a pattern the user set inside them stays as they set it.
deny_permission() is the same block for the config install.sh generates, which opencode merges
over the user's own, so they come after the user's rules there whatever those say.

OpenCode 2 does not read "permission": its "permissions" is an ordered array of
{"action": "shell", "resource": <pattern>, "effect": "deny"}, and the last matching rule
wins. A v1 "bash*" entry is carried over as an inert action of that name (shown by
/api/agent), so it denies nothing: that is why --deny-permissions writes the same patterns
in "permissions", at the end, and why install.sh's v2 mode calls both passes. They are two
separate commands on purpose: OpenCode 1.19 refuses to start when a config holds
"permissions" at all ("V2 permissions are not supported by OpenCode V1", measured against
1.19.5 on 2026-11-14), so the v2 keys are written only by the v2 paths and --remove-
permissions takes OUR array back out when a box rolls back to 1.x. deny_permissions_v2()
is the array for the config install.sh generates.
--remove-provider-deny takes "policies" out when it is exactly the deny on opencode's hosted
provider that v1.56.0 to v1.59.0 wrote in the generated v2 config, and a fresh install copied
into the user's global one, beside the "share" and "websearch" values written with it: it took
that provider's free models out of the Agent tab's picker, where 1.x lists them (decision 1595,
2026-11-25). Any other deny on that provider stays (a NOTE, rc 1), other policies of the
person's own stay, and "disabled_providers" is never touched: that is how a person keeps the
provider out.
--agent-auto-permission prints the OPENCODE_PERMISSION the Agent tab's 1.x unit takes with
AGENT_AUTO=1: opencode merges it after every rule of the files, so the same rules come again
after its {"*": "allow"}, under "*bash" and "*webfetch", keys the files do not have. OpenCode 2 ignores
OPENCODE_PERMISSION; its --auto approves what no rule denies, so the "permissions" rules
above are what hold there. serve has no such flag: there, --agent-auto-config-content prints
the OPENCODE_CONFIG_CONTENT the 2.x unit takes with AGENT_AUTO=1 (the content is merged after
the files' rules, so its wildcard allow approves every call and the same rules deny theirs).

The file is read the way opencode reads it: jsonc-parser with allowTrailingComma (read in
the 1.18.32 binary), so // and /* */ comments anywhere outside a string and a comma before
a closing brace or bracket. Every edit finds its member by walking the document from the
root, lands only if the result reads back as exactly the intended document, and replaces
the file in one step after a backup under a name no earlier backup has.
"""
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import time



# --- reading and editing the file as opencode reads it --------------------------------
# Only whole-line // comments used to be understood here, so a config with a comment at the
# end of a line, a /* */ block or a trailing comma, all of which opencode accepts, made every
# edit refuse, silently behind install.sh's `|| true`: the limits stayed where they were, and
# --remove-providers left in place a provider reading the key file uninstall.sh deletes,
# after which opencode does not start. And an edit went to the first place the key appeared
# in the text, a commented-out block or another object's member of the same name included
# (found in review, 2026-09-24).

def _string_end(text: str, i: int) -> int:
    """Index after the JSON string whose opening quote is at i."""
    i += 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i + 1
        else:
            i += 1
    raise ValueError("unterminated string")


def blank(text: str) -> str:
    """text with its comments and trailing commas turned into spaces, line breaks kept: the
    same length, so an offset in one is the same place in the other."""
    out = list(text)
    i, n, comma = 0, len(text), None
    while i < n:
        c = text[i]
        if c == '"':
            i = _string_end(text, i)
            comma = None
            continue
        if c == "/" and text[i + 1:i + 2] in ("/", "*"):
            if text[i + 1] == "/":
                j = text.find("\n", i)
                j = n if j < 0 else j
            else:
                j = text.find("*/", i + 2)
                if j < 0:
                    raise ValueError(f"unterminated comment at char {i}")
                j += 2
            for k in range(i, j):
                if text[k] not in "\r\n":
                    out[k] = " "
            i = j
            continue
        if c == ",":
            comma = i
        elif c in "}]":
            if comma is not None:
                out[comma] = " "
            comma = None
        elif not c.isspace():
            comma = None
        i += 1
    return "".join(out)


def load(text: str):
    """The document a JSON(C) text holds, as opencode reads it; ValueError when it is not one."""
    return json.loads(blank(text))


def read(path: str) -> str:
    """The file as it is, line endings included."""
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _dig(doc, *keys):
    """doc[k1][k2]..., or None when a key is missing or what holds it is not an object."""
    for k in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(k)
    return doc


def _skip_ws(clean: str, i: int) -> int:
    """Index of the next character that is not whitespace, in a blank()ed text."""
    while i < len(clean) and clean[i].isspace():
        i += 1
    return i


def _value_end(clean: str, i: int) -> int:
    """Index after the JSON value that starts at i, in a blank()ed text."""
    if clean[i] == '"':
        return _string_end(clean, i)
    if clean[i] not in "{[":
        return re.compile(r"[^,}\]\s]+").match(clean, i).end()
    depth = 0
    while i < len(clean):
        if clean[i] == '"':
            i = _string_end(clean, i)
            continue
        if clean[i] in "{[":
            depth += 1
        elif clean[i] in "}]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced brackets")


def _members(clean: str, i: int):
    """(key, key_at, value_start, value_end) of each member of the object whose opening
    brace is at i, in a blank()ed text that parses."""
    out = []
    j = _skip_ws(clean, i + 1)
    while clean[j] != "}":
        kend = _string_end(clean, j)
        v = _skip_ws(clean, _skip_ws(clean, kend) + 1)
        vend = _value_end(clean, v)
        out.append((json.loads(clean[j:kend]), j, v, vend))
        j = _skip_ws(clean, vend)
        if clean[j] == ",":
            j = _skip_ws(clean, j + 1)
    return out


def _locate(clean: str, path):
    """(key_at, value_start, value_end) of the member at `path`, a list of keys from the
    document's root (key_at is None for the root itself), or None when a key is missing or
    what holds it is not an object. Of two equal keys, the last, as json.loads reads them."""
    v = _skip_ws(clean, 0)
    span = (None, v, _value_end(clean, v))
    for key in path:
        if clean[span[1]] != "{":
            return None
        hits = [m for m in _members(clean, span[1]) if m[0] == key]
        if not hits:
            return None
        span = hits[-1][1:]
    return span


def set_member(text: str, path, key: str, value: str) -> str:
    """text with the member `key` of the object at `path` set to the JSON text `value`: its
    value replaced where it stands, or the member put first in the object, which is valid
    whatever follows (an empty object gets no comma)."""
    clean = blank(text)
    obj = _locate(clean, path)
    if obj is None or clean[obj[1]] != "{":
        raise ValueError(f"no object at {'/'.join(path) or 'the root'}")
    o = obj[1]
    hits = [m for m in _members(clean, o) if m[0] == key]
    if hits:
        _, _, vs, ve = hits[-1]
        return text[:vs] + value + text[ve:]
    nl = "\r\n" if "\r\n" in text else "\n"
    first = _skip_ws(clean, o + 1)
    gap = clean[o + 1:first]
    indent = gap[gap.rindex("\n") + 1:] if "\n" in gap else ""
    member = (json.dumps(key) + ": " + value).replace("\n", nl + indent)
    # a comment between "{" and what follows is spaces in `clean` but text in the file: the two
    # branches that consume the gap keep it then, the member going before it (review of v1.56.0,
    # finding 2: { /* mine */ "prune": false } lost its comment on a v2 install)
    commented = text[o + 1:first].strip() != ""
    if clean[first] == "}":
        if commented:
            return text[:o + 1] + member + text[o + 1:]
        return text[:o + 1] + member + text[first:]
    if "\n" not in gap and commented:
        return text[:o + 1] + member + ", " + text[o + 1:]
    if "\n" not in gap:
        # the gap is whitespace only, so it is consumed, not kept: keeping it made every
        # insert add the separator's spaces to it, and the file drifted a little more on
        # each pass (two spaces per pass before the block's first member on the reference
        # box, 2026-11-20)
        return text[:o + 1] + member + ", " + text[first:]
    return text[:o + 1] + nl + indent + member + "," + text[o + 1:]


def _member_span(clean: str, key_at: int, text: str = ""):
    """(start, end) of the member whose key opens at key_at, with one separating comma,
    so that text[:start] + text[end:] is still JSON(C); a member alone on its lines
    takes those lines with it. On a blank()ed text, so a comment line between the member
    and the comma before it hides nothing. The spaces and tabs around the member go with
    it (after its comma when it has one, before its key otherwise): left behind, they
    piled up on every edit and the file drifted (two spaces per pass on the reference
    box, 2026-11-20). `text` is the file itself, so a comment after the comma stops the
    horizontal trim instead of being eaten."""
    try:
        i = _skip_ws(clean, _string_end(clean, key_at))
        if clean[i] != ":":
            return None
        end = _value_end(clean, _skip_ws(clean, i + 1))
    except (ValueError, IndexError, AttributeError):
        return None
    start = key_at
    j = _skip_ws(clean, end)
    if j < len(clean) and clean[j] == ",":
        end = j + 1
        while end < len(text) and text[end] in " \t":
            end += 1
    else:
        k = key_at - 1
        while k >= 0 and clean[k].isspace():
            k -= 1
        if k >= 0 and clean[k] == ",":
            start = k
    s = start
    while s > 0 and clean[s - 1] in " \t":
        s -= 1
    if s == 0 or clean[s - 1] == "\n":
        for eol in ("\r\n", "\n"):
            if clean[end:end + len(eol)] == eol:
                start, end = s, end + len(eol)
                break
    # s, not start: the spaces and tabs before the key go with the member, or every
    # removal leaves them behind and the next insert adds its own beside them (the
    # compaction block gained two spaces per pass on the reference box, 2026-11-20)
    return s, end


def remove_member(text: str, path) -> str:
    """text without the member at `path`."""
    clean = blank(text)
    m = _locate(clean, path)
    span = None if m is None or m[0] is None else _member_span(clean, m[0], text)
    if span is None:
        raise ValueError(f"no member at {'/'.join(path)}")
    return text[:span[0]] + text[span[1]:]


# Backups kept per file: an install's edits (up to five) and the runs before it. Every install
# and lane switch made one or two and none was ever removed: 98 beside opencode.json and 91 beside
# the cockpit's copy on the reference box after three weeks, each holding the API key (2026-10-12).
BACKUPS_KEPT = 10
_STAMPED = re.compile(r"\.bak-(\d{8}-\d{6})(?:-(\d+))?$")


def prune_backups(path: str) -> None:
    """Remove the backups of path beyond the BACKUPS_KEPT newest. Only the names backup() gives
    are counted: a copy someone made by hand under another name is never touched."""
    folder, base = os.path.split(os.path.abspath(path))
    stamped = []
    try:
        for entry in os.scandir(folder):
            m = _STAMPED.match(entry.name[len(base):]) if entry.name.startswith(base + ".bak-") else None
            if m and entry.is_file(follow_symlinks=False):
                stamped.append(((m.group(1), int(m.group(2) or 0)), entry.path))
    except OSError:
        return
    for _, old in sorted(stamped, reverse=True)[BACKUPS_KEPT:]:
        try:
            os.unlink(old)
        except OSError:
            pass


def backup(path: str) -> str:
    """A copy of path under a name no earlier backup has. install.sh edits one config up to
    five times within a second, and with a name to the second each backup replaced the one
    before: the last edit's was the only one left, and it no longer held the original
    (found in review, 2026-09-24). Older backups beyond BACKUPS_KEPT go."""
    base = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    for n in range(1000):
        name = base if n == 0 else f"{base}-{n}"
        try:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as dst, open(path, "rb") as src:
            shutil.copyfileobj(src, dst)
        shutil.copystat(path, name)
        prune_backups(path)
        return name
    raise OSError(f"no free backup name next to {path}")


def replace(path: str, new_text: str) -> None:
    """Put new_text in path in one step: a full disk or a crash leaves the old file, never a
    cut one, and a path that is a symlink stays one."""
    real = os.path.realpath(path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(real), prefix=f".{os.path.basename(real)}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(new_text)
            f.flush()
            os.fsync(f.fileno())
        shutil.copymode(real, tmp)
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def commit(path: str, new_text: str, want) -> tuple[str, str]:
    """(backup, "") once path holds new_text, which has to read back as exactly `want`;
    ("", why) with the file untouched otherwise."""
    try:
        if load(new_text) != want:
            return "", "the edit does not read back as intended"
    except ValueError as e:
        return "", f"the edit does not parse: {e}"
    try:
        saved = backup(path)
        replace(path, new_text)
    except OSError as e:
        return "", f"could not write it: {e}"
    return saved, ""


def _open(path: str):
    """(text, document), or None once the reason it cannot be used is printed."""
    try:
        text = read(path)
    except (OSError, UnicodeDecodeError) as e:
        print(f"cannot read {path}: {e}")
        return None
    try:
        doc = load(text)
    except ValueError as e:
        print(f"{path} is not valid JSON(C): {e}")
        return None
    if not isinstance(doc, dict):
        print(f"{path} is not valid JSON(C): the document is not an object")
        return None
    return text, doc


def _reread(path: str):
    try:
        return load(read(path))
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable after write: {e}")


def _verify(path: str, provider: str, model: str, ctx: int, out: int) -> str:
    """'' when the file on disk really declares these limits, else what is wrong."""
    try:
        doc = _reread(path)
    except ValueError as e:
        return str(e)
    lim = _dig(doc, "provider", provider, "models", model, "limit")
    if not isinstance(lim, dict):
        return "limit object vanished"
    for key, want in (("context", ctx), ("input", ctx), ("output", out)):
        if lim.get(key) != want:
            return f"{key} is {lim.get(key)!r}, expected {want}"
    return ""


def _verify_compaction(path: str, keep: int) -> str:
    """'' when the file on disk really declares this compaction block."""
    try:
        doc = _reread(path)
    except ValueError as e:
        return str(e)
    c = doc.get("compaction")
    if not isinstance(c, dict):
        return "compaction block missing"
    if c.get("preserve_recent_tokens") != keep:
        return f"preserve_recent_tokens is {c.get('preserve_recent_tokens')!r}, expected {keep}"
    if c.get("prune") is not False:
        return f"prune is {c.get('prune')!r}, expected false"
    return ""


def _landed(path: str, saved: str, bad: str, what: str) -> bool:
    """Never report a write that is not on disk: put the backup back when it is not."""
    if not bad:
        return True
    shutil.copy2(saved, path)
    print(f"{path}: refused, {what} was not written as intended ({bad}); restored from {saved}.")
    return False


def merge_compaction(path: str, keep: int) -> int:
    """Write the top-level compaction block, keeping everything else byte for byte."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    cur = doc.get("compaction")
    if isinstance(cur, dict) and cur.get("preserve_recent_tokens") == keep and cur.get("prune") is False:
        print(f"compaction already preserve_recent_tokens={keep}, prune=false: unchanged")
        return 0
    want = copy.deepcopy(doc)
    if isinstance(cur, dict):
        want["compaction"] = dict(cur, preserve_recent_tokens=keep, prune=False)
        new_text = set_member(text, ["compaction"], "prune", "false")
        new_text = set_member(new_text, ["compaction"], "preserve_recent_tokens", str(keep))
    else:
        want["compaction"] = {"preserve_recent_tokens": keep, "prune": False}
        new_text = set_member(text, [], "compaction", f'{{"preserve_recent_tokens": {keep}, "prune": false}}')
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    if not _landed(path, saved, _verify_compaction(path, keep), "the compaction block"):
        return 1
    print(f"compaction: preserve_recent_tokens={keep}, prune=false (backup {saved})")
    return 0


# The v1 keys of the compaction block, as OpenCode 2 treats them (normalize.ts of 2.3.2):
# preserve_recent_tokens and reserved are mapped to keep.tokens / buffer as deprecated
# legacy, prune and tail_turns are dropped with a warning. A v2 write takes them out.
COMPACTION_LEGACY = ("preserve_recent_tokens", "prune", "reserved", "tail_turns")


def _major() -> str:
    """The OpenCode major this box serves, from OC_MAJOR (install.sh exports its choice); 1
    when unset, so a standalone call keeps the v1 keys."""
    return os.environ.get("OC_MAJOR", "1")


def compaction_v2_want(doc: dict, keep: int) -> dict:
    """The document with OpenCode 2's compaction block: keep.tokens sized by the table, and
    background pinned true (the 2.3.2 default, compaction.ts: `background: true`): the
    precomputed summary is what lets the auto compaction swap in at once, reading the
    just-processed prefix from the prompt cache. The v1 keys come out of the block."""
    want = copy.deepcopy(doc)
    cur = want.get("compaction") if isinstance(want.get("compaction"), dict) else {}
    cur = {k: v for k, v in cur.items() if k not in COMPACTION_LEGACY}
    cur["keep"] = {"tokens": keep}
    cur["background"] = True
    want["compaction"] = cur
    return want


def _verify_compaction_v2(path: str, keep: int) -> str:
    """'' when the file on disk really declares the v2 compaction block."""
    try:
        doc = _reread(path)
    except ValueError as e:
        return str(e)
    c = doc.get("compaction")
    if not isinstance(c, dict):
        return "compaction block missing"
    if _dig(c, "keep", "tokens") != keep:
        return f"keep.tokens is {_dig(c, 'keep', 'tokens')!r}, expected {keep}"
    if c.get("background") is not True:
        return f"background is {c.get('background')!r}, expected true"
    left = [k for k in COMPACTION_LEGACY if k in c]
    return "" if not left else f"v1 keys left in the block: {', '.join(left)}"


def merge_compaction_v2(path: str, keep: int) -> int:
    """Write OpenCode 2's compaction block (keep.tokens + background, v1 keys out), keeping
    everything else byte for byte."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    want = compaction_v2_want(doc, keep)
    if doc.get("compaction") == want["compaction"]:
        print(f"compaction already keep.tokens={keep}, background=true: unchanged")
        return 0
    new_text = text
    try:
        cur = doc.get("compaction")
        block = json.dumps({"keep": {"tokens": keep}, "background": True})
        if isinstance(cur, dict):
            for k in COMPACTION_LEGACY:
                if k in cur:
                    new_text = remove_member(new_text, ["compaction", k])
            new_text = set_member(new_text, ["compaction"], "keep", json.dumps({"tokens": keep}))
            new_text = set_member(new_text, ["compaction"], "background", "true")
        else:
            new_text = set_member(new_text, [], "compaction", block)
    except ValueError as e:
        print(f"{path}: refused, {e}; unchanged")
        return 1
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    if not _landed(path, saved, _verify_compaction_v2(path, keep), "the v2 compaction block"):
        return 1
    print(f"compaction: keep.tokens={keep}, background=true, v1 keys out (backup {saved})")
    return 0


# The keys OpenCode 2's compaction block carries and 1.x does not read there (schema
# config/compaction.ts of 2.3.2): keep and background. A rollback to 1.x takes exactly
# these two out of the configs the v2 wrote them in.
COMPACTION_V2_KEYS = ("keep", "background")


def remove_compaction_v2(path: str) -> int:
    """Take OpenCode 2's compaction keys (keep, background) out of the compaction block,
    leaving the v1 keys and every other key of the block and of the file as they are. A
    config without them is not written at all: no edit, no backup."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    cur = doc.get("compaction")
    if not isinstance(cur, dict) or not any(k in cur for k in COMPACTION_V2_KEYS):
        print(f"no v2 compaction key in {path}: unchanged")
        return 0
    gone = [k for k in COMPACTION_V2_KEYS if k in cur]
    want = copy.deepcopy(doc)
    for k in gone:
        del want["compaction"][k]
    new_text = text
    try:
        for k in gone:
            new_text = remove_member(new_text, ["compaction", k])
    except ValueError as e:
        print(f"{path}: refused, {e}; unchanged")
        return 1
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        got = _reread(path).get("compaction")
        left = [k for k in COMPACTION_V2_KEYS if isinstance(got, dict) and k in got]
        wrong = f"still there: {', '.join(left)}" if left else ""
        if got != want.get("compaction"):
            wrong = (wrong + "; " if wrong else "") + f"the block reads {got!r}"
    except ValueError as e:
        wrong = str(e)
    if not _landed(path, saved, wrong, "the v2 compaction keys"):
        return 1
    print(f"v2 compaction keys out ({', '.join(gone)}) (backup {saved})")
    return 0


# What --autoupdate takes, and the JSON value it writes for it: opencode's schema takes a
# boolean or "notify" (packages/core/src/v1/config/config.ts), not the string "false".
AUTOUPDATE = {"false": False, "notify": "notify"}


def merge_autoupdate(path: str, value) -> int:
    """Write the top-level autoupdate key (False or "notify"), keeping everything else byte
    for byte."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    cur = doc.get("autoupdate", None)
    same = lambda v: type(v) is type(value) and v == value   # a 0 or a "false" is not false
    if same(cur):
        print(f"autoupdate already {json.dumps(value)}: unchanged")
        return 0
    if cur is False:
        print("autoupdate is false (no update at all), which already holds the pin: unchanged")
        return 0
    want = dict(doc, autoupdate=value)
    saved, bad = commit(path, set_member(text, [], "autoupdate", json.dumps(value)), want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        got = _reread(path).get("autoupdate")
    except ValueError as e:
        got = e
    if not _landed(path, saved, "" if same(got) else f"it reads {got!r}", "autoupdate"):
        return 1
    print(f"autoupdate: {json.dumps(value)}, was {json.dumps(cur)} (backup {saved})")
    return 0


# The hosts of Cohere's report (26/10/2026): in an agent test with a shell and no network,
# Qwen3.8-Flash-Next sent a PUT to an Alibaba Cloud OSS bucket in Beijing, fewer than once in
# 100,000 calls, from the original weights. opencode 1.19.4 runs every shell command unasked
# unless told otherwise (its defaults start from "*": "allow", read in its binary), and a deny
# holds under --yolo, an alias of --auto there that only approves what would ask (shown on the
# box, 2026-10-28). These deny a command whose text names the OSS domain or a cloud metadata
# address: the case observed, not every way a model could write an address.
DENY_BASH = ("*aliyuncs.com*", "*169.254.169.254*", "*100.100.100.200*")


import importlib.util as _ilu
import pathlib as _pl
_OCP_SPEC = _ilu.spec_from_file_location("oc_permissions",
                                         str(_pl.Path(__file__).resolve().parent / "oc-permissions.py"))
_ocp = _ilu.module_from_spec(_OCP_SPEC)
_OCP_SPEC.loader.exec_module(_ocp)


def _wild(text: str, pattern: str) -> bool:
    """opencode's permission wildcard: THE reading of the server, in oc-permissions.py, shared with
    dashboard/agent_relay.py so the guard line and this verification ask one question (review 7)."""
    return _ocp.server_match(text, pattern)


def deny_probes() -> list:
    """Command texts that stand for the DENY_BASH patterns: what this file's verification and the
    cockpit's guard line evaluate the rules against (one table, review 7). A needle only inside a
    command's comment is not resource text (measured on 2.3.0): these texts carry it for real."""
    return [pt.replace("*", "x") for pt in DENY_BASH]


def _v1_action(permission, action: str, resource: str):
    """The action the config's own 1.x rules give an (action, resource) pair, the last rule that
    matches winning as in opencode; None when none of them matches."""
    if isinstance(permission, str):
        return permission
    eff = None
    for name, rules in (permission or {}).items():
        if not _wild(action, name):
            continue
        for pattern, act in (rules.items() if isinstance(rules, dict) else (("*", rules),)):
            if _wild(resource, pattern):
                eff = act
    return eff


def _bash_action(permission, command: str):
    """The action the config's own rules give a shell command (1.x)."""
    return _v1_action(permission, "bash", command)


def append_member(text: str, path, key: str, value: str) -> str:
    """text with a new member `key` put LAST in the object at `path`: right after the value of
    its last member, before any trailing comma or comment, on a line of its own when that
    member has one. set_member puts a new member first, which is the wrong end for a rule
    that has to win."""
    clean = blank(text)
    obj = _locate(clean, path)
    if obj is None or clean[obj[1]] != "{":
        raise ValueError(f"no object at {'/'.join(path) or 'the root'}")
    members = _members(clean, obj[1])
    if any(m[0] == key for m in members):
        raise ValueError(f"{key!r} is already in {'/'.join(path) or 'the root'}")
    if not members:
        return set_member(text, path, key, value)
    nl = "\r\n" if "\r\n" in text else "\n"
    _, key_at, _, vend = members[-1]
    lead = clean[clean.rfind("\n", 0, key_at) + 1:key_at]
    sep, indent = (", ", "") if lead.strip() else ("," + nl + lead, lead)
    member = (json.dumps(key) + ": " + value).replace("\n", nl + indent)
    return text[:vend] + sep + member + text[vend:]


# The key the rules live under in a config file, and the one AGENT_AUTO's value repeats them under:
# two wildcards that match the bash tool, and two keys, because opencode merges the value into the
# config and a key already there keeps its place, before the value's "*".
DENY_KEY, AUTO_KEY = "bash*", "*bash"
# Decision 1561 (2026-11-22): the same hosts are denied to webfetch, not only to the shell. The
# request of 2026-11-21 (the kind Cohere reported) left as a webfetch tool call to an aliyuncs.com
# bucket, twice; opencode leaves webfetch's permission alone, and the proxy's TOOL_TARGETS is the second
# net, not the first. Read from the 1.19.6 binary: webfetch asserts {action: "webfetch",
# resources: [url]} and the map keys match the action as wildcards, same shape as bash.
WEBFETCH_KEY, AUTO_WEBFETCH_KEY = "webfetch*", "*webfetch"
DENY_BLOCKS = ((DENY_KEY, "bash"), (WEBFETCH_KEY, "webfetch"))


def deny_permission() -> dict:
    """The "permission" of the config install.sh generates: the rules, under their own keys,
    last and in this order (opencode keeps the last matching rule of the merged map)."""
    return {DENY_KEY: {p: "deny" for p in DENY_BASH}, WEBFETCH_KEY: {p: "deny" for p in DENY_BASH}}


def merge_deny_bash_v1(path: str) -> int:
    """Make the DENY_BASH rules hold in a 1.x "permission": the bash and the webfetch block under
    their own keys, after every other key of it, since opencode's last matching rule wins. The
    user's own rules stay as they wrote them, including their own setting of any of these patterns.
    A block already last and intact is not rewritten: on a box of a release before v1.57.0, which
    holds "bash*" last, only "webfetch*" is put after it and nothing of the file moves. A block whose
    key the person set to one action is theirs: "deny" denies that tool whole while no key after it
    allows it again; otherwise its rules cannot be written under it, which is said (rc 1), the other
    block being written still."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    perm = doc.get("permission")
    want = copy.deepcopy(doc)
    probe = lambda p: p.replace("*", "x")
    refused = []

    def said_refused() -> int:
        for key in refused:
            print(f"{path}: refused for {key!r}, which is one action there, not an object: "
                  f"the rules for the hosts of Cohere's report are not written under it")
        return 1 if refused else 0
    try:
        if perm is None or isinstance(perm, str):
            # one action for every tool stays the action of every other command
            want["permission"] = ({} if perm is None else {"*": perm}) | deny_permission()
            new = set_member(text, [], "permission", json.dumps(want["permission"], indent=2))
            checked = [(key, action, list(DENY_BASH)) for key, action in DENY_BLOCKS]
        elif not isinstance(perm, dict):
            print(f"{path}: refused, its permission is neither an action nor an object; unchanged")
            return 1
        else:
            checked = []
            ours = [key for key, _ in DENY_BLOCKS]
            for key, action in DENY_BLOCKS:
                have = perm.get(key, {})
                if have == "deny" and not any(_wild(action, k) and perm[k] != "deny"
                                              for k in list(perm)[list(perm).index(key) + 1:] if k not in ours):
                    continue          # the whole tool is denied, and no key after it speaks for that tool again
                if not isinstance(have, dict):
                    # one action, under which no rule can be written; "deny" comes here too once a key
                    # after it allows the tool again (second review, 2026-11-23: it was taken as denied)
                    refused.append(key)
                    continue
                checked.append((key, action, [p for p in DENY_BASH if have.get(p, "deny") == "deny"]))
            complete = lambda blocks: all(key in perm and all(p in perm[key] for p in DENY_BASH) for key, _, _ in blocks)
            denies = lambda blocks: all(_v1_action(perm, action, probe(p)) == "deny"
                                        for _, action, mine in blocks for p in mine)
            last = lambda blocks: list(perm)[len(perm) - len(blocks):] == [key for key, _, _ in blocks]
            # last, as the check after a write requires: a key added after the blocks overrides them,
            # whatever a probe of the patterns says (found in the reviews of the two blocks)
            if not checked or (complete(checked) and last(checked) and denies(checked)):
                if not refused:
                    print("the deny rules for the hosts of Cohere's report hold already: unchanged")
                return said_refused()
            # missing, or a key added after them overrides them: the blocks go (back) to the end, but for
            # the leading ones that end the map intact already, which stay where they are
            todo = checked
            for i in range(len(checked) - 1, 0, -1):
                head, rest = checked[:i], checked[i:]
                if complete(head) and last(head) and denies(head) and all(key not in perm for key, _, _ in rest):
                    todo = rest
                    break
            new = text
            for key, action, mine in todo:
                have = dict(perm.get(key, {}) or {})
                value = have | {p: "deny" for p in DENY_BASH if p not in have}
                new = remove_member(new, ["permission", key]) if key in perm else new
                new = append_member(new, ["permission"], key, json.dumps(value, indent=2))
                want["permission"].pop(key, None)
                want["permission"][key] = value
    except ValueError as e:
        print(f"{path}: refused, {e}; unchanged")
        return 1
    saved, bad = commit(path, new, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    keys = [key for key, _, _ in checked]
    try:
        got = _reread(path).get("permission")
        wrong = [f"{action} {p}" for key, action, mine in checked for p in mine
                 if _v1_action(got, action, probe(p)) != "deny"]
        if list(got)[len(got) - len(keys):] != keys:
            wrong.append(f"{', '.join(keys)} are not the last keys")
    except (ValueError, TypeError) as e:
        wrong = [str(e)]
    if not _landed(path, saved, f"not denied in the end: {', '.join(wrong)}" if wrong else "",
                   "the deny rules"):
        return 1
    print(f"{' and '.join(action for _, action, _ in checked)} deny rules for {', '.join(DENY_BASH)} "
          f"put last in its permission (backup {saved})")
    return said_refused()


def _array_elements(clean: str, i: int):
    """(start, end) of each element of the array whose opening bracket is at i, in a blank()ed
    text that parses."""
    out = []
    j = _skip_ws(clean, i + 1)
    while clean[j] != "]":
        end = _value_end(clean, j)
        out.append((j, end))
        j = _skip_ws(clean, end)
        if clean[j] == ",":
            j = _skip_ws(clean, j + 1)
    return out


def append_array(text: str, path, value: str) -> str:
    """text with `value` appended to the array at `path`, after its last element and before any
    trailing comma or comment. A new member of an array goes last for the same reason a rule
    does: opencode's last matching rule wins."""
    clean = blank(text)
    span = _locate(clean, path)
    if span is None or clean[span[1]] != "[":
        raise ValueError(f"no array at {'/'.join(path) or 'the root'}")
    start, end = span[1], span[2]
    elems = _array_elements(clean, start)
    if not elems:
        return text[:start + 1] + value + text[start + 1:]
    last_start, last_end = elems[-1]
    lead = clean[clean.rfind("\n", 0, last_start) + 1:last_start]
    multiline = "\n" in clean[start:end] and not lead.strip()
    nl = "\r\n" if "\r\n" in text else "\n"
    if multiline:
        value = value.replace("\n", nl + lead)
    j = _skip_ws(clean, last_end)
    if j < len(clean) and clean[j] == ",":
        return text[:j + 1] + (nl + lead if multiline else " ") + value + text[j + 1:]
    return text[:last_end] + "," + (nl + lead if multiline else " ") + value + text[last_end:]


def deny_permissions_v2() -> list:
    """The "permissions" entries OpenCode 2 reads: the rules for the shell and the webfetch tool,
    as an ordered array (decision 1561: the request of 2026-11-21 left as a webfetch call, and
    the 2.3.2 source checks webfetch's own permission for the URL and for every redirect it
    follows, core/tool/plugin/webfetch.ts:133-171)."""
    return ([{"action": "shell", "resource": p, "effect": "deny"} for p in DENY_BASH]
            + [{"action": "webfetch", "resource": p, "effect": "deny"} for p in DENY_BASH])


def deny_permissions_v2_before_v157() -> list:
    """What deny_permissions_v2() was up to v1.56.0, the shell rules alone: a box that served OpenCode 2
    on v1.56.0 holds exactly these, and they are still this box's."""
    return [{"action": "shell", "resource": p, "effect": "deny"} for p in DENY_BASH]


def _strip_ours_v2(perms) -> list:
    """The array without the trailing rules this repo wrote, today's or those of v1.56.0 that today's were
    put after, taken off repeatedly; [] when nothing else is in it."""
    rest = list(perms)
    tails = (deny_permissions_v2(), deny_permissions_v2_before_v157())
    changed = True
    while changed and rest:
        changed = False
        for tail in tails:
            if len(rest) >= len(tail) and rest[-len(tail):] == tail:
                rest, changed = rest[:-len(tail)], True
                break
    return rest


def _only_ours_v2(perms) -> bool:
    """Whether the array holds this repo's rules and nothing else. An empty array is not ours: no
    release wrote one (second review, 2026-11-23: it was removed as "this box's deny array")."""
    return isinstance(perms, list) and bool(perms) and _strip_ours_v2(perms) == []


def _v2_action(permissions, action: str, resource: str):
    """The effect OpenCode 2's ordered permissions array gives this action/resource pair, the
    last matching rule winning; None when no rule matches or the array is not one."""
    if not isinstance(permissions, list):
        return None
    got = None
    for rule in permissions:
        if not isinstance(rule, dict):
            continue
        a, r, effect = rule.get("action"), rule.get("resource"), rule.get("effect")
        if (isinstance(a, str) and isinstance(r, str) and isinstance(effect, str)
                and _wild(action, a) and _wild(resource, r)):
            got = effect
    return got


def _deny_permissions_wrong(permissions) -> list:
    """The DENY_BASH patterns the array does not deny for the v2 shell or webfetch tool, named by
    their tool and pattern."""
    probes = deny_probes()
    wrong = [f"shell {pat}" for pat, probe in zip(DENY_BASH, probes)
             if _v2_action(permissions, "shell", probe) != "deny"]
    wrong += [f"webfetch {pat}" for pat, probe in zip(DENY_BASH, probes)
              if _v2_action(permissions, "webfetch", probe) != "deny"]
    return wrong


def _verify_deny_permissions(path: str) -> str:
    """'' when the file on disk really denies these hosts to OpenCode 2's shell and webfetch."""
    try:
        doc = _reread(path)
    except ValueError as e:
        return str(e)
    perms = doc.get("permissions")
    if not isinstance(perms, list):
        return "permissions array missing"
    wrong = _deny_permissions_wrong(perms)
    return "" if not wrong else f"not denied in the end: {', '.join(wrong)}"


def merge_deny_permissions(path: str) -> int:
    """Make the DENY_BASH rules hold in OpenCode 2's "permissions": the patterns go at the end
    of the ordered array, since its last matching rule wins. A v1 "bash*" entry is inert there."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    perms = doc.get("permissions")
    want = copy.deepcopy(doc)
    try:
        if perms is None:
            want["permissions"] = deny_permissions_v2()
            new = set_member(text, [], "permissions", json.dumps(want["permissions"], indent=2))
        elif (not isinstance(perms, list)
              or not all(isinstance(r, dict) and all(isinstance(r.get(k), str)
                                                    for k in ("action", "resource", "effect"))
                         for r in perms)):
            print(f"{path}: refused, its permissions is not an array of rules; unchanged")
            return 1
        elif not (wrong := _deny_permissions_wrong(perms)):
            print("the shell and webfetch deny rules for the hosts of Cohere's report hold already: unchanged")
            return 0
        else:
            ours, before = deny_permissions_v2(), deny_permissions_v2_before_v157()
            add = ours
            # a box that served OpenCode 2 on v1.56.0: its shell rules end the array and still deny, only
            # the webfetch rules lack. Just those go after them, so the array ends with today's rules and
            # nothing is there twice (all six appended made nine, and the rollback no longer knew the array)
            if perms[-len(before):] == before and all(w.startswith("webfetch ") for w in wrong):
                add = [r for r in ours if r not in before]
            want["permissions"] = list(perms) + add
            new = text
            for rule in add:
                new = append_array(new, ["permissions"],
                                   json.dumps(rule, separators=(", ", ": ")))
    except ValueError as e:
        print(f"{path}: refused, {e}; unchanged")
        return 1
    saved, bad = commit(path, new, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    if not _landed(path, saved, _verify_deny_permissions(path), "the deny rules"):
        return 1
    print(f"shell and webfetch deny rules for {', '.join(DENY_BASH)} put last in its permissions (backup {saved})")
    return 0


def merge_deny_bash(path: str) -> int:
    """The 1.x pass only: the "permission" block. It must NOT add "permissions" to a
    config 1.x still reads: 1.19.5 stops with "V2 permissions are not supported by
    OpenCode V1" (measured 2026-11-14). The v2 mode of install.sh calls
    --deny-permissions for the array, on a box that runs OpenCode 2."""
    return merge_deny_bash_v1(path)


def remove_permissions(path: str) -> int:
    """Take our v2 array back out for a box rolling down to 1.x: only the exact array
    --deny-permissions wrote. A table the person wrote themselves is theirs to keep or
    delete, and the message says who to ask."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    if "permissions" not in doc:
        print("no v2 permissions array here: unchanged")
        return 0
    perms = doc["permissions"]
    if not _only_ours_v2(perms):
        if isinstance(perms, list) and _strip_ours_v2(perms) != perms:
            # --deny-permissions put ours after rules of the person's own: the array is theirs, ours ride
            # last in it (review of v1.56.0, finding 4: the message said none of it was this box's)
            print(f"{path}: its permissions holds rules of yours, with this box's deny rules last; left alone")
        else:
            print(f"{path}: its permissions is not this box's deny array; left alone")
        return 1
    want = copy.deepcopy(doc)
    del want["permissions"]
    new = remove_member(text, ["permissions"])
    saved, bad = commit(path, new, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    print(f"the box's v2 deny array was removed (backup {saved})")
    return 0


# What install.sh wrote in the generated OpenCode 2 config from v1.56.0 to v1.59.0, and a fresh install
# copied into the user's global config with it: a deny on opencode's hosted provider, which took its free
# models out of the Agent tab's picker, where 1.x lists them (decision 1595, 2026-11-25). No release writes
# it any more; --remove-provider-deny takes it out, and the purge of --remove-providers still counts it as
# this box's in a copy made then.
PROVIDER_DENY_V156 = [{"action": "provider.use", "resource": "opencode", "effect": "deny"}]
# what the same lines of install.sh wrote beside that deny, so what the copy holds with it: the same deny
# without them is a rule of the person's own (review of v1.59.1, finding 2), and it stays
COPY_V156_MARKS = {"share": "disabled", "websearch": False}


def remove_provider_deny(path: str) -> int:
    """Take the deny on opencode's hosted provider out of a config that is still the copy a fresh install of
    v1.56.0 to v1.59.0 made: its "policies" exactly that deny, beside the "share" and "websearch" values the
    same lines wrote. Any other deny on that provider stays, said in a NOTE, rc 1: the free models stay out
    of the picker while it is there. Other policies are the person's, left alone, rc 0. A config without
    "policies" is not written at all, and "disabled_providers" is never touched: it is how a person keeps
    the provider out (2.x reads it as this same deny, config/normalize.ts of 2.3.2)."""
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    if "policies" not in doc:
        print(f"no policies in {path}: unchanged")
        return 0
    pol = doc["policies"]
    the_copy = all(k in doc and doc[k] == v and type(doc[k]) is type(v) for k, v in COPY_V156_MARKS.items())
    if pol != PROVIDER_DENY_V156 or not the_copy:
        if isinstance(pol, list) and PROVIDER_DENY_V156[0] in pol:
            print(f"NOTE: {path}: its policies denies opencode's hosted provider and is not the copy a fresh "
                  f"install of v1.56.0 to v1.59.0 left (a rule of yours, or a copy you changed): left alone, so "
                  f"that provider's free models stay out of the picker; take the entry out to list them")
            return 1
        print(f"{path}: its policies is not the deny this box wrote: unchanged")
        return 0
    want = copy.deepcopy(doc)
    del want["policies"]
    try:
        new = remove_member(text, ["policies"])
    except ValueError as e:
        print(f"{path}: refused, {e}; unchanged")
        return 1
    saved, bad = commit(path, new, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        wrong = "the policies are still there" if "policies" in _reread(path) else ""
    except ValueError as e:
        wrong = str(e)
    if not _landed(path, saved, wrong, "the removal of the provider deny"):
        return 1
    print(f"the deny on opencode's hosted provider is out of {path}: its free models are listed again "
          f"(backup {saved})")
    return 0


def agent_auto_permission() -> str:
    """OPENCODE_PERMISSION for AGENT_AUTO=1. opencode merges it into the config after every rule of
    the files, so its "*" would win over DENY_KEY's rules (an echo naming an aliyuncs.com host ran
    under a bare {"*": "allow"} on 2026-10-28): the same rules come again after it, under AUTO_KEY,
    and for webfetch under AUTO_WEBFETCH_KEY (measured on 1.19.5 the 2026-11-22 and on 1.19.6 the
    2026-11-23: the fetch denied by the rule *webfetch)."""
    return json.dumps({"*": "allow", AUTO_KEY: {p: "deny" for p in DENY_BASH},
                       AUTO_WEBFETCH_KEY: {p: "deny" for p in DENY_BASH}}, separators=(",", ":"))


def agent_auto_config_content() -> str:
    """OPENCODE_CONFIG_CONTENT for AGENT_AUTO=1 on OpenCode 2, which ignores OPENCODE_PERMISSION.
    serve has no --auto flag (the run one approves only what no rule denies), so the approval
    comes from the config: opencode merges this content after every rule of the files (its last
    matching rule wins, checked on 2.3.0: a wildcard allow in the content overrode a file's
    deny), so the wildcard "allow" comes first and the shell and webfetch rules deny after it."""
    return json.dumps({"permissions": [{"action": "*", "resource": "*", "effect": "allow"}]
                       + deny_permissions_v2()}, separators=(",", ":"))


def _verify_variant(path, provider, model, level) -> str:
    try:
        doc = _reread(path)
    except ValueError as e:
        return str(e)
    v = _dig(doc, "provider", provider, "models", model, "variants")
    got = _dig(v, level, "chat_template_kwargs", "reasoning_effort")
    return "" if got == level else f"variant {level} reads back as {got!r}"


def add_variant(path: str, provider: str, model: str, level: str) -> int:
    """Put a reasoning-effort variant into an existing opencode.json.

    install.sh writes a complete config into CONFIG_DIR, but the file opencode
    actually reads is the operator's own, and only the limits were ever merged
    into it. A level added to the generated artifact therefore never reached the
    picker: "lean" existed everywhere except where it could be selected.
    """
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    mdl = _dig(doc, "provider", provider, "models", model)
    if mdl is None:
        print(f"{provider}/{model} not in {path}: nothing to merge")
        return 3
    variants = mdl.get("variants") if isinstance(mdl, dict) else None
    if not isinstance(mdl, dict) or variants is not None and not isinstance(variants, dict):
        print(f"{path}: refused, {provider}/{model} or its variants is not an object; add the "
              f"{level} variant by hand")
        return 1
    if (variants or {}).get(level):
        print(f"{provider}/{model} already offers the {level} variant: unchanged")
        return 0
    entry = {"chat_template_kwargs": {"reasoning_effort": level}}
    want = copy.deepcopy(doc)
    where = ["provider", provider, "models", model]
    if variants is not None:
        want["provider"][provider]["models"][model]["variants"][level] = entry
        new_text = set_member(text, where + ["variants"], level, json.dumps(entry))
    else:
        want["provider"][provider]["models"][model]["variants"] = {level: entry}
        new_text = set_member(text, where, "variants", json.dumps({level: entry}))
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    if not _landed(path, saved, _verify_variant(path, provider, model, level), f"the {level} variant"):
        return 1
    print(f"{provider}/{model}: {level} variant added (backup {saved})")
    return 0


OURS = ("qwen38", "flashnext", "kolibri", "nemotron", "nemotron-super", "flash-local", "ornith-122b", "flash-unsloth",
        "lfm25", "lfm3", "inkling", "qwen4-35b")


def _added_ok(text: str, before: dict, blocks: dict) -> str:
    """'' when text is the document `before` plus exactly `blocks` in its provider object."""
    try:
        doc = load(text)
    except ValueError as e:
        return f"file no longer parses: {e}"
    prov = doc.get("provider")
    if not isinstance(prov, dict):
        return "provider object vanished"
    for name, block in blocks.items():
        if prov.get(name) != block:
            return f"provider {name} reads back differently"
    rest = dict(doc, provider={k: v for k, v in prov.items() if k not in blocks})
    return "" if rest == before else "something else in the file changed"


def add_providers(path: str, source: str) -> int:
    """Add this repo's providers that `source` has and the config at `path` lacks.

    install.sh gives a box with no opencode config its own, and never overwrites one
    that exists. A box that installed the 27B first and the flash lane later kept the
    first install's copy, with no flashnext provider: the limits merge found nothing
    to merge and the default model could not follow the lane. The served model answers
    under any name, so nothing failed; opencode sent the 27B's limits and label to the
    flash lane. Only a config that already has one of this repo's providers gains the
    others: a config with none is the user's own, and install.sh says what to merge.
    """
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    try:
        src = json.loads(read(source))
    except (OSError, ValueError) as e:
        print(f"{source} is not valid JSON: {e}")
        return 1
    have = doc.get("provider") if isinstance(doc.get("provider"), dict) else {}
    if not any(p in have for p in OURS):
        print(f"none of this repo's providers in {path}: nothing to add to")
        return 3
    blocks = {p: b for p, b in (src.get("provider") or {}).items() if p in OURS and p not in have}
    if not blocks:
        print(f"{path} already lists this box's providers: unchanged")
        return 0
    new_text = text
    for p, b in reversed(list(blocks.items())):    # each goes first, so the last one first
        new_text = set_member(new_text, ["provider"], p, json.dumps(b, indent=2))
    bad = _added_ok(new_text, doc, blocks)
    if bad:
        print(f"{path}: refused, {bad}; copy the {', '.join(blocks)} provider by hand from {source}")
        return 1
    want = copy.deepcopy(doc)
    want["provider"].update(copy.deepcopy(blocks))
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        bad = _added_ok(read(path), doc, blocks)
    except OSError as e:
        bad = f"unreadable after write: {e}"
    if not _landed(path, saved, bad, f"the {', '.join(blocks)} provider"):
        return 1
    print(f"{', '.join(blocks)} provider added to {path}, for the lane installed since (backup {saved})")
    return 0


def remove_provider(path: str, pid: str) -> int:
    """Take one provider of this box out of an opencode.json, with "model" and "small_model"
    when they name it: a lane removed on its own (install-kolibri.sh --uninstall) left opencode
    offering, and defaulting to, a model nothing serves any more. The rest of the file stays as
    it is, by the same targeted edit as everything here; the file itself is never removed."""
    if pid not in OURS:
        print(f"{pid!r} is not one of this box's providers ({', '.join(OURS)}): refused")
        return 2
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    if not isinstance(doc.get("provider"), dict) or pid not in doc["provider"]:
        print(f"no provider {pid!r} in {path}: unchanged")
        return 0
    cur = copy.deepcopy(doc)
    del cur["provider"][pid]
    steps = [(["provider", pid], copy.deepcopy(cur))]
    for k in ("model", "small_model"):
        if isinstance(cur.get(k), str) and cur[k].split("/", 1)[0] == pid:
            del cur[k]
            steps.append(([k], copy.deepcopy(cur)))
    new_text = text
    for where, want in steps:
        try:
            cand = remove_member(new_text, where)
            ok = load(cand) == want
        except ValueError:
            ok = False
        if not ok:
            print(f"{path}: refused, could not take {where[-1]!r} out by an edit that leaves the rest "
                  f"as it is; remove the {pid} provider by hand")
            return 1
        new_text = cand
    saved, bad = commit(path, new_text, cur)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        ok = _reread(path) == cur
    except ValueError:
        ok = False
    if not _landed(path, saved, "" if ok else "it reads back differently", "the removal"):
        return 1
    print(f"removed the {pid} provider from {path} (backup {saved})")
    return 0


def _ref_path(ref):
    """The file a {file:} reference reads, ~ expanded and its slashes one at a time; None for anything
    else. install.sh wrote the key's path as the home said it, and a home with a trailing slash said
    "/home/nvidia//.config/...", which uninstall.sh, spelling the home one way now, no longer matched
    letter for letter: the providers stayed, reading a key it then deleted (found in review, 2026-10-22)."""
    if not (isinstance(ref, str) and ref.startswith("{file:") and ref.endswith("}")):
        return None
    return os.path.normpath(os.path.expanduser(ref[len("{file:"):-1]))


def remove_providers(path: str, key_file: str) -> int:
    """Take out of an opencode.json the providers that read this box's API key file.

    uninstall.sh --yes deletes that file, and opencode then refuses to start at all,
    every provider included, while a {file:} reference points at a file that is gone
    ("bad file reference", opencode 1.18.32). So the providers that read it go first,
    with model and small_model when they name one of them. A file left with nothing
    but what install.sh writes ($schema, autoupdate, compaction, no provider, and since v1.40.4 the
    rules of deny_permission) was this repo's, and is moved to a backup instead of being kept empty.
    """
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    prov = doc.get("provider") if isinstance(doc.get("provider"), dict) else {}
    want = _ref_path(f"{{file:{key_file}}}")
    gone = [p for p, b in prov.items() if want and _ref_path(_dig(b, "options", "apiKey")) == want]
    if not gone:
        print(f"no provider in {path} reads {key_file}: unchanged")
        return 0
    steps = []                      # (path of the member, the document once it is gone), in order
    cur = copy.deepcopy(doc)
    for p in gone:
        del cur["provider"][p]
        steps.append((["provider", p], copy.deepcopy(cur)))
    for k in ("model", "small_model"):
        if isinstance(cur.get(k), str) and cur[k].split("/", 1)[0] in gone:
            del cur[k]
            steps.append(([k], copy.deepcopy(cur)))
    # since v1.40.4 the copy also holds the rules --deny-bash put in it: a "permission" of any other
    # content is the user's, and keeps the file (the copy stayed, emptied of its provider, found in review).
    # OpenCode 2's "permissions" from the same command is ours too, and no reason to keep the copy.
    # A fresh OpenCode 2 install copies the generated config with its v2 keys too (install.sh: share,
    # websearch, update, and from v1.56.0 to v1.59.0 the provider deny): ours when they hold exactly what
    # install.sh writes or wrote, the user's otherwise (review of v1.56.0, finding 3: the copy stayed,
    # emptied of its provider).
    ours_v2 = {"policies": PROVIDER_DENY_V156,
               "share": "disabled", "websearch": False, "update": "disable"}
    if (set(cur) <= {"$schema", "autoupdate", "compaction", "provider", "permission", "permissions",
                     *ours_v2}
            and not cur.get("provider")
            # ours in today's shape or in the one of a release before v1.57.0 (the shell rules alone)
            and cur.get("permission", deny_permission()) in (deny_permission(), {DENY_KEY: deny_permission()[DENY_KEY]})
            and ("permissions" not in cur or _only_ours_v2(cur["permissions"]))
            and all(cur.get(k, v) == v and type(cur.get(k, v)) is type(v) for k, v in ours_v2.items())):
        saved = backup(path)
        os.unlink(path)
        print(f"{path} held only this box's providers ({', '.join(gone)}): moved to {saved}")
        return 0
    new_text = text
    for where, want in steps:
        try:
            cand = remove_member(new_text, where)
            ok = load(cand) == want
        except ValueError:
            ok = False
        if not ok:
            print(f"{path}: refused, could not take {where[-1]!r} out by an edit that leaves the rest "
                  f"as it is; remove the {', '.join(gone)} provider by hand")
            return 1
        new_text = cand
    saved, bad = commit(path, new_text, cur)
    if bad:
        print(f"{path}: refused, {bad}; unchanged.")
        return 1
    try:
        ok = _reread(path) == cur
    except ValueError:
        ok = False
    if not _landed(path, saved, "" if ok else "it reads back differently", "the removal"):
        return 1
    print(f"removed the {', '.join(gone)} provider from {path}: it read {key_file} (backup {saved})")
    return 0


def shadow(path: str):
    """The opencode.jsonc beside the user's own opencode.json when it names a provider of this box, else None. opencode merges
    its global files, the .jsonc over the .json (2.3.2, run on a home of its own, 2026-11-30: a model's limit in both is the
    .jsonc's): a block pasted there kept its old limits and its old default whatever was written beside it. OC_ONE_FILE: the
    caller lists the files itself (oc-fit-limits.py)."""
    folder = os.path.join(os.path.expanduser("~"), ".config", "opencode")
    if os.environ.get("OC_ONE_FILE") or os.path.abspath(path) != os.path.join(folder, "opencode.json"):
        return None
    beside = os.path.join(folder, "opencode.jsonc")
    try:
        doc = load(read(beside))
    except (OSError, ValueError):
        return None
    ours = doc.get("provider") if isinstance(doc, dict) else None
    return beside if isinstance(ours, dict) and set(OURS) & set(ours) else None


def main(argv: list[str]) -> int:
    beside = shadow(argv[1]) if len(argv) in (6, 7) or argv[2:3] == ["--compaction"] else None
    rc = edit(argv)
    if beside is None:
        return rc
    rc_beside = edit([argv[0], beside, *argv[2:]])
    # 3: no entry there; one of the two files had it
    return rc_beside if rc == 3 else rc or (0 if rc_beside == 3 else rc_beside)


def edit(argv: list[str]) -> int:
    if len(argv) == 4 and argv[2] == "--compaction":
        if _major() == "2":
            return merge_compaction_v2(argv[1], int(argv[3]))
        return merge_compaction(argv[1], int(argv[3]))
    if len(argv) == 4 and argv[2] == "--autoupdate":
        if argv[3] not in AUTOUPDATE:
            print(f"--autoupdate takes false or notify, not {argv[3]!r}: {argv[1]} unchanged")
            return 2
        return merge_autoupdate(argv[1], AUTOUPDATE[argv[3]])
    if len(argv) == 3 and argv[2] == "--deny-bash":
        return merge_deny_bash(argv[1])
    if len(argv) == 3 and argv[2] == "--deny-permissions":
        return merge_deny_permissions(argv[1])
    if len(argv) == 3 and argv[2] == "--remove-permissions":
        return remove_permissions(argv[1])
    if len(argv) == 3 and argv[2] == "--remove-provider-deny":
        return remove_provider_deny(argv[1])
    if len(argv) == 3 and argv[2] == "--remove-compaction-v2":
        return remove_compaction_v2(argv[1])
    if argv[1:] == ["--agent-auto-permission"]:
        print(agent_auto_permission())
        return 0
    if argv[1:] == ["--agent-auto-config-content"]:
        print(agent_auto_config_content())
        return 0
    if argv[1:] == ["--deny-permission"]:
        print(json.dumps(deny_permission()))        # install.sh hands it to the config it generates
        return 0
    if argv[1:] == ["--deny-permissions"]:
        print(json.dumps(deny_permissions_v2()))    # the same for OpenCode 2's ordered array
        return 0
    if len(argv) == 4 and argv[2] == "--add-providers":
        return add_providers(argv[1], argv[3])
    if len(argv) == 4 and argv[2] == "--remove-providers":
        return remove_providers(argv[1], argv[3])
    if len(argv) == 4 and argv[2] == "--remove-provider":
        return remove_provider(argv[1], argv[3])
    if len(argv) == 6 and argv[4] == "--add-variant":
        return add_variant(argv[1], argv[2], argv[3], argv[5])
    keep_lower = argv[6:] == ["--keep-lower"]
    if keep_lower:
        argv = argv[:6]
    if len(argv) != 6:
        print(__doc__)
        return 2
    path, provider, model, ctx, out = argv[1], argv[2], argv[3], int(argv[4]), int(argv[5])
    opened = _open(path)
    if opened is None:
        return 1
    text, doc = opened
    limit = _dig(doc, "provider", provider, "models", model, "limit")
    if limit is None:
        print(f"{provider}/{model} not in {path}: nothing to merge")
        return 3
    if not isinstance(limit, dict):
        print(f"{path}: refused, the limit of {provider}/{model} is not an object; edit it by hand")
        return 1
    if limit.get("context") == ctx and limit.get("input") == ctx and limit.get("output") == out:
        print(f"{provider}/{model} limits already {ctx}/{out}: unchanged")
        return 0
    have_ctx, have_out = limit.get("context"), limit.get("output")
    if (keep_lower and isinstance(have_ctx, int) and isinstance(have_out, int)
            and 0 < have_ctx <= ctx and 0 < have_out <= out and limit.get("input") in (None, have_ctx)):
        print(f"{provider}/{model} limits {have_ctx}/{have_out} are within {ctx}/{out}: unchanged "
              f"(a fit to the pool, kept)")
        return 0
    want = copy.deepcopy(doc)
    want["provider"][provider]["models"][model]["limit"].update(context=ctx, input=ctx, output=out)
    new_text = text
    for key, val in (("output", out), ("input", ctx), ("context", ctx)):    # each goes first
        new_text = set_member(new_text, ["provider", provider, "models", model, "limit"], key, str(val))
    saved, bad = commit(path, new_text, want)
    if bad:
        print(f"{path}: refused, {bad}; unchanged. Edit the block by hand or delete it and re-run.")
        return 1
    # Never report a write we did not make. A regex that matches nothing used to
    # leave the key untouched and still print the new value: a limit block
    # without "output" came out with only "context" rewritten, and opencode then
    # ran on its own default cap, which is the failure this tool exists to stop.
    if not _landed(path, saved, _verify(path, provider, model, ctx, out), "the limit block"):
        return 1
    print(f"{provider}/{model} limits: {limit.get('context')}/{limit.get('output')} -> {ctx}/{out} "
          f"(backup {saved})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
