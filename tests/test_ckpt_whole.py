#!/usr/bin/env python3
"""A checkpoint is read whole, or not, the same everywhere: by lanes.sh (what a unit lacks: the updates, the Loads), by the
cockpit's registry (what Lanes and Library say) and by ckpt-fetch.py (what a Load downloads).

Each had its own reading, and its tests made the layouts it read right. lanes.sh looked for indexes named
model.safetensors.index.json in the folders of a snapshot's first level: MiniMax-H3 keeps its partition's at the second and
Qwen-Image 2.1 Turbo has one of another name and a text encoder in one file, so a whole checkpoint read as missing, and
every update of the video lane (since v1.52.0) or of an image lane on Turbo said it lacked it, left its runtime as it was,
and its Load kept the update waiting. The other way round, a Qwen-Image 2.1 with no transformer read as whole (found in an
audit, 2026-11-30).

Here the three read the layouts the Hub has at the pinned revisions (tests/fixtures/hub-layouts.json: the names alone, no
network), whole, then with each weights file taken away. `python3 tests/test_ckpt_whole.py --refresh` asks the Hub for the
layouts again when a pin moves."""
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
LAYOUTS = REPO / "tests" / "fixtures" / "hub-layouts.json"
sys.path.insert(0, str(REPO / "dashboard"))
import registry as rg  # noqa: E402

INDEX = ".safetensors.index.json"
NAMED = re.compile(r'"([^"\\]+\.safetensors)"')      # the weights a model_index.json names by itself


def expand(names):
    """["m-{1..3}.safetensors"] -> the three names (a number in a run keeps its leading zeros)."""
    out = []
    for name in names:
        m = re.fullmatch(r"(.*)\{(\d+)\.\.(\d+)\}(.*)", name)
        if not m:
            out.append(name)
            continue
        width = len(m.group(2)) if len(m.group(2)) == len(m.group(3)) and m.group(2).startswith("0") else 0
        out += [f"{m.group(1)}{i:0{width}d}{m.group(4)}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
    return out


def compress(names):
    """The other way round: runs of names that differ by their first number are one line."""
    runs, out = {}, []
    for name in names:
        folder, _, base = name.rpartition("/")
        m = re.match(r"(\D*)(\d+)(.*)", base)
        if not m:
            out.append(name)
            continue
        pad = len(m.group(2)) if m.group(2).startswith("0") or len(m.group(2)) > 3 else 0
        runs.setdefault(((folder + "/" if folder else "") + m.group(1), pad, m.group(3)), []).append(int(m.group(2)))
    for (head, pad, tail), nums in runs.items():
        nums.sort()
        if len(nums) > 2 and nums == list(range(nums[0], nums[-1] + 1)):
            out.append(f"{head}{{{nums[0]:0{pad}d}..{nums[-1]:0{pad}d}}}{tail}")
        else:
            out += [f"{head}{n:0{pad}d}{tail}" for n in nums]
    return sorted(out)


def layouts():
    return json.loads(LAYOUTS.read_text())


def pins():
    out = {}
    for f in rg.PIN_FILES:
        out.update(rg.parse_pins((REPO / f).read_text()))
    return {rg.PIN_MODELS[v]: rev for v, rev in out.items() if v in rg.PIN_MODELS}


def ckpt_fetch():
    """ckpt-fetch.py, whose huggingface_hub is the lanes' containers' and venvs'."""
    saved = sys.modules.get("huggingface_hub")
    fake = types.ModuleType("huggingface_hub")
    fake.constants, fake.snapshot_download = types.SimpleNamespace(), None
    sys.modules["huggingface_hub"] = fake
    try:
        spec = importlib.util.spec_from_file_location("ckpt_fetch_whole", REPO / "ckpt-fetch.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            del sys.modules["huggingface_hub"]
        else:
            sys.modules["huggingface_hub"] = saved
    return mod


def h3_image_allow():
    return re.search(r'^ALLOW="([^"]+)"', (REPO / "install-image-h3.sh").read_text(), re.M).group(1).split()


def unit_text(repo, rev, hf, variant):
    """The unit a lane serves this checkpoint with, as far as unit_needs reads it: the side lanes' from their templates."""
    side = {"Qwen/Qwen-Image-2.1": "image", "Qwen/Qwen-Image-2.1-Turbo": "image", "MiniMaxAI/MiniMax-H3": "video",
            "MiniMaxAI/MiniMax-H3-Image": "image-h3"}.get(repo)
    if side is None:
        return (f"ExecStart=/usr/bin/docker run -v {hf}:/root/.cache/huggingface \\\n"
                f"  python3 -m sglang.launch_server --model-path {repo} --revision {rev} --port 30000\n")
    text = (REPO / f"qwen38-{side}.service.template").read_text()
    snap = f"{hf}/hub/models--{repo.replace('/', '--')}/snapshots/{rev}"
    for mark, value in (("__IMAGE_MODEL__", repo), ("__VIDEO_MODEL__", repo), ("__VIDEO_VARIANT__", variant),
                        ("__IMAGE_REV__", rev), ("__VIDEO_REV__", rev),
                        ("__IMAGE_H3_MODEL__", snap), ("__IMAGE_H3_ENCODER__", hf), ("__HF_CACHE__", str(hf))):
        text = text.replace(mark, str(value))
    return text


class Lane:
    """A checkpoint as a lane keeps it on the disk, and the three readings of it."""

    def __init__(self, d, repo, allow=None, variant="", fetch_allow=None):
        self.repo, self.allow, self.fetch_allow = repo, allow, fetch_allow if fetch_allow is not None else allow
        lay = layouts()[repo]
        self.hf = pathlib.Path(d) / "hf"
        base = self.hf / "hub" / ("models--" + repo.replace("/", "--"))
        self.snap = base / "snapshots" / lay["rev"]
        (base / "refs").mkdir(parents=True)
        (base / "refs" / "main").write_text(lay["rev"])
        self.weights = []
        for name in expand(lay["files"]):
            if not rg.allowed(name, self.fetch_allow):
                continue
            p = self.snap / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(INDEX):
                p.write_text(json.dumps({"weight_map": {str(i): s for i, s in enumerate(expand(lay["indexes"][name]))}}))
            elif name in lay.get("names", {}):
                p.write_text(json.dumps({"_": {str(i): s for i, s in enumerate(lay["names"][name])}}))
            else:
                p.write_text("{}" if name.endswith(".json") else "w")
            if name.endswith(".safetensors"):
                self.weights.append(name)
        self.unit = pathlib.Path(d) / "unit.service"
        self.unit.write_text(unit_text(repo, lay["rev"], self.hf, variant))
        self.bin = pathlib.Path(d) / "bin"
        self.bin.mkdir()
        (self.bin / "docker").write_text("#!/bin/bash\nexit 0\n")
        (self.bin / "docker").chmod(0o755)

    def lanes_sh(self, names):
        """[whole, then whole without each of names] as lanes.sh's unit_needs reads them: one bash for all of them."""
        script = ('. "$1/lanes.sh"\n'
                  'says(){ if unit_needs "$2" | grep -E "^(checkpoint|path) .*models--|^checkpoint " | grep -q .; then echo 0; else echo 1; fi; }\n'
                  'says "$1" "$2"\nwhile IFS= read -r f; do mv "$3/$f" "$3/$f.gone"; says "$1" "$2"; mv "$3/$f.gone" "$3/$f"; done\n')
        r = subprocess.run(["bash", "-c", script, "x", str(REPO), str(self.unit), str(self.snap)], input="".join(n + "\n" for n in names),
                           capture_output=True, text=True, timeout=110,
                           env={"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.hf), "CONFIG_DIR": str(self.hf), "LANG": "C"})
        assert r.returncode == 0, r.stderr
        return [x == "1" for x in r.stdout.split()]

    def python(self, names, read):
        out = [read()]
        for n in names:
            p = self.snap / n
            p.rename(str(p) + ".gone")
            out.append(read())
            pathlib.Path(str(p) + ".gone").rename(p)
        return out

    def readings(self, names):
        cf = ckpt_fetch()
        return {"lanes.sh": self.lanes_sh(names),
                "registry": self.python(names, lambda: rg.snapshot_complete(self.snap, self.allow)),
                "ckpt-fetch": self.python(names, lambda: cf.complete(self.snap, self.fetch_allow))}


def cases():
    """(repo, what the cockpit passes, the video lane's variant, what the fetch passes) for each checkpoint a lane serves
    through an index or a model.safetensors: the GGUF lanes name their files by path."""
    sw = (REPO / "switch-model.sh").read_text()
    for repo, lay in sorted(layouts().items()):
        if repo == "MiniMaxAI/MiniMax-H3":
            for variant in ("fl2va", "ref2va"):
                yield repo, rg.video_allow(sw, variant), variant, None
        elif repo == "MiniMaxAI/MiniMax-H3-Image":
            yield repo, h3_image_allow(), "", None
        else:
            yield repo, None, "", None


def a_few(names):
    """The first and the last of each run of shards: what takes one away takes any away (a text checkpoint's root index)."""
    return sorted({n for pat in compress(names) for n in (expand([pat])[0], expand([pat])[-1])})


class AWholeCheckpointIsReadWholeEverywhere(unittest.TestCase):
    def box(self):
        d = tempfile.mkdtemp(prefix="ckpt-whole-")
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def test_every_pinned_layout_whole_then_without_each_weights_file(self):
        for repo, allow, variant, fetch_allow in cases():
            with self.subTest(repo=repo, variant=variant):
                lane = Lane(self.box(), repo, allow, variant, fetch_allow)
                diffusion = any(n.endswith("model_index.json") for n in layouts()[repo]["files"])
                names = lane.weights if diffusion else a_few(lane.weights)
                got = lane.readings(names)
                for who, said in got.items():
                    self.assertEqual(len(said), len(names) + 1, who)
                    self.assertTrue(said[0], f"{who} reads a whole {repo} {variant} as missing")
                    seen = {n for n, whole in zip(names, said[1:]) if not whole}
                    self.assertEqual(set(names) - seen, set(), f"{who} reads {repo} {variant} as whole without these")

    def test_what_a_full_pull_began_beside_what_is_served_does_not_count(self):
        # the reference box's MiniMax-H3 of 2026-10-14 (Ref2VA's transformer index with none of its shards, beside the whole
        # FL2VA its lane serves), and the same of MiniMax-H3-Image's diffusers copy of its weights
        for repo, allow, variant, _ in cases():
            other = {("MiniMaxAI/MiniMax-H3", "fl2va"): "Ref2VA/transformer", ("MiniMaxAI/MiniMax-H3", "ref2va"): "FL2VA/transformer",
                     ("MiniMaxAI/MiniMax-H3-Image", ""): "transformer_diffusers"}.get((repo, variant))
            if other is None:
                continue
            with self.subTest(repo=repo, variant=variant):
                lane = Lane(self.box(), repo, allow, variant)
                (lane.snap / other).mkdir(parents=True)
                (lane.snap / other / "config.json").write_text("{}")
                (lane.snap / other / f"model{INDEX}").write_text(json.dumps({"weight_map": {"a": "gone.safetensors"}}))
                for who, said in lane.readings([]).items():
                    self.assertEqual(said, [True], f"{who} counts {other}, which the lane does not serve")

    def test_a_fetch_begun_is_not_whole(self):
        # the state a fetch cut short leaves: some shards of a component, its index (which comes after them) not there yet;
        # and a component whose config.json alone came
        for what in ("no index yet", "its config alone"):
            for repo, allow, variant, _ in cases():
                if repo not in ("MiniMaxAI/MiniMax-H3", "Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo", "MiniMaxAI/MiniMax-H3-Image"):
                    continue
                with self.subTest(repo=repo, variant=variant, what=what):
                    lane = Lane(self.box(), repo, allow, variant)
                    folder = next(p.parent for p in sorted(lane.snap.rglob("config.json")) if p.parent.name == "transformer")
                    shards = sorted(folder.glob("*.safetensors"))
                    for p in (*folder.glob("*" + INDEX), *(shards[1:] if what == "no index yet" else shards)):
                        p.unlink()
                    for who, said in lane.readings([]).items():
                        self.assertEqual(said, [False], f"{who} reads a {repo} whose transformer began as whole")

    def test_another_lanes_part_is_not_this_lanes_checkpoint(self):
        # MiniMax-H3's text_encoder/, which the MiniMax-H3-Image lane loads, with the video lane's root metadata begun: nothing
        # of the partition the video lane serves is there
        lane = Lane(self.box(), "MiniMaxAI/MiniMax-H3", ["FL2VA/*", "model_index.json"], "fl2va",
                    ["model_index.json", "text_encoder/*"])
        lane.fetch_allow = lane.allow
        self.assertEqual({who: said for who, said in lane.readings([]).items()},
                         {"lanes.sh": [False], "registry": [False], "ckpt-fetch": [False]})

    def test_the_weights_nothing_names_are_the_same_list_in_the_three(self):
        # Inkling 2 Mini's draft head is in its repository and in no index: missing, the engine dies at every start, and a
        # fetch cut between it and the rest read as whole offline (found in an audit, 2026-11-30)
        table = re.compile(r"^UNINDEXED = (\{.+?\})", re.M | re.S)
        want = {}
        for repo, lay in layouts().items():
            names = expand(lay["files"])
            if any(n.endswith("model_index.json") for n in names):
                continue
            named = {s for i in lay["indexes"].values() for s in expand(i)}
            for n in names:
                if n.endswith(".safetensors") and named and n not in named:
                    want["models--" + repo.replace("/", "--")] = n
        self.assertEqual(want, {"models--thinkingmachines--Inkling-2-Mini": "mtp.safetensors"})
        for f in ("lanes.sh", "ckpt-fetch.py", "dashboard/registry.py"):
            self.assertEqual(json.loads(table.search((REPO / f).read_text()).group(1)), want, f)

    def test_the_layouts_are_the_pinned_revisions(self):
        pinned = pins()
        for repo, lay in layouts().items():
            self.assertEqual(lay["rev"], pinned[repo], f"{repo}: its pin moved. python3 tests/test_ckpt_whole.py --refresh "
                                                       "reads its layout at the new one, and the test above then reads it")

    def test_every_checkpoint_a_lane_serves_by_its_index_is_here(self):
        # the GGUF repositories and the Turbo adapter, one file of a repository of others, are named by path; so are the two
        # embeddings lanes' files, one safetensors and no index, which their units' preflights name
        by_path = {"unsloth/Qwen3.8-Flash-Next-GGUF", "ggml-org/Qwen3.8-Flash-Next-GGUF", "larryvrh/MiniMax-H3-Turbo-Lora",
                   "mradermacher/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF", "perplexity-ai/pplx-embed-v1-0.6b",
                   "mistralai/Mistral-Multimodal-Embed-1B",
                   # the FP4-Local lane's MTP head: one file of diffbot's repository, pinned by its sha256 and served over the
                   # checkpoint's own shard (2026-12-02)
                   "diffbot/Qwen3.8-Flash-Next-FP4-Local-DGX-Spark",
                   # the FP4-Local lane's DFlash2 drafter: one plain BF16 safetensors and its config, no index, its
                   # files named by the unit's check
                   "incoai/Qwen3.8-Flash-Next-DFlash2",
                   # the OCR lane's (v1.62): one safetensors and no index, every file pinned by its sha in install-ocr.sh
                   # (OCR_FILES_PINNED) and named by its unit's preflight, as the embeddings lanes' are (2026-12-04)
                   "ATH-MaaS/OvisOCR3"}
        self.assertEqual(set(layouts()), set(rg.PIN_MODELS.values()) - by_path)

    def test_the_names_survive_their_short_form(self):
        for repo, lay in layouts().items():
            names = expand(lay["files"])
            self.assertEqual(sorted(names), sorted(expand(compress(names))), repo)


def refresh():
    """The layouts at the pins of this checkout, asked of the Hub: names only, and each index's own shards."""
    import urllib.request

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        return json.loads(urllib.request.urlopen(req, timeout=60).read())
    out = {}
    pinned = pins()
    for repo in sorted(layouts()):
        rev = pinned[repo]
        files = [s["rfilename"] for s in get(f"https://huggingface.co/api/models/{repo}/revision/{rev}")["siblings"]]
        keep = [f for f in files if f.endswith((".safetensors", INDEX)) or f.rsplit("/", 1)[-1] in ("config.json", "model_index.json")]
        indexes = {f: compress(sorted(set(get(f"https://huggingface.co/{repo}/resolve/{rev}/{f}")["weight_map"].values())))
                   for f in keep if f.endswith(INDEX)}
        out[repo] = {"rev": rev, "files": compress(keep), "indexes": indexes}
        names = {f: NAMED.findall(json.dumps(get(f"https://huggingface.co/{repo}/resolve/{rev}/{f}"))) for f in keep
                 if f == "model_index.json"}
        if any(names.values()):
            out[repo]["names"] = names
    LAYOUTS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{LAYOUTS}: {len(out)} repositories")


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh"]:
        refresh()
    else:
        unittest.main()
