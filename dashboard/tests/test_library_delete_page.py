#!/usr/bin/env python3
"""Library's Delete of a whole repository, on the page as it runs (decisions 1402 and 1404 of Hasan, 2026-11-16): a
Delete on each repository's first row and on each other model; its click asks the server's plan first, and opens the
sheet with it (what it frees on which disk, what it keeps and why, the lanes whose next Load downloads it again), its
button "Delete it", or "Delete it anyway" (lose=yes) with what the Hub would not give back; a repository read now gets
no sheet, only why. Same harness as test_page_behaviour.py."""
import json
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_page_behaviour import run  # noqa: E402

REG = {"images": [], "caches": ["/c"], "targets": [],
       "models": [{"repo_id": "RadixArk/Qwen3.8-27B-DSpark", "cache": "/c", "managed": True, "disk_bytes": 3_000_000_000,
                   "revisions": [{"rev": "a" * 40, "bytes": 3_000_000_000, "status": "pinned", "pin": "DRAFT_REV"},
                                 {"rev": "b" * 40, "bytes": 1_000_000_000, "status": "stray", "delete": {"bytes": 10**9}}]}],
       "other_models": [{"repo_id": "x/y", "cache": "/c", "disk_bytes": 75_000_000_000}]}
PLAN = {"repo": "RadixArk/Qwen3.8-27B-DSpark", "cache": "/c", "bytes": 3 * 2**30, "mount": "/mnt/ssd", "kept_bytes": 0,
        "kept_why": [], "readers": [], "reloads": ["stock"], "identical": True,
        "revisions": [{"rev": "a" * 40, "identical": True, "same": 3, "rewritten": [], "differs": [], "absent": [],
                       "unverified": []}]}


def click_delete(test, plan, table="reg-models"):
    return run(test, r"""
    __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
      : url.startsWith('/api/registry/plan') ? __response(%d, %s)
      : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
    feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
    showView('library'); await __settle(); await __settle();
    const buttons = [...$('%s').querySelectorAll('button')].filter(b => b.textContent === 'Delete');
    buttons[0].click(); await __settle(); await __settle();
    report({buttons: buttons.length, open: !$('scrim').hidden, title: txt('sh-title'), lede: txt('sh-lede'),
            warns: txt('sh-warns'), go: txt('sh-go'), toast: toastText(),
            asked: __fetches.map(f => f.url).filter(u => u.startsWith('/api/registry/plan'))});
    """ % (409 if "refused" in plan else 200, json.dumps(plan), json.dumps(REG), table))


class LibraryTellsARepositorysDeleteFromAStrayRevisions(unittest.TestCase):
    """The Delete of a whole repository sat in the status column of its first revision: "stray frees 0.0 GiB Delete" read as
    the Delete of that revision, and took the pinned one too. And the few KiB strays free read "0.0 GiB", on a red button
    first of its panel (the reference box, 2026-11-30: 241, 42,889, 4,574 and 7,137 bytes)."""

    def library(self, strays, big=None):
        reg = dict(REG, models=[{"repo_id": "RadixArk/Qwen3.8-27B-NVFP4", "cache": "/c", "managed": True,
                                 "disk_bytes": 21_945_368_336,
                                 "revisions": [{"rev": "3" * 40, "bytes": 21_945_368_336, "status": "stray", "delete": {"bytes": b}}
                                               for b in strays]
                                 + [{"rev": "5" * 40, "bytes": 21_945_368_336, "status": "pinned", "pin": "STOCK_REV"}]}],
                   other_models=[])
        return run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
          : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        showView('library'); await __settle(); await __settle();
        const rows = [...$('reg-models').tBodies[0].rows].map(tr => [...tr.cells].map(c => ({text: c.textContent.trim(), buttons: c.querySelectorAll('button').length})));
        const b = $('reg-del'); const header = {text: txt('reg-del'), red: b.classList.contains('danger'), shown: !b.hidden};
        b.click(); await __settle();
        report({rows, header, lede: txt('sh-lede'), title: $('reg-models').querySelector('button').title});
        """ % json.dumps(reg))

    def test_it_sits_with_the_repositorys_name_and_not_with_a_revisions_status(self):
        r = self.library([4574])
        stray, pinned = r["rows"]
        self.assertEqual([c["buttons"] for c in stray], [1, 0, 0, 0, 0], "beside the model's name, not its status")
        self.assertEqual(stray[0]["text"], "Qwen3.8-27B-NVFP4 Delete")
        self.assertEqual(r["title"], "The whole repository: its 2 revisions")
        self.assertEqual([c["buttons"] for c in pinned], [0, 0, 0, 0, 0])

    def test_what_a_stray_frees_is_said_in_its_unit_with_where_the_rest_is(self):
        r = self.library([241, 42_889])
        self.assertEqual(r["rows"][0][4]["text"], "stray frees 241 bytes, the rest is another revision’s too")
        self.assertEqual(r["rows"][1][4]["text"], "stray frees 42 KiB, the rest is another revision’s too")
        self.assertEqual(r["header"], {"text": "Delete 2 stray revisions, frees 42 KiB", "red": False, "shown": True})
        self.assertIn("(241 bytes)", r["lede"])
        self.assertIn(", 42 KiB in all", r["lede"])

    def test_one_that_frees_room_is_said_in_gib_on_a_red_button(self):
        r = self.library([21_945_000_000])
        self.assertEqual(r["rows"][0][4]["text"], "stray frees 20.4 GiB")
        self.assertEqual(r["header"], {"text": "Delete 1 stray revision, frees 20.4 GiB", "red": True, "shown": True})

    def test_the_units_of_a_size(self):
        r = run(self, "report([0, 1023, 1024, 2**20 - 1, 2**20, 64 * 2**20, 107374182, 107374183, 2**30, null].map(fmtRoom));")
        self.assertEqual(r, ["0 bytes", "1023 bytes", "1 KiB", "1024 KiB", "1 MiB", "64 MiB", "102 MiB", "0.1 GiB", "1.0 GiB", "…"])


class LibraryDeletesARepository(unittest.TestCase):
    def test_one_delete_per_repository_and_the_plan_in_the_sheet(self):
        r = click_delete(self, PLAN)
        self.assertEqual(r["buttons"], 1, "one Delete on the repository's first row, none on its other revisions")
        self.assertEqual(r["asked"], ["/api/registry/plan?repo=RadixArk%2FQwen3.8-27B-DSpark&cache=%2Fc"])
        self.assertTrue(r["open"], r)
        self.assertEqual((r["title"], r["go"]), ("Delete Qwen3.8-27B-DSpark", "Delete it"))
        self.assertIn("3.0 GiB freed on /mnt/ssd", r["lede"])
        self.assertIn("a download gets it back", r["lede"])
        self.assertIn("downloads it again", r["warns"])

    def test_a_loss_the_hub_would_not_give_back_is_said_and_confirmed_as_such(self):
        plan = dict(PLAN, identical=False, revisions=[dict(PLAN["revisions"][0], identical=False,
                                                           differs=["w.safetensors"])])
        r = click_delete(self, plan)
        self.assertEqual(r["go"], "Delete it anyway")
        self.assertIn("w.safetensors served otherwise", r["warns"])
        self.assertIn("lose it for good", r["warns"])
        self.assertNotIn("a download gets it back", r["lede"])

    def test_what_reads_it_now_gets_no_sheet(self):
        r = click_delete(self, dict(PLAN, readers=["the container gta-vlm"]))
        self.assertFalse(r["open"])
        self.assertIn("read now by the container gta-vlm", r["toast"])

    def test_a_refusal_of_the_server_gets_no_sheet(self):
        r = click_delete(self, {"refused": "a download is writing to it now"})
        self.assertFalse(r["open"])
        self.assertIn("a download is writing to it now", r["toast"])

    def test_other_models_have_their_delete_too(self):
        r = click_delete(self, dict(PLAN, repo="x/y"), table="reg-other")
        self.assertEqual(r["buttons"], 1)
        self.assertEqual(r["asked"], ["/api/registry/plan?repo=x%2Fy&cache=%2Fc"])
        self.assertTrue(r["open"])


IMAGES = [{"ref": "eugr/spark-vllm-b12x@sha256:" + "03" * 32, "size": "18.2GB", "id": "a7f76ae9f18c", "engine": True},
          {"ref": "lmsysorg/sglang@sha256:" + "e3" * 32, "size": "36.5GB", "id": "fd8439732b16", "engine": True},
          {"ref": "lmsysorg/sglang:v1.0.0", "size": "36.5GB", "id": "fd8439732b16", "engine": True}]
IPLAN = {"image": "a7f76ae9f18c", "names": ["qwen38-pinned:flash-local-03a956544e", IMAGES[0]["ref"]],
         "bytes": 17_770_000_000, "containers": [], "units": [], "reloads": ["qwen38-flash-local.service"],
         "registry": [{"name": IMAGES[0]["ref"], "served": True}], "obtainable": True, "mount": "/"}


def click_image(test, plan, row=0):
    reg = dict(REG, images=IMAGES)
    return run(test, r"""
    __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
      : url.startsWith('/api/registry/image-plan') ? __response(%d, %s)
      : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
    feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
    showView('library'); await __settle(); await __settle();
    const rows = [...$('reg-images').tBodies[0].rows].map(r => r.querySelectorAll('button').length);
    $('reg-images').tBodies[0].rows[%d].querySelector('button').click(); await __settle(); await __settle();
    report({rows, open: !$('scrim').hidden, title: txt('sh-title'), lede: txt('sh-lede'), warns: txt('sh-warns'),
            go: txt('sh-go'), toast: toastText(),
            asked: __fetches.map(f => f.url).filter(u => u.startsWith('/api/registry/image-plan'))});
    """ % (409 if "refused" in plan else 200, json.dumps(plan), json.dumps(reg), row))


class LibraryDeletesAnEngineImage(unittest.TestCase):
    def test_one_delete_per_image_and_its_plan_in_the_sheet(self):
        r = click_image(self, IPLAN)
        self.assertEqual(r["rows"], [1, 1, 0], "one Delete per image, on the first of its names")
        self.assertEqual(r["asked"], ["/api/registry/image-plan?id=a7f76ae9f18c"])
        self.assertTrue(r["open"], r)
        self.assertEqual((r["title"], r["go"]), ("Delete the image a7f76ae9f18c", "Delete it"))
        self.assertIn("16.5 GiB freed on /", r["lede"])
        self.assertIn("a pull gets it back", r["lede"])
        self.assertIn("pulls or builds it again", r["warns"])

    def test_a_container_or_a_serving_lane_gets_no_sheet(self):
        r = click_image(self, dict(IPLAN, containers=["gta-vlm (running)"]))
        self.assertFalse(r["open"])
        self.assertIn("the container gta-vlm (running)", r["toast"])

    def test_an_image_no_registry_serves_is_deleted_anyway_only_said_so(self):
        r = click_image(self, dict(IPLAN, obtainable=False, registry=[{"name": IMAGES[0]["ref"], "served": False}]))
        self.assertEqual(r["go"], "Delete it anyway")
        self.assertIn("lose it for good", r["warns"])



class LibrarySaysEachDisk(unittest.TestCase):
    def test_each_disk_its_free_space_and_what_the_stack_holds_there(self):
        GiB = 2**30
        reg = dict(REG, disks=[{"mount": "/", "total": 915 * GiB, "free": 354 * GiB, "models": 62 * GiB,
                                "docker": 110 * GiB, "runtimes": 54 * GiB},
                               {"mount": "/mnt/ssd", "total": 1877 * GiB, "free": 1181 * GiB, "models": 303 * GiB}],
                   runtimes=[{"item": "image-h3", "bytes": 16 * GiB, "mount": "/", "paths": ["/h/venv"]}])
        r = run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
          : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        showView('library'); await __settle(); await __settle();
        report({disks: txt('reg-disks'), runtimes: [...$('reg-runtimes').tBodies[0].rows].map(r => [...r.cells].map(c => c.textContent))});
        """ % json.dumps(reg))
        self.assertIn("/: 354 GiB free of 915 GiB (models 62.0 GiB, Docker's images (every project's) 110.0 GiB, "
                      "runtimes and caches 54.0 GiB)", r["disks"])
        self.assertIn("/mnt/ssd: 1181 GiB free of 1877 GiB (models 303.0 GiB)", r["disks"])
        self.assertEqual(r["runtimes"], [["MiniMax-H3-Image runtime on /", "16.0 GiB", "Delete"]])


RPLAN = {"item": "image-h3", "paths": ["/h/venv", "/h/sglang"], "bytes": 16 * 2**30, "mount": "/", "users": [],
         "mounted": [], "boot": [], "back": "The image-h3 lane's next Load builds it again, as the user."}


def click_runtime(test, plan, status=200):
    reg = dict(REG, runtimes=[{"item": "image-h3", "bytes": 16 * 2**30, "mount": "/", "paths": ["/h/venv"]}])
    return run(test, r"""
    __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
      : url.startsWith('/api/registry/runtime-plan') ? __response(%d, %s)
      : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
    feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
    showView('library'); await __settle(); await __settle();
    $('reg-runtimes').tBodies[0].rows[0].querySelector('button').click(); await __settle(); await __settle();
    report({open: !$('scrim').hidden, title: txt('sh-title'), lede: txt('sh-lede'), warns: txt('sh-warns'), go: txt('sh-go'),
            toast: toastText(), asked: __fetches.map(f => f.url).filter(u => u.startsWith('/api/registry/runtime-plan'))});
    """ % (status, json.dumps(plan), json.dumps(reg)))


class LibraryDeletesARuntime(unittest.TestCase):
    """Its sheet opened at once, with the scan's row, and what used the runtime was said by the job that refused: it asks
    the server's plan first, as a repository's and an image's do (2026-11-30)."""

    def test_its_plan_is_asked_first_and_shown_in_the_sheet(self):
        r = click_runtime(self, RPLAN)
        self.assertEqual(r["asked"], ["/api/registry/runtime-plan?item=image-h3"])
        self.assertTrue(r["open"], r)
        self.assertEqual((r["title"], r["go"], r["warns"]), ("Delete the MiniMax-H3-Image runtime", "Delete it", ""))
        self.assertIn("Removes /h/venv, /h/sglang: 16.0 GiB freed on /. The image-h3 lane's next Load builds it again",
                      r["lede"])

    def test_a_lane_that_starts_with_the_box_is_said(self):
        r = click_runtime(self, dict(RPLAN, boot=["qwen38-image-h3.service"]))
        self.assertIn("MiniMax-H3-Image starts with this box: it will not start again until its Load.", r["warns"])

    def test_what_uses_it_now_gets_no_sheet(self):
        r = click_runtime(self, dict(RPLAN, users=["qwen38-image-h3.service, which serves or starts"],
                                     mounted=["the container gta-diff"]))
        self.assertFalse(r["open"])
        self.assertIn("MiniMax-H3-Image runtime: used now by qwen38-image-h3.service, which serves or starts; the container "
                      "gta-diff. Stop that first.", r["toast"])

    def test_a_refusal_of_the_server_gets_no_sheet(self):
        r = click_runtime(self, dict(RPLAN, refused="this user may not change /h/venv (another user's, root's?)"), 409)
        self.assertFalse(r["open"])
        self.assertIn("this user may not change /h/venv", r["toast"])


class LibrarySaysWhyARuntimeHasNoDelete(unittest.TestCase):
    """A compile cache its engine wrote as root and the speech lane's models are rows with no Delete (2026-11-30): each says
    why, and root's files come with the command a terminal runs, to copy."""

    ROWS = [{"item": "flash-local-table", "bytes": 30 * 2**30, "mount": "/", "paths": ["/h/a"], "kept": None, "command": None},
            {"item": "nemotron-cache", "bytes": 4 * 2**30, "mount": "/", "paths": ["/c/vllm"],
             "kept": "its engine wrote it as root, in its container", "command": "sudo find /c -mindepth 1 ! -user u -delete"},
            {"item": "speech", "bytes": 3 * 2**30, "mount": "/", "paths": ["/s/models"],
             "kept": "this lane has no Load to bring them back", "command": None}]

    def test_the_reason_and_the_terminals_command(self):
        r = run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
          : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        showView('library'); await __settle(); await __settle();
        let copied = null; navigator.clipboard = {writeText: async x => { copied = x; }};
        const rows = [...$('reg-runtimes').tBodies[0].rows];
        const label = rows[1].cells[2].querySelector('button').getAttribute('aria-label');
        rows[1].cells[2].querySelector('button').click(); await __settle();
        report({text: rows.map(x => x.cells[0].textContent), buttons: rows.map(x => [...x.querySelectorAll('button')].map(b => b.textContent)),
                label, copied});
        """ % json.dumps(dict(REG, runtimes=self.ROWS)))
        self.assertEqual(r["text"][0], "Qwen3.8 Flash-Next FP4-Local table copies on /")
        self.assertEqual(r["text"][1], "Nemotron 3.5 Bolt compile cache on /Its engine wrote it as root, in its container: "
                                       "this command deletes it in a terminal, with the lane stopped")
        self.assertEqual(r["text"][2], "Speech lane models and runtime on /This lane has no Load to bring them back")
        self.assertEqual(r["buttons"], [["Delete"], [""], []])
        self.assertEqual(r["label"], "Copy the command that deletes the Nemotron 3.5 Bolt compile cache")
        self.assertEqual(r["copied"], "sudo find /c -mindepth 1 ! -user u -delete")

    def test_every_item_the_server_lists_has_its_name_on_the_page(self):
        text = (pathlib.Path(__file__).resolve().parents[1] / "cockpit.py").read_text()
        label = text[text.index("RUNTIME_LABEL = {"):text.index("RUNTIME_ITEMS = tuple(RUNTIME_LABEL)")]
        caches = text[text.index("COMPILE_CACHES = {"):text.index("COMPILE_CACHE_MIN")]
        items = set(re.findall(r'"([a-z0-9-]+)": (?:")', label)) | set(re.findall(r'"([a-z0-9-]+-cache)":', caches))
        self.assertTrue({"image", "flash-table", "flash-local-table", "speech", "sglang-cache", "nemotron-super-cache"} <= items,
                        items)
        named = run(self, "report(%s.map(i => [i, runtimeName(i)]));" % json.dumps(sorted(items)))
        self.assertEqual([i for i, n in named if n == i or "undefined" in n], [], named)
        self.assertEqual(dict(named)["sglang-cache"], "Qwen3.8 27B compile cache")


class LibraryShowsWhatAnotherProjectKeeps(unittest.TestCase):
    def test_a_kept_repository_and_image_say_who_keeps_them_and_offer_no_delete(self):
        reg = dict(REG, models=[dict(REG["models"][0], keep="GTA, brouillon de gta-vlm")],
                   other_models=[dict(REG["other_models"][0], keep=None)],
                   images=[dict(IMAGES[1], keep="GTA, image de gta-vlm"), dict(IMAGES[0], keep=None)])
        r = run(self, r"""
        __fetch = async (url, init) => url.startsWith('/api/recipes') ? __response(200, {builtin: [], custom: [], custom_dir: ''})
          : url.startsWith('/api/registry') ? __response(200, %s) : new Promise(() => {});
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')})});
        showView('library'); await __settle(); await __settle();
        const rows = id => [...$(id).tBodies[0].rows].map(r => ({text: r.textContent, buttons: r.querySelectorAll('button').length}));
        report({models: rows('reg-models'), other: rows('reg-other'), images: rows('reg-images')});
        """ % json.dumps(reg))
        self.assertIn("kept for GTA, brouillon de gta-vlm", r["models"][0]["text"])
        self.assertEqual([x["buttons"] for x in r["models"]], [0, 0])
        self.assertEqual(r["other"][0]["buttons"], 1)
        self.assertIn("kept for GTA, image de gta-vlm", r["images"][0]["text"])
        self.assertEqual([x["buttons"] for x in r["images"]], [0, 1])

if __name__ == "__main__":
    unittest.main()
