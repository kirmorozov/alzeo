#!/usr/bin/env python3
"""What the visual audit of 2026-11-30 found the page saying wrong or too briefly: an error gone before it is read, a lost
connection whose banner kept its first seven seconds, and a disk with 2 GiB left that Now did not show."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_page_behaviour import run  # noqa: E402


class ALostConnectionCounts(unittest.TestCase):
    def test_a_lost_connection_counts(self):
        """The banner kept the "7 s" of its first drawing (audit of 2026-11-30)."""
        r = run(self, r"""
        startTransport(); feed({config: CONFIG, units: UNITS, lifecycle: life({})});
        await __advance(8000); const a = txt('banners');
        await __advance(60000); report([a, txt('banners')]);
        """)
        self.assertRegex(r[0], r"No data from the cockpit for [78] s")
        self.assertRegex(r[1], r"No data from the cockpit for 6[78] s")


class AnErrorStaysUntilItIsClosed(unittest.TestCase):
    """The 24 errors the page tells in a toast went after 4.2 s, read or not (WCAG 2.2.1; audit of 2026-11-30)."""

    def test_it_stays_and_is_an_alert_and_its_button_closes_it(self):
        r = run(self, r"""
        toast('it broke', 'err'); toast('refused', 'warn'); toast('done', 'ok');
        const left = () => [...$('toasts').children].map(t => t.textContent);
        const e = $('toasts').children[0], first = {role: e.getAttribute('role'), btn: e.querySelector('button').getAttribute('aria-label')};
        await __advance(5000); const at5 = left(); await __advance(60000); const at65 = left();
        for (let i = 0; i < 5; i++) toast('news ' + i, '');
        const crowd = left(); e.querySelector('button').click();
        report({first, at5, at65, crowd, closed: left().includes('it broke')});
        """)
        self.assertEqual(r["first"], {"role": "alert", "btn": "Close this message"})
        self.assertEqual((r["at5"], r["at65"]), (["it broke", "refused"], ["it broke"]))
        self.assertIn("it broke", r["crowd"], "other words never push an error out")
        self.assertFalse(r["closed"])


    def test_what_is_said_next_to_four_errors_is_seen(self):
        # it was the one put out to make room, so nothing but errors was seen until one was closed (review of v1.60.0)
        r = run(self, r"""
        const left = () => [...$('toasts').children].map(t => t.textContent);
        ['a', 'b', 'c', 'd'].forEach(w => toast(w, 'err'));
        toast('Recorded', 'ok'); const said = left(); toast('refused', 'warn'); const next = left();
        await __advance(9000); const gone = left(); toast('e', 'err'); report([said, next, gone, left()]);
        """)
        self.assertEqual(r, [["a", "b", "c", "d", "Recorded"], ["a", "b", "c", "d", "refused"], ["a", "b", "c", "d"], ["b", "c", "d", "e"]])


class TheDiskTileSaysTheTightest(unittest.TestCase):
    """Now said 128 GiB free of the home while the disk of the models had 2 left (audit of 2026-11-30)."""

    def test_the_one_nearest_to_full_and_which(self):
        r = run(self, r"""
        const tile = disks => { feed({machine: {cpu_pct: {cpu: 1}, load: [1], mem: {}, disks}}); return [$('vt-disk').children[1].textContent, $('vt-disk').children[2].textContent, $('vt-disk').className]; };
        const G = GIB, d = (free, total) => ({free: free * G, total: total * G});
        report([tile({home: d(128, 915), docker: d(128, 915)}), tile({home: d(128, 915), docker: d(128, 915), models: d(2, 1877)}), tile({home: d(20, 915), models: d(900, 1877)})]);
        """)
        self.assertEqual(r, [["128 GiB", "of 915 GiB", "vital"], ["2 GiB", "of 1877 GiB, models", "vital warn"], ["20 GiB", "of 915 GiB, home", "vital warn"]])

    def test_two_disks_of_one_size_are_two_and_the_machine_view_names_the_models_own(self):
        # the tile warned of the models' disk, and the view of the disks had the two others, both green (review of v1.60.0)
        r = run(self, r"""
        const G = GIB, d = (free, total) => ({free: free * G, total: total * G});
        const put = disks => { feed({machine: {cpu_pct: {cpu: 1}, load: [1], mem: {}, disks}});
          return [$('vt-disk').children[2].textContent, $('dk-models-lab').hidden, $('dk-models').hidden, $('dk-models').textContent]; };
        report([put({home: d(128, 915), docker: d(128, 915)}), put({home: d(128, 915), docker: d(128, 915), models: d(2, 915)})]);
        """)
        self.assertEqual(r[0], ["of 915 GiB", True, True, ""])
        self.assertEqual(r[1][:3], ["of 915 GiB, models", False, False])
        self.assertRegex(r[1][3], r"^2(\.0)? GiB free of 915(\.0)? GiB$")


if __name__ == "__main__":
    unittest.main(verbosity=2)
