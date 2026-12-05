#!/usr/bin/env python3
"""The cockpit installer takes the binds its servers can serve: IPv4 only.

The cockpit and its relay speak IPv4, and DASH_BIND=:: was accepted (the installer even had
a probe address for it): the unit failed at every start and systemd restarted it forever
(found in review, 2026-09-24). This runs dashboard/install-dashboard.sh's own lines."""
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
TEXT = (REPO / "dashboard" / "install-dashboard.sh").read_text()
START = TEXT.index("installed(){")
BLOCK = TEXT[START:TEXT.index("\n\n", TEXT.index("PROBE=127.0.0.1", START))]


def run(**env):
    d = pathlib.Path(tempfile.mkdtemp(prefix="dash-bind-"))
    script = ('set -euo pipefail\ndie(){ echo "DIE: $*"; exit 1; }\n'
              f'INSTALLED="{d}/none.service"\n' + BLOCK + '\necho "BIND=$BIND PROBE=$PROBE"\n')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                       env={"PATH": "/usr/bin:/bin", **env})
    return r.stdout


class OnlyIPv4(unittest.TestCase):
    def test_ipv4_binds_pass(self):
        # probed on the loopback, where the cockpit answers whatever its address (v1.59.1): on the tailnet address
        # it was given, with Tailscale down, the installer said that a cockpit serving the box had not come up
        self.assertIn("BIND=0.0.0.0 PROBE=127.0.0.1", run(DASH_BIND="0.0.0.0"))
        self.assertIn("BIND=100.64.0.7 PROBE=127.0.0.1", run(DASH_BIND="100.64.0.7"))
        self.assertIn("BIND=127.0.0.1", run())

    def test_ipv6_and_nonsense_are_refused(self):
        for bad in ("::", "[::]", "::1", "300.1.1.1", "1.2.3", "localhost"):
            out = run(DASH_BIND=bad)
            self.assertIn("DIE: DASH_BIND takes an IPv4 address", out, bad)
        self.assertIn("DIE: DASH_AGENT_BIND takes an IPv4 address", run(DASH_AGENT_BIND="::"))
        self.assertIn("BIND=127.0.0.1", run(DASH_AGENT_BIND="tailscale"))

    def test_the_relay_takes_several_addresses(self):
        # the tailnet's and a LAN's (decision 1623): each is checked
        for good in ("tailscale,192.168.1.10", "192.168.1.10,10.0.0.4", "192.168.1.10"):
            self.assertIn("BIND=127.0.0.1", run(DASH_AGENT_BIND=good), good)
        for bad in ("tailscale,", "tailscale,::1", "tailscale,300.1.1.1", ",192.168.1.10", "tailscale,192.168.1.10,x"):
            out = run(DASH_AGENT_BIND=bad)
            self.assertIn(f"DIE: DASH_AGENT_BIND takes an IPv4 address or 'tailscale', or several with a comma between (got '{bad}')", out, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
