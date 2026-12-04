"""Release metadata of 0.2.1 stays consistent: the version, the gatedtrain pin, the CI references and the README.

These read the repository's own files (they are not part of the wheel), so each test skips with a message when run
from an installed copy.
"""

from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

import gatedtrain_agent

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.2.1"
PIN = "gatedtrain>=0.8,<0.9"


def _read(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        raise unittest.SkipTest(f"{rel} is not in this copy (run the tests from a repository checkout)")
    return path.read_text(encoding="utf-8")


class ReleaseTest(unittest.TestCase):
    def test_version_is_the_same_in_the_package_and_in_pyproject(self) -> None:
        project = tomllib.loads(_read("pyproject.toml"))["project"]
        self.assertEqual(project["version"], VERSION)
        self.assertEqual(gatedtrain_agent.__version__, VERSION)

    def test_gatedtrain_pin_is_the_campaign_range(self) -> None:
        deps = tomllib.loads(_read("pyproject.toml"))["project"]["dependencies"]
        self.assertIn(PIN, deps)
        self.assertEqual([d for d in deps if d.startswith("gatedtrain")], [PIN])

    def test_ci_tests_against_gatedtrain_0_8_0(self) -> None:
        text = _read(".github/workflows/test.yml")
        self.assertRegex(text, r"ref: v0\.8\.0\b")
        self.assertIn('"gatedtrain==0.8.0"', text)
        self.assertNotRegex(text, r"v0\.5\.0|gatedtrain==0\.5")

    def test_readme_names_the_pin_the_install_tag_and_the_release_notes(self) -> None:
        text = _read("README.md")
        self.assertIn(f"`{PIN}`", text)
        self.assertIn("gatedtrain-agent@v0.2.1", text)
        self.assertRegex(text, r"(?m)^### 0\.2\.1$")
        self.assertLess(text.index("### 0.2.1"), text.index("### 0.2.0"))
        self.assertLess(text.index("### 0.2.0"), text.index("### 0.1.1"))
        # No stale statements about the old pin, the old tag or the old test setup.
        for stale in ("gatedtrain>=0.5,<0.6", "still names 0.5", "v0.5.0", "gatedtrain==0.5.0", "gatedtrain-agent@v0.1.1"):
            self.assertNotIn(stale, text, stale)
        self.assertIn("gatedtrain==0.8.0", text)

    def test_readme_does_not_overclaim_the_pin_or_the_stops(self) -> None:
        text = _read("README.md")
        self.assertNotIn("a pinned install always has them", text)
        self.assertNotIn("states the keeper mode on every stop.", text)
        self.assertIn("every stop that waits for the person", text)
        self.assertIn("still pin gatedtrain below 0.8", text)

    def test_test_support_names_the_0_8_0_checkout(self) -> None:
        self.assertNotIn("v0.5.0", _read("tests/_support.py"))

    def test_release_notes_state_the_pin_change_and_the_new_tools(self) -> None:
        text = _read("README.md")
        section = text[text.index("### 0.2.0"):text.index("### 0.1.1")]
        for needle in ("gatedtrain>=0.8,<0.9", "0.5", "campaign_status", "campaign_round_open", "campaign_close",
                       "campaign_report", "end-to-end"):
            self.assertIn(needle, section, needle)
        self.assertRegex(section, re.compile(r"(?is)gatedtrain 0\.5.{0,80}0\.7|0\.5 to 0\.7|0\.5–0\.7"))


if __name__ == "__main__":
    unittest.main()
