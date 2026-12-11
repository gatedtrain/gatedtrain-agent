"""A stranger can install the agent from the README alone (AI-native M1b, CPU dry-run findings F1 to F4, F12).

The agent is not on PyPI, so the README must give the exact install lines, the Python versions that work, the way to
read the installed version (the command has no `--version`) and the fact that `git` must be installed. Like
`test_release.py`, these read the repository's README and skip in an installed copy.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST_PATH = re.compile(r"(/home/|/Users/|/mnt/)")


def _install_section() -> str:
    path = ROOT / "README.md"
    if not path.is_file():
        raise unittest.SkipTest("README.md is not in this copy (run the tests from a repository checkout)")
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^## Install\n(.*?)(?=^## )", text, re.S | re.M)
    assert match, "no '## Install' section"
    return match.group(1)


class InstallSectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.section = _install_section()
        cls.flat = " ".join(cls.section.split())

    def test_says_it_is_not_on_pypi_and_the_line_is_the_tag(self) -> None:
        self.assertIn("not on PyPI", self.flat)
        self.assertRegex(self.section, r'(?m)^python -m pip install "gatedtrain-agent @ git\+https://github\.com/gatedtrain/'
                                       r'gatedtrain-agent@v0\.2\.1"$')

    def test_the_whole_path_from_nothing_to_a_working_command(self) -> None:
        self.assertIn("python3.12 -m venv .venv", self.section)
        self.assertIn(". .venv/bin/activate", self.section)
        self.assertIn("installs `gatedtrain>=0.8,<0.9`", self.flat)                                  # no separate line
        self.assertRegex(self.flat, r"Python 3\.12 or 3\.13")
        self.assertIn("gatedtrain-agent --help", self.section)

    def test_names_the_prerequisites_a_new_user_hits(self) -> None:
        self.assertRegex(self.flat, r"(?i)`git` must be installed|needs `git`")                      # pip runs git
        self.assertIn("python3.12-venv", self.section)                                               # stock Ubuntu
        self.assertIn("uv venv --python 3.12 .venv", self.section)
        self.assertIn("uv pip install", self.section)

    def test_the_version_is_read_with_pip_show(self) -> None:
        self.assertIn("python -m pip show gatedtrain-agent", self.section)
        self.assertRegex(self.flat, r"no `--version`")

    def test_a_pack_is_installed_the_same_way_from_its_own_readme(self) -> None:
        self.assertIn("gatedtrain-pack-text-task", self.section)
        self.assertRegex(self.flat, r"(?i)its own README")

    def test_no_machine_facts(self) -> None:
        self.assertNotRegex(self.section, HOST_PATH)


class DecisionsExampleTest(unittest.TestCase):
    def test_a_decisions_file_example_with_the_method_the_text_task_pack_requires(self) -> None:
        """F-Q7: `do` stops at write_recipe without a method; the README shows the file a person writes."""
        path = ROOT / "README.md"
        if not path.is_file():
            raise unittest.SkipTest("README.md is not in this copy")
        text = path.read_text(encoding="utf-8")
        self.assertIn('{"write_recipe": {"method": "sft"}}', text)
        self.assertIn("--decisions decisions.json", text)


if __name__ == "__main__":
    unittest.main()
