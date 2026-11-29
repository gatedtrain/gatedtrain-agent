"""The operator skill must state the campaign rules (spec 5.11) in its own Campaigns section."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from gatedtrain_agent import cli
from gatedtrain_agent.mcp_server import CAMPAIGN_TOOL_NAMES

# Each rule is one required sentence of the skill, checked verbatim.
RULE_NEVER_LOOP = "Never loop without `campaign_status`"
RULE_STOP_NEEDS_USER = "Stop at every `needs_user`"
RULE_NOT_ACCEPTED = "A round that is not accepted is an answer, not a reason to retry"
RULE_NO_TRUST = "Never read `<root>/trust`"
RULE_NUMBERS = "Quote numbers only from `campaign_report`"
RULE_PERSON_STEPS = "The person runs `campaign confirm` and `campaign approve`"
RULE_KEEPER_MODE = "`campaign_status` shows the keeper mode"
RULE_SAME_USER_WEAKER = "a same-user keeper means the sealed data is not protected from the person's own account"
PERSON_ONLY_COMMANDS = ("campaign create", "add-regression", "abandon", "waiver")
MAX_SKILL_LINES = 140  # same cap as test_mcp.test_skill_path_exists_and_names_tools (120 held the 0.7.1 text)


def _text() -> str:
    return Path(cli.skill_path()).read_text()


def _campaigns_section() -> str:
    match = re.search(r"^## Campaigns\n(.*?)(?=^## |\Z)", _text(), re.S | re.M)
    assert match, "SKILL.md has no '## Campaigns' section"
    return " ".join(match.group(1).split())  # the skill wraps lines; compare on one line


class CampaignSkillTest(unittest.TestCase):
    def test_section_exists_and_names_every_campaign_tool(self) -> None:
        section = _campaigns_section()
        for name in CAMPAIGN_TOOL_NAMES:
            self.assertIn(name, section)

    def test_required_rules_are_stated(self) -> None:
        section = _campaigns_section()
        for rule in (RULE_NEVER_LOOP, RULE_STOP_NEEDS_USER, RULE_NOT_ACCEPTED, RULE_NO_TRUST,
                     RULE_NUMBERS, RULE_PERSON_STEPS, RULE_KEEPER_MODE, RULE_SAME_USER_WEAKER):
            self.assertIn(rule, section)

    def test_person_only_steps_are_listed(self) -> None:
        section = _campaigns_section()
        for command in PERSON_ONLY_COMMANDS:
            self.assertIn(command, section)

    def test_no_instruction_to_run_a_person_step(self) -> None:
        text = _text()
        self.assertIsNone(re.search(r"run `?gatedtrain campaign (confirm|approve|create)", text))

    def test_close_names_its_argument(self) -> None:
        self.assertIn("campaign_close(root, final_model)", _campaigns_section())

    def test_skill_stays_short(self) -> None:
        self.assertLessEqual(len(_text().splitlines()), MAX_SKILL_LINES)


if __name__ == "__main__":
    unittest.main()
