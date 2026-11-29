"""`do --scorer/--scorer-param/--margin/--decisions`: the person's metric and the person's per-stage decisions reach
the stages; the trust keys stay the person's (T3)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from _support import write_fake_cli

from gatedtrain_agent import cli
from gatedtrain_agent.client import Client
from gatedtrain_agent.walker import EXIT_NEEDS_PERSON, walk
from test_walker import FAKE, status

CHOICES = {"available_scorers": {"exact_match": "the share of items whose answer matches yours exactly",
                                 "numeric_match": "the share of items whose number is within the tolerance of yours"}}
PLAN = {"data": {"needs_user": "confirm_metric", "summary": "I will count exact matches.", "choices": CHOICES}}
REPORT = {"data": {"report": {"status": "PASS"}}}
METRIC = {"scorer": "numeric_match", "scorer_params": {"abs_tol": 0.005}, "margin": 0.02}


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "proj"
        self.root.mkdir()
        self.client = Client(write_fake_cli(self.tmp, FAKE))

    def walk(self, table: dict, *, keeper=False, ask=None, metric=None, decisions=None) -> tuple[int, str]:
        (self.tmp / "table.json").write_text(json.dumps(table))
        if keeper:
            (self.root / "trust").mkdir(exist_ok=True)
            (self.root / "trust" / "keeper.json").write_text("{}")
        out = io.StringIO()
        code = walk(self.client, self.root, ask=ask, out=out, metric=metric, decisions=decisions)
        return code, out.getvalue()

    def calls(self) -> list[dict]:
        path = self.tmp / "calls.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def run_decisions(self) -> dict:
        return {c["stage"]: c.get("decision") for c in self.calls() if c["sub"] == "run"}


class MetricTests(_Base):
    def test_without_flags_the_decision_is_unchanged(self) -> None:
        code, _ = self.walk({"status": status(done=["a"]), "plan:preregister": PLAN, "report": REPORT},
                            ask=lambda _p: "yes")
        self.assertEqual(code, 0)
        self.assertEqual(self.run_decisions()["preregister"], {"metric_confirmed": True})

    def test_the_metric_lands_in_the_decision_file_of_a_keeper_project(self) -> None:
        code, out = self.walk({"status": status(done=["a"]), "plan:preregister": PLAN,
                               "run:preregister": {"exit": 3, "problems": [
                                   {"rule": "AN-18", "field": "f", "message": "not confirmed", "fix": "c"}]}},
                              keeper=True, metric=METRIC)
        dec = self.root / "agent" / "decisions" / "preregister.json"
        self.assertEqual(code, EXIT_NEEDS_PERSON)
        self.assertEqual(json.loads(dec.read_text()), {"metric_confirmed": True, **METRIC})
        self.assertIn(f"gatedtrain keeper confirm {self.root} --decision {dec}", out)       # the same file
        self.assertIn("again with the same --scorer", out)       # the rerun must carry the metric the keeper confirmed

    def test_a_terminal_confirmation_shows_the_chosen_metric_from_the_plan_texts(self) -> None:
        prompts = []
        code, out = self.walk({"status": status(done=["a"]), "plan:preregister": PLAN, "report": REPORT},
                              ask=lambda p: prompts.append(p) or "yes", metric=METRIC)
        self.assertEqual(code, 0)
        self.assertEqual(self.run_decisions()["preregister"], {"metric_confirmed": True, **METRIC})
        self.assertIn("numeric_match", out)
        self.assertIn("the share of items whose number is within the tolerance of yours", out)   # gatedtrain's text
        self.assertIn("abs_tol", out)
        self.assertIn("0.02", out)
        self.assertIn("does not describe", out)                       # the plan sentence above is for the default

    def test_a_scorer_the_plan_does_not_offer_runs_nothing(self) -> None:
        code, out = self.walk({"status": status(done=["a"]), "plan:preregister": PLAN},
                              ask=lambda _p: "yes", metric={"scorer": "gsm8k_answer"})
        self.assertEqual(code, 3)
        self.assertIn("gsm8k_answer", out)
        self.assertEqual([c for c in self.calls() if c["sub"] == "run"], [])
        self.assertFalse((self.root / "agent" / "decisions" / "preregister.json").exists())

    def test_the_metric_never_reaches_another_stage(self) -> None:
        self.walk({"status": status(), "report": REPORT}, ask=lambda _p: "yes", metric=METRIC)
        for stage, decision in self.run_decisions().items():
            self.assertIsNone(decision, stage)

    def test_no_tty_still_stops_for_the_person(self) -> None:
        code, _ = self.walk({"status": status(done=["a"]), "plan:preregister": PLAN}, metric=METRIC)
        self.assertEqual(code, EXIT_NEEDS_PERSON)
        self.assertEqual([c for c in self.calls() if c["sub"] == "run"], [])


class DecisionsTests(_Base):
    def test_a_stage_decision_is_passed_when_the_stage_runs(self) -> None:
        code, _ = self.walk({"status": status(done=["preregister"]), "report": REPORT},
                            decisions={"a": {"method": "sft", "budget": "small"}})
        self.assertEqual(code, 0)
        self.assertEqual(self.run_decisions()["a"], {"method": "sft", "budget": "small"})
        self.assertIsNone(self.run_decisions()["gate"])
        self.assertEqual(json.loads((self.root / "agent" / "decisions" / "a.json").read_text()),
                         {"method": "sft", "budget": "small"})

    def test_trust_keys_and_trust_stages_are_the_persons_and_refused_before_anything_runs(self) -> None:
        bad = [{"a": {"metric_confirmed": True}}, {"a": {"accept_inconclusive": True}}, {"a": {"rerun": True}},
               {"a": {"method": "sft", "rerun": False}}, {"preregister": {"scorer": "exact_match"}},
               {"nosuchstage": {"x": 1}}, {"a": "sft"}, {"a": ["x"]}, {"a": None}]
        for decisions in bad:
            with self.subTest(decisions=decisions):
                (self.tmp / "calls.jsonl").unlink(missing_ok=True)
                code, out = self.walk({"status": status(), "report": REPORT}, decisions=decisions)
                self.assertEqual(code, 3, out)
                self.assertEqual([c for c in self.calls() if c["sub"] == "run"], [])
                self.assertFalse((self.root / "agent" / "decisions").exists())

    def test_a_done_stage_is_not_rerun_for_its_decision(self) -> None:
        self.walk({"status": status(done=["a"]), "report": REPORT}, decisions={"a": {"x": 1}})
        self.assertNotIn("a", self.run_decisions())


class CliParseTests(unittest.TestCase):
    def parse(self, *argv: str):
        parser = cli._build_parser()
        return parser, parser.parse_args(["do", "/r", *argv])

    def test_metric_flags(self) -> None:
        parser, a = self.parse("--scorer", "numeric_match", "--scorer-param", "abs_tol=0.005",
                               "--scorer-param", "rel_tol=0", "--margin", "0.02")
        self.assertEqual(cli._metric_from_args(a, parser),
                         {"scorer": "numeric_match", "scorer_params": {"abs_tol": 0.005, "rel_tol": 0.0},
                          "margin": 0.02})
        parser, a = self.parse("--scorer", "exact_match")
        self.assertEqual(cli._metric_from_args(a, parser), {"scorer": "exact_match"})
        parser, a = self.parse()
        self.assertIsNone(cli._metric_from_args(a, parser))

    def test_metric_flag_errors(self) -> None:
        for argv in (["--margin", "0.1"], ["--scorer-param", "abs_tol=1"], ["--scorer", "x", "--scorer-param", "novalue"],
                     ["--scorer", "x", "--scorer-param", "a=notanumber"], ["--scorer", "x", "--scorer-param", "a=nan"],
                     ["--scorer", "x", "--margin", "inf"], ["--scorer", "x", "--margin", "abc"],
                     ["--scorer", "x", "--scorer-param", "a=1", "--scorer-param", "a=2"], ["--scorer", ""]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parser, a = self.parse(*argv)
                cli._metric_from_args(a, parser)

    def test_decisions_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "d.json"
            path.write_text('{"write_recipe": {"method": "sft"}}')
            parser, a = self.parse("--decisions", str(path))
            self.assertEqual(cli._decisions_from_args(a, parser), {"write_recipe": {"method": "sft"}})
            for text in ("not json", "[]", '{"a": 1}', '{"a": {"b": {"c": 1}, "d": NaN}}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(SystemExit):
                    cli._decisions_from_args(a, parser)
            with self.assertRaises(SystemExit):
                parser, a = self.parse("--decisions", str(Path(d) / "absent.json"))
                cli._decisions_from_args(a, parser)

    def test_flags_are_refused_with_campaign(self) -> None:
        for argv in (["--campaign", "--scorer", "exact_match"], ["--campaign", "--decisions", "/x"]):
            parser, a = self.parse(*argv)
            with self.assertRaises(SystemExit):
                cli._do(a, parser)


if __name__ == "__main__":
    unittest.main()
