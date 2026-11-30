"""The `gatedtrain-agent` console script."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from gatedtrain_agent.client import Client
from gatedtrain_agent.walker import EXIT_INTERRUPTED, walk, walk_campaign


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gatedtrain-agent", description="Drivers for gatedtrain AI-native projects")
    sub = parser.add_subparsers(dest="command", required=True)
    do = sub.add_parser("do", help="walk a project's stages (or a campaign's rounds) and stop where a person is needed")
    do.add_argument("root", help="project root (with --campaign: the campaign root)")
    do.add_argument("--campaign", action="store_true",
                    help="walk a campaign's rounds; --goal, --data, --pipeline and --keeper (all four) create the "
                         "next round's project inside the root")
    do.add_argument("--goal")
    do.add_argument("--data")
    do.add_argument("--pipeline")
    do.add_argument("--keeper", help="keeper socket path")
    do.add_argument("--gpu-hours")
    do.add_argument("--accept-inconclusive", action="store_true",
                    help="accept an inconclusive data size (the result is reported INCONCLUSIVE)")
    do.add_argument("--scorer", help="the deciding metric's scorer (the person's choice; the plan must offer it)")
    do.add_argument("--scorer-param", action="append", default=[], metavar="KEY=NUMBER",
                    help="a parameter of the scorer (repeatable)")
    do.add_argument("--margin", help="the margin the new model must beat the base by (0 to 0.5)")
    do.add_argument("--decisions", metavar="FILE",
                    help="a JSON object {stage: decision} written by the person: each decision is passed to that stage "
                         "when it runs (never a trust stage, never metric_confirmed, accept_inconclusive or rerun)")
    do.set_defaults(func=_do)
    sub.add_parser("mcp", help="serve the MCP tools over stdio").set_defaults(func=_mcp)
    sub.add_parser("skill-path", help="print the path of the packaged operator skill").set_defaults(func=_skill_path)
    return parser


def _number(text: str, what: str, parser: argparse.ArgumentParser) -> float:
    try:
        value = float(text)
    except ValueError:
        parser.error(f"{what} is not a number")
    if not math.isfinite(value):
        parser.error(f"{what} is not a finite number")
    return value


def _metric_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict | None:
    """`{scorer, scorer_params?, margin?}` from `--scorer`, `--scorer-param KEY=NUMBER` and `--margin`; None without
    `--scorer`. The parameters and the margin need `--scorer`."""
    if args.scorer is None:
        if args.scorer_param or args.margin is not None:
            parser.error("--scorer-param and --margin need --scorer")
        return None
    if not args.scorer.strip():
        parser.error("--scorer is empty")
    metric: dict = {"scorer": args.scorer}
    params: dict[str, float] = {}
    for item in args.scorer_param:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--scorer-param {item!r} is not KEY=NUMBER")
        if key in params:
            parser.error(f"--scorer-param {key} is given twice")
        if "_" in value:
            parser.error(f"--scorer-param {key} is not a plain number")
        params[key] = _number(value, f"--scorer-param {key}", parser)
    if params:
        metric["scorer_params"] = params
    if args.margin is not None:
        metric["margin"] = _number(args.margin, "--margin", parser)
    return metric


def _no_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("a number outside the double range")
    return value


def _decisions_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict | None:
    """The `--decisions` document: a JSON object of objects (no NaN or Infinity); None without the option."""
    if args.decisions is None:
        return None
    try:
        doc = json.loads(Path(args.decisions).read_text(encoding="utf-8"), parse_constant=_no_constant,
                         parse_float=_finite_float)
    except (OSError, ValueError, RecursionError):
        parser.error("--decisions is not a readable JSON file")
    if not isinstance(doc, dict) or not all(isinstance(v, dict) for v in doc.values()):
        parser.error("--decisions must hold one JSON object whose values are objects: {stage: decision}")
    return doc


def _do_campaign(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.scorer is not None or args.scorer_param or args.margin is not None or args.decisions is not None:
        parser.error("--scorer, --scorer-param, --margin and --decisions are not used with --campaign")
    if args.accept_inconclusive:
        parser.error("--accept-inconclusive is not used with --campaign: a round never accepts an inconclusive "
                     "data size")
    if args.gpu_hours:
        parser.error("--gpu-hours is not used with --campaign: the keeper sets each round's budget")
    given = {"goal": args.goal, "data": args.data, "pipeline": args.pipeline, "keeper": args.keeper}
    if any(given.values()) and not all(given.values()):
        parser.error("with --campaign, --goal, --data, --pipeline and --keeper go together")
    root = Path(args.root).resolve()
    ask = input if sys.stdin.isatty() else None
    return walk_campaign(Client(), root, project_args=given if all(given.values()) else None, ask=ask,
                         out=sys.stdout)


def _do(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.campaign:
        return _do_campaign(args, parser)
    given = [args.goal, args.data, args.pipeline]
    if any(given) and not all(given):
        parser.error("--goal, --data and --pipeline go together")
    metric = _metric_from_args(args, parser)
    decisions = _decisions_from_args(args, parser)
    root = Path(args.root).resolve()
    client = Client()
    if all(given):
        cmd = ["project", "create", str(root), "--goal", args.goal, "--data", args.data, "--pipeline", args.pipeline]
        if args.keeper:
            cmd += ["--keeper", args.keeper]
        if args.gpu_hours:
            cmd += ["--gpu-hours", args.gpu_hours]
        env = client.call(cmd)
        if not env.ok:
            print("create: refused")
            for line in env.problem_lines():
                print(f"  {line}")
            return 3
        print("create: done")
    ask = input if sys.stdin.isatty() else None
    return walk(client, root, accept_inconclusive=args.accept_inconclusive, ask=ask, out=sys.stdout, metric=metric,
                decisions=decisions)


def skill_path() -> str:
    return str(Path(__file__).resolve().parent / "skill" / "SKILL.md")


def _skill_path(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    print(skill_path())
    return 0


def _mcp(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from gatedtrain_agent.mcp_server import serve
    serve()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args, parser)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
