"""`do`: walk a project's stages in order (or, with `--campaign`, a campaign's rounds) and stop, in plain words,
wherever a person is needed."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO

import yaml

from gatedtrain_agent.client import Client, Envelope, shown_text
from gatedtrain_agent.runs import RunBusy, hold

EXIT_NEEDS_PERSON = 4
_EXIT_NOT_PASS = 1
_EXIT_REFUSED = 3
EXIT_INTERRUPTED = 130


def _decision_file(root: Path, stage: str, decision: dict) -> Path:
    """The stage's decision file, created fresh: an old file or a planted link is removed first and the new file is
    made with O_EXCL | O_NOFOLLOW, so a write never goes through a link."""
    path = root / "agent" / "decisions" / f"{stage}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(decision))
    return path


def _plain(text: object) -> str:
    """Text of a pack or a plan that is printed back, with control characters (escape sequences, line breaks) written
    as `\\xNN`, so it cannot forge a line or move the cursor."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", lambda m: f"\\x{ord(m.group(0)):02x}", str(text))


def _stage_order(root: Path, stages: dict) -> list[str]:
    """Pipeline order. The `--json` envelope sorts keys, so `project status` loses it; the project's own
    `pipeline.yaml` has it. Without that file, fall back to the status keys as given."""
    names: list[str] = []
    try:
        raw = yaml.safe_load((root / "pipeline.yaml").read_text(encoding="utf-8"))
        names = [s["name"] for s in raw["stages"] if isinstance(s, dict) and s.get("name") in stages]
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        names = []
    return names + [n for n in stages if n not in names]


def _print_problems(env: Envelope, out: TextIO) -> None:
    for line in env.problem_lines():
        print(f"  {line}", file=out)


def _crashed(env: Envelope, command: str) -> bool:
    """True for an envelope the client built from a crash or garbage, or one of another command."""
    return not env.command.startswith(command) or any(p.get("rule") == "AGENT" for p in env.problems)


def _finish(client: Client, root: Path, out: TextIO, gate_failed: bool) -> int:
    """Run `project report`, print where it is and the gate status; exit 0 on PASS, else 1."""
    rep = client.call(["project", "report", str(root)])
    data = rep.data or {}
    report = data.get("report") or {}
    status = report.get("status") if isinstance(report, dict) else None
    if _crashed(rep, "project report") or rep.exit_code not in (0, _EXIT_NOT_PASS):
        print("report: refused", file=out)
        _print_problems(rep, out)
        return _EXIT_REFUSED
    if data.get("report_md"):
        print(f"report: {data['report_md']}", file=out)
    print(f"gate: {status or ('PASS' if rep.exit_code == 0 else 'not PASS')}", file=out)
    return 0 if rep.exit_code == 0 and not gate_failed else _EXIT_NOT_PASS


def _needs_person(out: TextIO, name: str, summary: str, *lines: str, value: str | None = None) -> int:
    print(f"{name}: needs a person" + (f" ({value})" if value else ""), file=out)
    if summary:
        print(f"  {_plain(summary)}", file=out)
    for line in lines:
        print(f"  {line}", file=out)
    return EXIT_NEEDS_PERSON


def _busy(out: TextIO, exc: RunBusy) -> int:
    print(f"busy: {exc}", file=out)
    return _EXIT_REFUSED


# Decision keys that only the person sets (T3): the metric confirmation, an inconclusive data size and a rerun.
PERSON_ONLY_KEYS = frozenset({"metric_confirmed", "accept_inconclusive", "rerun"})
# Stage types of gatedtrain's trust stages: their decisions are the person's, never a `--decisions` entry.
TRUST_STAGE_TYPES = frozenset({"intake_seal", "preregister", "evaluate_sealed", "gate", "report"})


def _stage_types(root: Path) -> dict[str, str] | None:
    """`{stage name: stage type}` from the project's own pipeline.yaml; None when it cannot be read."""
    try:
        raw = yaml.safe_load((root / "pipeline.yaml").read_text(encoding="utf-8"))
        return {s["name"]: s.get("stage", s["name"]) for s in raw["stages"] if isinstance(s, dict) and "name" in s}
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        return None


def _decision_problems(root: Path, stages: dict, decisions: Mapping[str, Any]) -> list[str]:
    """Why a `--decisions` document is refused, before any stage runs: an unknown stage, a trust stage, a value that
    is not an object, a person-only key."""
    types = _stage_types(root)
    out: list[str] = []
    if types is None and decisions:
        return ["--decisions needs the project's pipeline.yaml to tell trust stages from the others, and it cannot "
                "be read"]
    for name, decision in decisions.items():
        if name not in stages:
            out.append(f"--decisions names {name!r}, which is not a stage of this project")
        elif name in TRUST_STAGE_TYPES or (types or {}).get(name) in TRUST_STAGE_TYPES:
            out.append(f"--decisions names the trust stage {name!r}: its decision is the person's (use --scorer, "
                       "--margin and the typed confirmation)")
        if not isinstance(decision, dict):
            out.append(f"the --decisions entry for {name!r} is not an object")
        else:
            bad = sorted(PERSON_ONLY_KEYS & set(decision))
            if bad:
                out.append(f"the --decisions entry for {name!r} sets {', '.join(bad)}, which only the person sets")
    return out


def _metric_problem(metric: Mapping[str, Any], choices: Any) -> str | None:
    """None when the plan offers the scorer of `metric`; else why not. The offer is gatedtrain's own list."""
    offered = choices.get("available_scorers") if isinstance(choices, dict) else None
    if not isinstance(offered, dict) or metric.get("scorer") not in offered:
        names = ", ".join(sorted(offered)) if isinstance(offered, dict) else "none listed"
        return f"the scorer {metric.get('scorer')!r} is not one the plan offers ({names})"
    return None


def _chosen_metric_lines(metric: Mapping[str, Any], choices: dict) -> list[str]:
    """The metric the person chose on the command line, in gatedtrain's own words for the scorer. The plan sentence
    shown with it was written for the default metric and does not describe this choice."""
    params = metric.get("scorer_params") or {}
    return [f"Chosen metric (from your command line): {_plain(metric['scorer'])}: "
            f"{_plain(choices['available_scorers'][metric['scorer']])}"
            + (f"; parameters {json.dumps(params, sort_keys=True)}" if params else "")
            + (f"; margin {metric['margin']:g}" if "margin" in metric else ""),
            "The plan sentence does not describe this choice; the registration will use it."]


def _registration_mismatch(root: Path, env: Envelope, metric: Mapping[str, Any] | None) -> str | None:
    """None when the registration `preregister` wrote carries the metric the person confirmed (the one on the command
    line, else the default: exact_match, no parameters, margin 0); else why not. A registration that cannot be read
    from the result is reported unchecked, not passed silently."""
    outputs = (env.data or {}).get("outputs")
    ref = outputs.get("registration") if isinstance(outputs, dict) else None
    rel = ref.get("path") if isinstance(ref, dict) else None
    if not isinstance(rel, str) or os.path.isabs(rel) or ".." in Path(rel).parts:
        return "unchecked"
    want = dict(metric or {})
    try:
        art = json.loads((root / rel).read_text(encoding="utf-8"))
        digest = str(art["hash"]).removeprefix("sha256:")
        full = json.loads((root / "trust" / "registrations" / f"{digest}.json").read_text(encoding="utf-8"))
        entry = full["evaluators"][0]
        params = entry.get("params") or {}
        scorer = art["scorer"]
        margin = art["margin"]
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return "unchecked"
    expected_params = want.get("scorer_params") or {}
    ok = (scorer == want.get("scorer", "exact_match") and margin == want.get("margin", 0.0)
          and isinstance(params, dict)
          and all(params.get(k, 0.0) == expected_params.get(k, 0.0) for k in set(params) | set(expected_params)))
    if ok:
        return None
    return (f"the registration (scorer {_plain(scorer)}, parameters {json.dumps(params, sort_keys=True)}, margin "
            f"{_plain(margin)}) differs from what you confirmed: stop, and check {root}/agent/decisions")


def walk(client: Client, root: Path, *, accept_inconclusive: bool = False,
         ask: Callable[[str], str] | None, out: TextIO, metric: Mapping[str, Any] | None = None,
         decisions: Mapping[str, Any] | None = None) -> int:
    """Run every stage that is not done, in pipeline order. Exit 0 PASS, 1 not PASS, 3 refused, 4 person needed.

    `metric` (`{scorer, scorer_params?, margin?}`, from the person's command line) joins the `preregister` decision
    next to the confirmation; `decisions` (`{stage: decision}`, from the person's file) are passed to those stages
    when they run. Neither can carry a person-only key or reach a trust stage.

    Each `project run` holds the project's run lock, so no background run can start beside it."""
    root = Path(root)
    status = client.call(["project", "status", str(root)])
    if not status.ok:
        print("status: refused", file=out)
        _print_problems(status, out)
        return _EXIT_REFUSED
    stages = status.data.get("stages") or {}
    decisions = dict(decisions or {})
    problems = _decision_problems(root, stages, decisions)
    if problems:
        print("decisions: refused", file=out)
        for line in problems:
            print(f"  {line}", file=out)
        return _EXIT_REFUSED
    gate_failed = False
    metric_used = False
    used_decisions: set[str] = set()
    for name in _stage_order(root, stages):
        info = stages[name]
        if isinstance(info, dict) and info.get("status") == "done":
            continue
        plan = client.call(["project", "plan", str(root), name])
        if not plan.ok:
            print(f"{name}: refused", file=out)
            _print_problems(plan, out)
            return _EXIT_REFUSED
        needs = plan.data.get("needs_user")
        summary = plan.data.get("summary", "")
        decision: dict | None = None
        keeper = False
        confirms_metric = needs == "confirm_metric"
        if needs == "data_too_small":
            if not accept_inconclusive:
                return _needs_person(out, name, summary,
                                     "The data is too small for a conclusive result. Re-run with "
                                     "--accept-inconclusive to accept an INCONCLUSIVE outcome, or add data.")
            decision = {"accept_inconclusive": True}
        elif needs == "confirm_metric":
            choices = plan.data.get("choices")
            if metric is not None:
                why = _metric_problem(metric, choices)
                if why:
                    print(f"{name}: refused", file=out)
                    print(f"  {why}", file=out)
                    return _EXIT_REFUSED
            chosen = dict(metric) if metric is not None else {}
            if (root / "trust" / "keeper.json").exists():
                keeper = True
                decision = {"metric_confirmed": True, **chosen}
            elif ask is None:
                return _needs_person(out, name, summary,
                                     "Run `gatedtrain-agent do` at a terminal to confirm the metric.")
            else:
                print(_plain(summary), file=out)
                if metric is not None:
                    for line in _chosen_metric_lines(metric, choices):
                        print(line, file=out)
                try:
                    answer = ask("Type yes to confirm this metric: ")
                except (EOFError, KeyboardInterrupt):
                    print("", file=out)
                    return _needs_person(out, name, "", "No answer: nothing was confirmed.")
                if answer.strip() != "yes":
                    return _needs_person(out, name, "", "The metric was not confirmed.")
                decision = {"metric_confirmed": True, **chosen}
        elif needs:
            return _needs_person(out, name, summary, value=str(needs))
        elif name in decisions:
            decision = dict(decisions[name])
            used_decisions.add(name)
        if confirms_metric:
            metric_used = metric is not None
        args = ["project", "run", str(root), name]
        path: Path | None = None
        env: Envelope | None = None
        try:
            with hold(root, name) as held:
                if decision is not None:
                    path = _decision_file(root, name, decision)
                    args += ["--decision", str(path)]
                env = client.call(args, on_start=held.child)
        except KeyboardInterrupt:
            print(f"{name}: interrupted", file=out)
            return EXIT_INTERRUPTED
        except RunBusy as exc:
            return _busy(out, exc)
        except (OSError, ValueError) as exc:
            if env is not None:
                # The stage ran; only releasing the lock failed. Say what the stage did, then stop.
                print(f"{name}: ran (exit {env.exit_code})", file=out)
                _print_problems(env, out)
                print(f"  AGENT run lock: could not release it: {exc}", file=out)
            else:
                print(f"{name}: refused", file=out)
                print(f"  AGENT run lock or decision file: {exc}", file=out)
            return _EXIT_REFUSED
        if env.exit_code == _EXIT_NOT_PASS and "stage" in env.data:
            gate_failed = True
            print(f"{name}: done", file=out)
            continue
        if not env.ok:
            if keeper and any(p.get("rule") == "AN-18" for p in env.problems):
                chosen_lines = _chosen_metric_lines(metric, plan.data.get("choices")) if metric is not None else [
                    "No metric was chosen on the command line: the decision file holds the DEFAULT metric "
                    "(exact_match, margin 0)."]
                again = ["Then run `gatedtrain-agent do` again with the same --scorer, --scorer-param and --margin "
                         "(without them the default metric is sent and the keeper refuses what you confirmed)."]
                return _needs_person(out, name, _plain(summary), *env.problem_lines(), *chosen_lines,
                                     "The keeper must confirm this metric. Run:",
                                     f"gatedtrain keeper confirm {shlex.quote(str(root))} --decision "
                                     f"{shlex.quote(str(path))}", *again)
            print(f"{name}: refused", file=out)
            _print_problems(env, out)
            return _EXIT_REFUSED
        if confirms_metric:
            why = _registration_mismatch(root, env, metric)
            if why == "unchecked":
                print(f"{name}: done (the registration could not be compared with the confirmed metric)", file=out)
                continue
            if why:
                print(f"{name}: refused", file=out)
                print(f"  {why}", file=out)
                return _EXIT_REFUSED
        print(f"{name}: {'reused' if env.data.get('reused') else 'done'}", file=out)
    if metric is not None and not metric_used:
        print("metric flags ignored: no stage asked for the metric (preregister is already done)", file=out)
    unused = sorted(set(decisions) - used_decisions)
    if unused:
        print(f"--decisions entries not used: {', '.join(unused)} (the stage is done or needs a person)", file=out)
    return _finish(client, root, out, gate_failed)


# ---- `do --campaign`: walk a campaign's rounds (design 5.10, 5.11) -------------------------------------------------

# One invocation needs at most three status reads: open an approved round, run its project, see it settle (then it
# stops for the person). The cap leaves room for that and bounds a keeper whose status never moves, so the walker
# can never loop.
MAX_CAMPAIGN_STEPS = 6
# The campaign states gatedtrain's keeper shows (CAMPAIGN_STATES in gatedtrain). `damaged` and any state not listed
# here are refused: the walker acts only on states it knows.
KNOWN_CAMPAIGN_STATES = frozenset({"awaiting_confirmation", "open", "closing", "closed", "damaged"})
# Round states of a round that is opened and not finished; settled and abandoned rounds are finished.
_ROUND_IN_PROGRESS = frozenset({"planned", "submitted"})
# A round project's directory inside the campaign root: verify_campaign finds round projects only inside the root,
# and the round number keeps each round's directory apart.
ROUND_PROJECT_DIR = "round{n}"
# What a round project directory must hold: gatedtrain's project file and its keeper binding (KEEPER_BINDING in
# gatedtrain), both written by `project create --keeper`. Only their presence is checked; nothing under trust/ is read.
ROUND_PROJECT_FILES = ("project.yaml", "trust/keeper.json")
# The campaign rule id of gatedtrain's refusals: gatedtrain campaign_rules.RULE (AN-37).
CAMPAIGN_RULE = "AN-37"
# The keeper's refusal field of `round-open` when the person has not approved the round. The 0.8 keeper checks the
# approval first, so an approval refusal says nothing about the budget or the caps.
_APPROVAL_FIELD = (CAMPAIGN_RULE, "approval")
# The `admit_round` refusal fields (gatedtrain campaign_rules): the campaign stops by itself (a refusal after approval).
CAMPAIGN_STOP_FIELDS = frozenset({"max_rounds", "max_consecutive_fails", "s_wealth", "r_wealth", "gpu_hours"})
_CAMPAIGN_PASS = "PASS"


def _sentence(*parts: str) -> str:
    return " ".join(parts)


def _again(q: str) -> str:
    return f"`gatedtrain-agent do --campaign {q}`"


def _round_project_problem(root: Path, project: Path) -> str | None:
    """Why `project` cannot be a round's project, or None when it is absent or a gatedtrain project bound to a keeper
    that is a plain directory directly inside the campaign root. A link (dangling or not), a file, a directory outside
    the root or one without the project files is refused, so the walker never runs stages somewhere else."""
    if project.is_symlink():
        return f"{project} is a symbolic link; a round project must be a plain directory inside the campaign root"
    if not project.exists():
        return None
    if not project.is_dir():
        return f"{project} is not a directory"
    if project.resolve().parent != root.resolve():
        return f"{project} is not directly inside the campaign root"
    missing = [name for name in ROUND_PROJECT_FILES if not (project / name).is_file()]
    if missing:
        return f"{project} is not a gatedtrain project bound to a keeper (it has no {', '.join(missing)})"
    return None


def _not_a_round_project(out: TextIO, n: int, problem: str, q: str) -> int:
    print(f"round {n}: refused", file=out)
    print(f"  {problem}. Nothing was run. Move it out of the campaign root, then run {_again(q)} again.", file=out)
    return _EXIT_REFUSED


def _tool_failed(out: TextIO, name: str, result: dict) -> int:
    """Print a campaign tool's refusal (gatedtrain's problems, or the tool's own error) and return exit 3."""
    print(f"{name}: refused", file=out)
    if "error" in result:
        print(f"  {result['error']}", file=out)
    for p in result.get("problems") or []:
        print(f"  {p.get('rule', '')} {p.get('field', '')}: {p.get('message', '')} (fix: {p.get('fix', '')})",
              file=out)
    return _EXIT_REFUSED


def _campaign_refused(out: TextIO, sentence: str) -> int:
    print("campaign: refused", file=out)
    print(f"  {sentence}", file=out)
    return _EXIT_REFUSED


def _checked_rounds(data: dict, shown: frozenset[str]) -> list[dict] | None:
    """The status's rounds when each is `{n, state, accepted}` numbered 1, 2, ... with a shown state and a boolean
    `accepted`; None otherwise (the walker then refuses rather than guess)."""
    rounds = data.get("rounds")
    if not isinstance(rounds, list):
        return None
    for i, r in enumerate(rounds, 1):
        if not (isinstance(r, dict) and r.get("n") == i and r.get("state") in shown
                and isinstance(r.get("accepted"), bool)):
            return None
    return rounds


def _campaign_finish(tools, root: Path, out: TextIO) -> int:
    """A closed campaign: print the signed report's headline; exit 0 on PASS, else 1."""
    rep = tools.campaign_report(str(root))
    if not rep.get("ok"):
        return _tool_failed(out, "report", rep)
    report = (rep.get("data") or {}).get("report")
    headline = report.get("headline") if isinstance(report, dict) else None
    print(f"campaign: closed, headline: {headline if headline else 'none'}", file=out)
    print(f"  The signed report: `gatedtrain campaign report {shlex.quote(str(root))}`.", file=out)
    return 0 if headline == _CAMPAIGN_PASS else _EXIT_NOT_PASS


def _create_round_project(client: Client, project: Path, n: int, args: dict) -> Envelope:
    cmd = ["project", "create", str(project), "--goal", f"{args['goal']}, round {n}", "--data", args["data"],
           "--pipeline", args["pipeline"], "--keeper", args["keeper"]]
    return client.call(cmd)


def _mode_line(mode: object) -> str:
    """One plain line for the keeper mode a campaign status showed (the tool has already checked that it is one of
    KEEPER_MODES); a same-user keeper says what that weakens, and a status without a mode says so."""
    if mode == "separate_user":
        return "keeper mode: separate_user"
    if mode == "same_user":
        return ("keeper mode: same_user (weaker: a process under the owner's account can read the sealed data and "
                "the signing key)")
    return "keeper mode: not shown by this gatedtrain"


def walk_campaign(client: Client, root: Path, *, project_args: dict | None,
                  ask: Callable[[str], str] | None, out: TextIO) -> int:
    """Walk a campaign's rounds and stop wherever a person is needed. Exit 0 when the closed campaign's headline is
    PASS, 1 when it is not, 3 on a refusal, 4 when a person is needed (every round start, every `needs_user`).

    Each step starts from `campaign status`, so an interrupted run resumes from what the keeper shows. The walker
    only reads the campaign, opens a round the person approved and runs that round's project; confirming, approving,
    abandoning and closing are the person's. It never accepts an inconclusive data size. A round that ends in this
    invocation stops the walker: whether another round starts is the person's decision. `project_args` (goal, data,
    pipeline, keeper) is used only to create the next round's project inside the root; a round project that is a link,
    not a directory, outside the root or not a keeper-bound gatedtrain project is refused before any stage runs.

    Recorded decision: the walker never closes a campaign (it has no close option and never calls `campaign_close`);
    the person closes with `gatedtrain campaign close`, and a later `do --campaign` on the closed campaign reads its
    signed report: exit 0 when the headline is PASS, 1 otherwise. It shows no round cost either: the A1 tools have no
    round-plan view, and the person's `gatedtrain campaign approve` shows the round's GPU estimate."""
    from gatedtrain_agent.mcp_server import SHOWN_ROUND_STATES, Tools

    root = Path(root)
    q = shlex.quote(str(root))                        # the root as printed inside a command the person may paste
    tools = Tools(client)
    finished: int | None = None                       # the round this invocation ran to its end
    mode: str | None = None                           # the keeper mode the latest status showed (AN-27)

    def stop(name: str, summary: str, *lines: str) -> int:
        """A stop for the person, with the observed keeper mode as its last line when the status showed one."""
        return _needs_person(out, name, summary, *lines, _mode_line(mode))

    for _ in range(MAX_CAMPAIGN_STEPS):
        st = tools.campaign_status(str(root))
        if not st.get("ok"):
            return _tool_failed(out, "status", st)
        data = st.get("data") or {}
        mode = data.get("keeper_mode")
        state = data.get("state")
        if state not in KNOWN_CAMPAIGN_STATES or state == "damaged":
            what = ("its signed records cannot be adopted, so every step is refused; restore the campaign "
                    "directory from a backup" if state == "damaged" else
                    "this walker does not know that state; update gatedtrain-agent")
            return _campaign_refused(out, f"The keeper shows the campaign as {shown_text(state)!r}: {what}. "
                                     "Nothing was run.")
        rounds = _checked_rounds(data, SHOWN_ROUND_STATES)
        if rounds is None:
            return _campaign_refused(out, "The campaign status lists its rounds in a shape this walker does not "
                                     "know; nothing was run.")
        if state == "closed":
            return _campaign_finish(tools, root, out)
        if state == "awaiting_confirmation":
            return stop("campaign", "", _sentence(
                f"The campaign is not confirmed yet. Run `gatedtrain campaign confirm {q}` yourself, then run",
                f"{_again(q)} again."))
        if state == "closing":
            return stop("campaign", "", _sentence(
                f"The campaign's close has not finished. Run `gatedtrain campaign close {q}` yourself to finish",
                "it."))
        busy = [r for r in rounds if r["state"] in _ROUND_IN_PROGRESS]
        if busy:
            n, shown = busy[0]["n"], busy[0]["state"]
            project = root / ROUND_PROJECT_DIR.format(n=n)
            if finished == n:
                return _campaign_refused(out, f"Round {n} still shows {shown} after its project finished; nothing "
                                         "more was run.")
            problem = _round_project_problem(root, project)
            if problem:
                return _not_a_round_project(out, n, problem, q)
            if not project.is_dir():
                return stop(f"round {n}", "", _sentence(
                    f"Round {n} is open, but its project is not at {project}. Run its stages with",
                    "`gatedtrain-agent do <its project>`, then run", f"{_again(q)} again."))
            if shown == "planned":
                # The keeper returns the stored round for the same project and refuses any other one, so this
                # checks that the directory is the round's enrolled project before anything runs.
                opened = tools.campaign_round_open(str(root), str(project))
                if not opened.get("ok"):
                    return _tool_failed(out, f"round {n}", opened)
            print(f"round {n}: running {project}", file=out)
            code = walk(client, project, accept_inconclusive=False, ask=ask, out=out)
            if code not in (0, _EXIT_NOT_PASS):
                if code == EXIT_NEEDS_PERSON:
                    print(f"  {_mode_line(mode)}", file=out)
                return code
            finished = n
            continue
        if finished is not None:
            last = rounds[finished - 1]
            told = "accepted." if last["accepted"] else \
                "not accepted. A round that is not accepted is an answer, not a reason to retry."
            return stop(f"round {finished}", "", _sentence(
                f"Round {finished} is finished: {told} Whether to start round {len(rounds) + 1} is your decision:",
                f"approve it with `gatedtrain campaign approve {q}` and run {_again(q)} again, or close the",
                f"campaign with `gatedtrain campaign close {q}`."))
        n = len(rounds) + 1
        project = root / ROUND_PROJECT_DIR.format(n=n)
        problem = _round_project_problem(root, project)
        if problem:
            return _not_a_round_project(out, n, problem, q)
        if not project.exists():
            if project_args is None:
                return stop(f"round {n}", "", _sentence(
                    f"Round {n} needs a round project. Run {_again(q)} again with --goal, --data, --pipeline and",
                    "--keeper (the round's pipeline, for example the text pack's campaign-round pipeline, and the",
                    "campaign's keeper); the round number is added to the goal."))
            env = _create_round_project(client, project, n, project_args)
            if not env.ok:
                print(f"round {n}: refused", file=out)
                _print_problems(env, out)
                return _EXIT_REFUSED
            print(f"round {n}: project created at {project}", file=out)
        opened = tools.campaign_round_open(str(root), str(project))
        if opened.get("ok"):
            print(f"round {n}: opened", file=out)
            continue
        problems = opened.get("problems") or []
        if any((p.get("rule"), p.get("field")) == _APPROVAL_FIELD for p in problems):
            return stop(f"round {n}", "", _sentence(
                f"Round {n} needs your approval before it starts. Run `gatedtrain campaign approve {q}` yourself",
                "(it shows the round's plan and GPU estimate; if it refuses for the caps or the budget, close the",
                "campaign",
                f"with `gatedtrain campaign close {q}` instead), then run", f"{_again(q)} again."))
        stops = sorted({p.get("field") for p in problems if p.get("rule") == CAMPAIGN_RULE
                        and p.get("field") in CAMPAIGN_STOP_FIELDS})
        if stops:
            return stop(f"round {n}", "", _sentence(
                f"The keeper admits no further round ({', '.join(stops)}). Closing is your decision: run",
                f"`gatedtrain campaign close {q}` yourself."))
        return _tool_failed(out, f"round {n}", opened)
    return _campaign_refused(out, f"stopped after {MAX_CAMPAIGN_STEPS} steps without the campaign moving on; "
                             f"nothing more was run. Check `gatedtrain campaign status {q}`.")
