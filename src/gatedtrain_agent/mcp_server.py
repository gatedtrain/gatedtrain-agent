"""MCP server: nine project tools and four campaign tools that drive gatedtrain through its --json CLI.

The server holds no trust logic. It refuses relative or missing roots, refuses a metric confirmation for a project
without a keeper (that confirmation is the person's), and allows one running stage per project.

The campaign tools are read-only views plus the two steps an agent may take (open an approved round, close the
campaign with its final model). Creating a campaign, confirming it, approving a round, adding a regression set and the
close waivers are the person's steps and have no tool.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from gatedtrain_agent import runs
from gatedtrain_agent.client import Client, Envelope

TOOL_NAMES = (
    "project_create", "project_status", "stage_plan", "stage_run", "stage_wait",
    "project_report", "job_list", "job_logs", "job_cancel",
)
# Tool names of the campaign commands. A person-only step (create, confirm, approve, add-regression and the close
# waivers) must never appear here; a test pins this tuple.
CAMPAIGN_TOOL_NAMES = ("campaign_status", "campaign_round_open", "campaign_report", "campaign_close")
MAX_WAIT_SECONDS = 600
# Spec 5.5, "what the agent may see per round": the agent sees only these result fields, matched by key name AND path
# (a nested schema: `used` is allowed inside `gpu` only), so a new, renamed or
# case-variant key (Effect, p-value, ci_low, verdict) or a known key in the wrong place is refused until a person
# reviews it and adds it here. campaign_status: the state, round numbers, each round's shown state and its one accepted
# bit, the chain head's file names and hashes, the caps, the alpha wealth of S and C, `r_can_fund` (a boolean or null;
# the regression sets' own wealth is not shown), the GPU hours used (driver-reported plus the keeper's own) and the
# `gpu` block (budget, used, driver_reported, keeper, left, and `driver_not_reported`, the round numbers whose driver
# hours never reached the keeper; null for a damaged campaign), and the keeper mode (AN-27): `keeper_mode` and
# `modes_seen` (mode names only, no first_utc; the signed report has those). GPU hours and the mode are the keeper's own
# accounting and observation, not derived from sealed results, so they leak no score and may be shown.
# campaign_round_open: the round number, the start files ([name, sha256] pairs), the signed open record's hash and `keeper_mode`.
# A mode value is data the agent reads, so it must be one of KEEPER_MODES; anything else fails the call.
# Re-check both schemas against the keeper's status and round-open shape in gatedtrain before each release.
KEEPER_MODES = frozenset({"separate_user", "same_user"})   # gatedtrain keeper/modes.py MODES


# Leaf kinds of the schema below. A dict slot is an object (null is allowed only where noted), `_Items` a list of
# objects, any other value a leaf whose type is checked (never only its key).
_STR, _INT, _NUM, _BOOL, _OPT_BOOL = "str", "int", "number", "bool", "bool or null"
# keeper/state.py `_start_files`: sorted [name, sha256] pairs, the chain head's form
_PAIRS = "[name, sha256] pairs"
_INTS = "list of integers"
_ROUND_STATE, _CAMPAIGN_STATE = "round state", "campaign state"
_MODE, _MODES = "keeper mode", "list of keeper modes"
# The keeper's CAMPAIGN_STATES (keeper/state.py) and the modes (keeper/modes.py MODES).
CAMPAIGN_STATES = frozenset({"awaiting_confirmation", "open", "closing", "closed", "damaged"})


class _Items:
    """A schema slot that must be a list of objects, each checked against `schema`."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema


# `gpu` is null for a damaged campaign (cmd_campaign_status) and `r_can_fund` is null when the guard was waived
# (campaign_status); no other slot may be null.
STATUS_SCHEMA: dict[str, Any] = {
    "state": _CAMPAIGN_STATE, "chain_head": _PAIRS,
    "rounds": _Items({"n": _INT, "state": _ROUND_STATE, "accepted": _BOOL}),
    "caps": {"max_rounds": _INT, "max_consecutive_fails": _INT},
    "wealth": {"s": _NUM, "c": _NUM, "r_can_fund": _OPT_BOOL},
    "gpu_hours_used": _NUM,
    "gpu": {"budget": _NUM, "used": _NUM, "driver_reported": _NUM, "keeper": _NUM, "left": _NUM,
            "driver_not_reported": _INTS},
    "keeper_mode": _MODE, "modes_seen": _MODES,
}
NULLABLE_OBJECTS = frozenset({"gpu"})
ROUND_OPEN_SCHEMA: dict[str, Any] = {
    "round": _INT, "start_files": _PAIRS, "envelope_sha256": _STR, "keeper_mode": _MODE,
}
# A result nested deeper than this is refused (a fixed marker), so a hostile shape cannot exhaust the stack.
MAX_RESULT_DEPTH = 8
MAX_REPORTED = 5          # refusal messages name this many entries, then a count


def _names(schema: dict[str, Any]) -> frozenset[str]:
    found = set(schema)
    for sub in schema.values():
        if isinstance(sub, _Items):
            sub = sub.schema
        if isinstance(sub, dict):
            found |= _names(sub)
    return frozenset(found)


# Every key name that may appear somewhere (the union of the paths above), for reading and tests.
STATUS_RESULT_KEYS = _names(STATUS_SCHEMA)
ROUND_OPEN_RESULT_KEYS = _names(ROUND_OPEN_SCHEMA)
TOO_DEEP = "(nesting too deep)"
# The only round states the keeper shows the agent (SHOWN_ROUND_STATES in gatedtrain): never FAIL vs INCONCLUSIVE.
SHOWN_ROUND_STATES = frozenset({"planned", "submitted", "settled", "abandoned"})
# Campaign commands first ship with gatedtrain 0.8 (the keeper's CAMPAIGN_KEEPER_VERSION); the status of 0.8
# includes the keeper mode. The constant is only named in the error message: the probe checks that `campaign --help` runs, it does
# not compare versions. The package's gatedtrain pin is the owner's.
CAMPAIGN_MIN_VERSION = "0.8"
# `campaign --help` only prints usage, so a generous 60 s covers a slow first import of gatedtrain on a cold disk
# and still bounds a hung process.
CAMPAIGN_PROBE_SECONDS = 60


def _error(message: str) -> dict[str, Any]:
    return {"ok": False, "error": message}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _leaf_ok(kind: str, v: Any) -> bool:
    if kind == _STR:
        return isinstance(v, str)
    if kind == _INT:
        return _int(v)
    if kind == _NUM:
        return _num(v)
    if kind == _BOOL:
        return isinstance(v, bool)
    if kind == _OPT_BOOL:
        return v is None or isinstance(v, bool)
    if kind == _INTS:
        return isinstance(v, list) and all(_int(x) for x in v)
    if kind == _PAIRS:
        return isinstance(v, list) and all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in v)
    if kind == _ROUND_STATE:
        return isinstance(v, str) and v in SHOWN_ROUND_STATES
    if kind == _CAMPAIGN_STATE:
        return isinstance(v, str) and v in CAMPAIGN_STATES
    if kind == _MODE:
        return isinstance(v, str) and v in KEEPER_MODES
    if kind == _MODES:
        return isinstance(v, list) and all(isinstance(m, str) and m in KEEPER_MODES for m in v)
    return False


UNKNOWN_KEY = "(an unknown key)"


def _outside_allowlist(value: Any, schema: dict[str, Any]) -> list[str]:
    """Sorted entries the schema does not allow at that path: one `UNKNOWN_KEY` per key it does not know (the key's
    own text is never reported: a buggy keeper could put data in a key), and fixed markers that name only keys the
    schema knows (a container or leaf of the wrong type, a state or mode that is not allowed, nesting too deep).
    Never a value."""
    found: list[str] = []
    _check(value, schema, found, where="the result")
    return sorted(found)


def _all_keys(value: Any, found: list[str], depth: int = 0) -> None:
    """A slot that holds no object: every key inside one is outside the schema."""
    if depth > MAX_RESULT_DEPTH:
        found.append(TOO_DEEP)
    elif isinstance(value, dict):
        for item in value.values():
            found.append(UNKNOWN_KEY)
            _all_keys(item, found, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _all_keys(item, found, depth + 1)


def _check(value: Any, schema: dict[str, Any], found: list[str], depth: int = 0, where: str = "") -> None:
    """Check an object against `schema`: its keys, the type of every slot and the values that are data. `where` is the
    schema-known name of the slot, for the message."""
    if depth > MAX_RESULT_DEPTH:
        found.append(TOO_DEEP)
        return
    if not isinstance(value, dict):
        found.append(f"{where} (an object was expected)")
        return
    for key, item in value.items():
        sub = schema.get(key, False)
        if sub is False:
            found.append(UNKNOWN_KEY)
            _all_keys(item, found, depth + 1)
        elif isinstance(sub, str):
            if not _leaf_ok(sub, item):
                found.append(f"{key} (not a valid {sub})")
                _all_keys(item, found, depth + 1)
        elif isinstance(sub, _Items):
            if not isinstance(item, list):
                found.append(f"{key} (a list was expected)")
                continue
            for entry in item:
                _check(entry, sub.schema, found, depth + 1, where=f"{key}[]")
        elif item is None and key in NULLABLE_OBJECTS:
            continue
        else:
            _check(item, sub, found, depth + 1, where=key)


def _envelope(env: Envelope) -> dict[str, Any]:
    return {"ok": env.ok, "exit": env.exit_code, "command": env.command, "data": env.data,
            "problems": env.problems, "warnings": env.warnings}


class Tools:
    """The tool implementations; every method returns a JSON-serialisable dict and never raises on bad input."""

    def __init__(self, client: Client | None = None):
        self.client = client if client is not None else Client()
        self._has_campaign = False
        self.probe_seconds = CAMPAIGN_PROBE_SECONDS

    @staticmethod
    def _clamp(seconds: float) -> float:
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(float(MAX_WAIT_SECONDS), value))

    @staticmethod
    def _abs(label: str, value: Any) -> str | None:
        """An error message when `value` is not an absolute path string, else None."""
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            return f"{label} must be an absolute path; got {value!r}"
        return None

    def _root(self, root: Any) -> tuple[Path | None, dict | None]:
        message = self._abs("root", root)
        if message:
            return None, _error(message)
        path = Path(root)
        if not path.is_dir():
            return None, _error(f"root {root} does not exist (use project_create to make a project)")
        if not (path / "project.yaml").is_file():
            return None, _error(f"root {root} is not a gatedtrain project (no project.yaml)")
        return path, None

    @staticmethod
    def _stage(stage: Any) -> str | None:
        try:
            runs._check_stage(stage)
        except ValueError as exc:
            return str(exc)
        return None

    @staticmethod
    def _job(job_id: Any) -> str | None:
        if not isinstance(job_id, str) or not job_id or job_id.startswith("-"):
            return f"invalid job_id {job_id!r}: it must be non-empty and not start with '-'"
        return None

    def _call(self, root: Any, command: list[str], *rest: str) -> dict[str, Any]:
        path, err = self._root(root)
        if err:
            return err
        return _envelope(self.client.call([*command, str(path), *rest]))

    def project_create(self, root: str, goal: str, data: str, pipeline: str, keeper: str | None = None,
                       gpu_hours: float | None = None) -> dict[str, Any]:
        """Create a gatedtrain project at an absolute, not yet existing root from a goal, a data file and a pipeline."""
        for label, value in (("root", root), ("data", data), ("pipeline", pipeline)):
            message = self._abs(label, value)
            if message:
                return _error(message)
        if keeper is not None:
            message = self._abs("keeper", keeper)
            if message:
                return _error(message)
        args = ["project", "create", root, "--goal", goal, "--data", data, "--pipeline", pipeline]
        if keeper is not None:
            args += ["--keeper", keeper]
        if gpu_hours is not None:
            args += ["--gpu-hours", str(gpu_hours)]
        return _envelope(self.client.call(args))

    def project_status(self, root: str) -> dict[str, Any]:
        """Status of every stage and the gate. Stages are listed alphabetically; the order is in pipeline.yaml."""
        return self._call(root, ["project", "status"])

    def stage_plan(self, root: str, stage: str) -> dict[str, Any]:
        """The plan of one stage: what it will do, and `needs_user` when a person must decide first."""
        message = self._stage(stage)
        if message:
            return _error(message)
        return self._call(root, ["project", "plan"], stage)

    def project_report(self, root: str) -> dict[str, Any]:
        """The report of a finished project; the only source for result numbers."""
        return self._call(root, ["project", "report"])

    def job_list(self, root: str) -> dict[str, Any]:
        """List the project's jobs."""
        return self._call(root, ["project", "job", "list"])

    def job_logs(self, root: str, job_id: str, tail: int | None = None) -> dict[str, Any]:
        """Logs of one job, optionally only the last `tail` lines."""
        message = self._job(job_id)
        if message:
            return _error(message)
        extra = ["--tail", str(int(tail))] if tail is not None else []
        return self._call(root, ["project", "job", "logs"], job_id, *extra)

    def job_cancel(self, root: str, job_id: str) -> dict[str, Any]:
        """Cancel one job."""
        message = self._job(job_id)
        if message:
            return _error(message)
        return self._call(root, ["project", "job", "cancel"], job_id)

    def _campaign_ready(self) -> dict | None:
        """An error when the installed gatedtrain has no `campaign` commands, else None (a positive answer is kept)."""
        if self._has_campaign:
            return None
        try:
            done = subprocess.run(self.client.argv(["campaign", "--help"]), stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=self.probe_seconds, check=False)
            ok = done.returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if not ok:
            return _error(f"the installed gatedtrain has no `campaign` commands (campaign commands "
                          f"first ship with gatedtrain {CAMPAIGN_MIN_VERSION}; the probe only checks that `campaign "
                          "--help` runs, it does not compare versions); ask the person to upgrade gatedtrain")
        self._has_campaign = True
        return None

    def _campaign_root(self, root: Any) -> tuple[Path | None, dict | None]:
        message = self._abs("root", root)
        if message:
            return None, _error(message)
        path = Path(root)
        if not path.is_dir():
            return None, _error(f"root {root} does not exist (a person creates a campaign with `gatedtrain campaign "
                                "create`)")
        if not (path / "campaign.json").is_file():
            return None, _error(f"root {root} is not a gatedtrain campaign (no campaign.json)")
        return path, None

    def _campaign_call(self, root: Any, command: list[str], *rest: str, allowed: dict[str, Any] | None = None,
                       ) -> dict[str, Any]:
        """Run one campaign command. With `allowed` (a schema), the result's data may hold only the keys it names at their
        paths; any other key fails the call closed. `problems` and `warnings` are passed as the keeper wrote them: the keeper
        puts a rule, a field and a fix there, never a statistic, and that is the keeper's responsibility (gatedtrain
        tests assert it); this server does not filter free text."""
        path, err = self._campaign_root(root)
        if err:
            return err
        err = self._campaign_ready()
        if err:
            return err
        out = _envelope(self.client.call(["campaign", *command, str(path), *rest]))
        if allowed is not None:
            found = _outside_allowlist(out["data"], allowed)
            if found:
                unknown = found.count(UNKNOWN_KEY)
                markers = sorted(set(found) - {UNKNOWN_KEY})
                names = ", ".join(markers[:MAX_REPORTED]) + (
                    f", ... ({len(markers)} in all)" if len(markers) > MAX_REPORTED else "")
                names = "; ".join(x for x in (names, f"{unknown} unknown key(s)" if unknown else "") if x)
                return _error(f"refused: the result carried field(s) [{names}] that are not on the list of what an agent "
                              "may see (design 5.5); nothing was returned (report this as a bug)")
        return out

    def campaign_status(self, root: str) -> dict[str, Any]:
        """The campaign's state, rounds (one accepted bit each), caps, alpha wealth, GPU hours and chain head.

        The result is an allowlisted projection (STATUS_SCHEMA, design 5.5): a key outside the schema at its path
        fails the call, so a score, effect or interval cannot reach the agent through this tool."""
        return self._campaign_call(root, ["status"], allowed=STATUS_SCHEMA)

    def campaign_round_open(self, root: str, project: str) -> dict[str, Any]:
        """Open the round the person approved, for a project directory bound to the campaign's keeper.

        The result is an allowlisted projection (ROUND_OPEN_SCHEMA); any other key fails the call."""
        message = self._abs("project", project)
        if message:
            return _error(message)
        if not Path(project).is_dir():
            return _error(f"project {project} does not exist")
        return self._campaign_call(root, ["round-open"], "--project", project, allowed=ROUND_OPEN_SCHEMA)

    def campaign_report(self, root: str) -> dict[str, Any]:
        """The closed campaign's signed report, passed through unfiltered: by design 5.5 the report of a closed
        campaign is the one place effect, interval and power appear (the sealed sets are closed by then)."""
        return self._campaign_call(root, ["report"])

    def campaign_close(self, root: str, final_model: str) -> dict[str, Any]:
        """Close the campaign and return its signed report; `final_model` is the absolute path of the final model's
        record (a JSON file; its content is the keeper's business). The signed report comes back unfiltered (design 5.5).
        The person's waivers (abandon a pending round, skip the closing test) have no tool."""
        if not isinstance(final_model, str) or not final_model:
            return _error("final_model is required: the absolute path of the final model's record")
        message = self._abs("final_model", final_model)
        if message:
            return _error(message)
        if not Path(final_model).is_file() or not os.access(final_model, os.R_OK):
            return _error(f"final_model {final_model} is not a readable file")
        return self._campaign_call(root, ["close"], "--final", final_model)

    def stage_run(self, root: str, stage: str, decision: dict | None = None,
                  wait_seconds: float = 60) -> dict[str, Any]:
        """Start a stage in the background and wait up to wait_seconds (0 to 600).

        Returns {"running": true, ...} when it is still running (call stage_wait), else the finished envelope.
        """
        path, err = self._root(root)
        if err:
            return err
        if decision is not None:
            if not isinstance(decision, dict):
                return _error("decision must be a JSON object")
            if "metric_confirmed" in decision and not (path / "trust" / "keeper.json").is_file():
                return _error("metric confirmation without a keeper is the person's: run `gatedtrain-agent do` "
                              "at a terminal")
        try:
            runs.start(self.client, path, stage, decision)
        except runs.RunBusy as exc:
            return _error(f"busy: {exc}")
        except ValueError as exc:
            return _error(str(exc))
        except OSError as exc:
            return _error(f"cannot start stage: {exc}")
        return self._waited(path, stage, wait_seconds)

    def stage_wait(self, root: str, stage: str, wait_seconds: float = 60) -> dict[str, Any]:
        """Wait up to wait_seconds (0 to 600) for a started stage; {"running": true} if it is still going.

        A stage run in the foreground by `gatedtrain-agent do` also reads as running; once it ends there is no
        background result to return, and the error says to read project_status instead."""
        path, err = self._root(root)
        if err:
            return err
        return self._waited(path, stage, wait_seconds)

    def _waited(self, path: Path, stage: str, wait_seconds: float) -> dict[str, Any]:
        try:
            result = runs.wait(self.client, path, stage, self._clamp(wait_seconds))
        except (FileNotFoundError, ValueError) as exc:
            return _error(str(exc))
        if result["running"]:
            return {"ok": True, "running": True, "stage": result["stage"], "pid": result["pid"]}
        return {"running": False, **_envelope(result["envelope"])}


def build_server(client: Client | None = None) -> MCPServer:
    tools = Tools(client)
    server = MCPServer("gatedtrain")
    for name in (*TOOL_NAMES, *CAMPAIGN_TOOL_NAMES):
        server.add_tool(getattr(tools, name), name=name)
    return server


def serve() -> None:
    build_server().run("stdio")
