# gatedtrain-agent

Drivers for [gatedtrain](https://github.com/gatedtrain/gatedtrain) AI-native projects (`gatedtrain>=0.8,<0.9`). They
let an AI agent, or a person, run a project from the first stage to the report. The drivers themselves offer no
way to weaken a gate. Some checks here are cooperative; see "What gatedtrain guarantees" below.

There are two drivers and one skill:

- `gatedtrain-agent do <root>` walks a project's stages in pipeline order and stops, in plain words, where a person is
  needed.
- `gatedtrain-agent mcp` serves nine project tools and four campaign tools over stdio, so an MCP client such as Claude Code can create, plan, run,
  wait on, inspect and report a project.
- An operator skill (a `SKILL.md`) tells an agent how to use the tools and when to stop and ask the person.

The drivers hold no trust logic. They call gatedtrain only through its `--json` command line, read only the JSON it
prints, and never import its code. The keeper, the sealed set, the registrations, alpha and the gate stay in
gatedtrain.

It is a prototype (preview): it calls no language model itself, and it only walks the stages in order.

## How it works

```mermaid
flowchart LR
    agent["AI agent (MCP client)"] -->|MCP tools, stdio| mcp["gatedtrain-agent mcp"]
    person["Person"] -->|gatedtrain-agent do| do["do: stage walker"]
    mcp --> client["client: gatedtrain --json"]
    do --> client
    client --> cli["gatedtrain CLI"]
    cli --> project["Project: stages, jobs, records"]
    cli --> keeper["Keeper: sealed set, registrations, gate"]
    person -.->|keeper confirm, own terminal| keeper
    person -.->|types yes at a terminal, no keeper| do
```

Solid arrows are what the drivers do. The dotted arrows are the person's own steps; no tool and no command of this
package runs them for the person:

- `gatedtrain keeper confirm <root> --decision <file>` is typed by the person, on a project with a keeper.
- For a project without a keeper, the person types `yes` at the terminal prompt of `do`.

## Install

The package is **not on PyPI** (and neither is any scenario pack). Install it from this repository at a release tag,
into the environment that holds the `gatedtrain` you use. The line needs Python 3.12 or 3.13 (3.14 or later finds no
`gatedtrain` release) and `git` must be installed, because pip runs it. From nothing, in a new virtual environment:

```sh
python3.12 -m venv .venv                      # or python3.13
. .venv/bin/activate
python -m pip install "gatedtrain-agent @ git+https://github.com/gatedtrain/gatedtrain-agent@v0.2.1"
gatedtrain-agent --help                       # lists do, mcp and skill-path
python -m pip show gatedtrain-agent           # the installed version
```

This installs `gatedtrain>=0.8,<0.9` from PyPI, the MCP Python SDK (`mcp>=2.3,<3`) and `pyyaml>=6`. The command has no
`--version`; `pip show` is how to read the version. CPython 3.12 or 3.13, Linux.

- **Stock Ubuntu or Debian:** `python3.12 -m venv .venv` can fail with "ensurepip is not available". The fix needs an
  administrator once: `sudo apt install python3.12-venv`, then `rm -rf .venv` (the failed attempt left a broken one)
  and the command again. Without one, use uv: `uv venv --python 3.12 .venv`, activate it, and install with
  `uv pip install "gatedtrain-agent @ git+https://github.com/gatedtrain/gatedtrain-agent@v0.2.1"` (`uv venv` makes
  an environment without pip, so a bare `pip` there is the system's and is refused). The steps are explained in the
  [gatedtrain README](https://github.com/gatedtrain/gatedtrain#install).
- **A scenario pack** such as `gatedtrain-pack-text-task` goes into the same environment, from its own tag, with the
  line in its own README.

The drivers run `python -m gatedtrain` with their own interpreter. To use another command, set
`GATEDTRAIN_AGENT_CLI` to a JSON array of strings, the argv prefix, for example `["/opt/venv/bin/gatedtrain"]`. Any
other value is an error naming the variable.

## `do`: one command for a person

```sh
gatedtrain-agent do <root>
gatedtrain-agent do <root> --goal "..." --data data.jsonl --pipeline pipeline.yaml [--keeper <socket>] [--gpu-hours N]
```

`--scorer NAME [--scorer-param KEY=NUMBER ...] [--margin X]` sets the deciding metric of the `preregister` decision
(default: the plan's, the library's `exact_match` with margin 0). It is your choice as the person: with a terminal the
metric is printed in gatedtrain's own words and you type `yes`; with a keeper project the same decision file goes to
`gatedtrain keeper confirm`, which shows the sentence for it. `--decisions FILE` takes a JSON object `{stage: decision}`
that you write: each decision goes to that stage when it runs (a pack's `decision_schema`, such as the text-task pack's
base, method, learning rate and budget). `metric_confirmed`, `accept_inconclusive` and `rerun` are refused there, and so
is any trust stage (`intake_seal`, `preregister`, `evaluate_sealed`, `gate`, `report`).

For example, the text-task pack has no default training method, so `do` stops at `write_recipe` until you choose one.
Write the choice as a file and pass it:

```sh
echo '{"write_recipe": {"method": "sft"}}' > decisions.json
gatedtrain-agent do <root> --goal "..." --data data.jsonl --pipeline pipeline.yaml --keeper <socket> \
    --scorer normalised_match --margin 0 --decisions decisions.json
```

With `--goal`, `--data` and `--pipeline` (all three, or none) it creates the project first. Then it runs every stage
that is not done, in the order of `<root>/pipeline.yaml`, with the plan's defaults, and prints one line per stage. A
last `project report` prints the report path and the gate status.

| Exit code | Meaning |
|---|---|
| 0 | The gate passed. |
| 1 | The gate did not pass (FAIL or INCONCLUSIVE). The report is still written. |
| 2 | Usage error, for example only some of `--goal`, `--data` and `--pipeline` were given. |
| 3 | gatedtrain refused a command. gatedtrain's problems are printed. |
| 4 | A person is needed. The message says what to do. |

It stops with exit 4 in these cases:

- The data is too small for a conclusive result (`data_too_small`). Pass `--accept-inconclusive` to accept it; the
  result is then reported INCONCLUSIVE, not a PASS. Without the flag `do` never accepts.
- The deciding metric needs confirming (`confirm_metric`):
  - Without a keeper, `do` prints the plan's sentence and asks you to type exactly `yes`. It asks only at a terminal;
    piped input, CI or anything but `yes` stops with exit 4.
  - With a keeper, `do` writes the decision file `<root>/agent/decisions/<stage>.json`
    (`preregister` in the shipped packs) and tries the stage. If gatedtrain refuses
    for a missing confirmation, `do` prints the command for you to run yourself and exits 4:

    ```sh
    gatedtrain keeper confirm <root> --decision <root>/agent/decisions/<stage>.json
    ```

    Then run `gatedtrain-agent do <root>` again; stages that are done are skipped.

### `do --campaign`: a campaign's rounds

```sh
gatedtrain-agent do --campaign <root> [--goal "..." --data data.jsonl --pipeline campaign-round.yaml --keeper <socket>]
```

`<root>` is a campaign directory (campaign commands first ship with gatedtrain 0.8; the probe only checks that `campaign --help` runs, it does not compare versions; the status of 0.8 includes the keeper mode). Each step starts from `campaign status`, so a
stopped run resumes where the keeper says it is; one run takes at most 6 steps (`MAX_CAMPAIGN_STEPS`), then refuses
rather than loop. With the four options it creates the next round's project at `<root>/round<n>`, with the round
number added to the goal. A `round<n>` that is a link, a file, a directory outside the root or not a gatedtrain
project bound to a keeper is refused (exit 3) before any stage runs. It opens the round only when you approved it,
then runs that project's stages as `do` does. It never runs `campaign create`, `confirm`, `approve`, `add-regression`
or `abandon`, and it never accepts an inconclusive data size. It stops with exit 4 at every round start that needs
your approval, after every round (accepted or not: whether to go on is yours), at a `needs_user`, when the keeper
admits no further round (caps, alpha or GPU budget: closing is yours), and before confirmation. It exits 3 on a
refusal and on a `damaged` or unknown campaign state. Each exit 4 ends with the keeper mode the status showed, as one
line (`keeper mode: ...`, or `keeper mode: not shown by this gatedtrain` when the status has none); a same-user keeper means the sealed data is not protected from the person's own account, so the
guarantee is weaker. A round project made before your approval stays in the root for
the next run; the keeper takes in no data for it before the round opens.

Recorded decisions. `do --campaign` never closes a campaign: it has no close option and never calls the close tool.
You close with `gatedtrain campaign close <root>`; a later `do --campaign` on the closed campaign reads the signed
report and exits 0 when the headline is PASS, else 1. The design asks `do --campaign` to print what a round will run
and cost; the agent's tools have no round-plan view, and a tool for it would sit next to a person-only step, so
instead the stop at a round start tells you to run `gatedtrain campaign approve <root>`, which shows the round's GPU
estimate before you approve (if it refuses for the caps or the budget, the stop tells you to close instead).

## MCP server

Register the server with Claude Code (any MCP client that starts a stdio server works the same way):

```sh
claude mcp add gatedtrain -- gatedtrain-agent mcp
```

All paths must be absolute. Each tool returns JSON: gatedtrain's envelope (`ok`, `exit`, `command`, `data`,
`problems`, `warnings`), or `{"ok": false, "error": "..."}` when the arguments are wrong.

| Tool | What it does |
|---|---|
| `project_create(root, goal, data, pipeline, keeper?, gpu_hours?)` | Create a project at a new root. |
| `project_status(root)` | Status of each stage and the gate (alphabetical; the order is in `pipeline.yaml`). |
| `stage_plan(root, stage)` | What a stage will do; `needs_user` says when a person must decide first. |
| `stage_run(root, stage, decision?, wait_seconds=60)` | Start a stage in the background; wait `wait_seconds` (0-600). |
| `stage_wait(root, stage, wait_seconds=60)` | Wait for a started stage: `{"running": true}` or the finished envelope. |
| `project_report(root)` | The report; the only source of result numbers. |
| `job_list(root)` | List the project's jobs. |
| `job_logs(root, job_id, tail?)` | Logs of one job. |
| `job_cancel(root, job_id)` | Cancel one job. |
| `campaign_status(root)` | A campaign's state, rounds (one accepted bit each), caps, alpha wealth, GPU hours (used, and a `gpu` block with budget, used, driver-reported, keeper, left and the rounds whose driver hours were not reported), the keeper mode (`keeper_mode`, `modes_seen`), chain head. An allowlisted projection. |
| `campaign_round_open(root, project)` | Open the round the person approved, for a project directory; also an allowlisted projection (with `keeper_mode`). |
| `campaign_report(root)` | The closed campaign's signed report. |
| `campaign_close(root, final_model)` | Close the campaign with the final model's record file; returns the signed report. |

`campaign_status` shows the keeper mode (`keeper_mode`, `modes_seen`): a same-user keeper means the sealed data is not protected from the person's own account, so the guarantee is weaker.

The campaign tools wrap `gatedtrain campaign ...` and need a gatedtrain that has that command group (campaign commands first ship with gatedtrain 0.8; the probe only checks that `campaign --help` runs, it does not compare versions; the status of 0.8 includes the keeper mode;
this package's pin is `gatedtrain>=0.8,<0.9`, so a default install has them). With an older gatedtrain each campaign tool fails with a plain message. `root` is a campaign
directory (it holds `campaign.json`). There is no tool for `campaign create`, `confirm`, `approve`,
`add-regression` or the close waivers (`--abandon-pending`, `--skip-closing-test`): those are the person's steps.
`campaign_status` and `campaign_round_open` return an allowlisted projection (design 5.5): only the fields named in
`STATUS_SCHEMA` and `ROUND_OPEN_SCHEMA` (matched by exact key name at its path, so `used` passes only inside `gpu`; `keeper_mode` and `modes_seen` must hold `separate_user` or `same_user`, nothing else; and only the round states
planned, submitted, settled and abandoned). A result with any other key fails closed with a plain message that names
the key and returns no data; there is no score in these results only because of that list, which must be re-checked
against gatedtrain's status shape before each release. The `problems` and `warnings` of every campaign result are
passed as the keeper wrote them (a rule, a field and a fix); keeping statistics out of them is the keeper's
responsibility, and this server does not filter free text. `campaign_report` and `campaign_close` return the signed
report of the closed campaign unfiltered: it is the one place effect, interval and power appear. `final_model` must be
a readable file (its content is the keeper's business).

Checks the server makes before it calls gatedtrain:

- `root` must be an absolute path to a directory holding `project.yaml`; it is never resolved against the server's
  working directory.
- `stage` must be a valid stage name; `job_id` must not be empty or start with `-`.
- One stage runs at a time per project. A second `stage_run` is refused while one runs; a run whose process died does
  not block (the next run notices and goes on). Run records are under `<root>/agent/runs/`.
- `stage_run` refuses a decision that carries `metric_confirmed` for a project without `<root>/trust/keeper.json`.
  The server only checks that this file exists; it does not read it.

There is no tool for `keeper confirm`, `setup` or anything with sudo.

## The operator skill

The skill is a Claude Code skill: a folder with a `SKILL.md`. It tells the agent the tool order, to stop and ask the
person at every `needs_user`, never to touch `<root>/trust/`, to quote numbers only from `project_report`, and to
treat a FAIL or INCONCLUSIVE as a valid answer. Copy the folder to your skills directory:

```sh
mkdir -p ~/.claude/skills
cp -r "$(dirname "$(gatedtrain-agent skill-path)")" ~/.claude/skills/gatedtrain-operator
```

`gatedtrain-agent skill-path` prints the path of the packaged `SKILL.md`.

## What gatedtrain guarantees and what is cooperative

Guaranteed by gatedtrain, whichever driver you use, for a project with a keeper (see gatedtrain's
[AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md) guide):

- The sealed set and its labels stay with the keeper, and the criterion is registered before training.
- The keeper computes the verdict, tracks alpha per attempt and signs the report.

A project without a keeper has none of these keeper-held guarantees. gatedtrain's own docs call that mode unsealed:
the operator process can read the sealed items and rewrite the trust records, and the metric flag is the only
confirmation. Use a keeper for any result you want to rely on.

For every project:

- The drivers read only `--json` envelopes, and gatedtrain's `--json` output never carries sealed items, so no tool
  here can return sealed content.

Cooperative, that is, kept by what this package does and not enforced against a hostile agent:

- The tools offer no way to confirm the metric or run `keeper confirm`, and the skill tells an agent not to. An agent
  with a shell of its own can still run those commands as your user. For a keeper project the keeper's own
  confirmation is what the registration checks, so a missing one is refused by gatedtrain.
- For a project without a keeper, the `metric_confirmed` refusal in the MCP tools is a check in this package. A
  decision file is only a file; an agent that can run `gatedtrain` itself can pass the flag.
- `accept_inconclusive` is passed by `do` only with `--accept-inconclusive`, and the skill tells the agent to ask you
  first. An agent with a shell can pass it too. The cost is bounded: such a result is reported INCONCLUSIVE, not a
  false PASS.
- "One stage at a time" is a lock file in `<root>/agent/` that both drivers respect: the MCP server holds it for a
  background run and `do` holds it while it runs a stage in the foreground, so neither can start a stage beside the
  other. The lock also records the `gatedtrain` process `do` started, so it stays live while that process runs even
  if `do` itself is killed with SIGKILL (not in the instant between the child's start and that record). It does not
  stop someone who runs `gatedtrain` directly.
- Ctrl-C during `do` stops the running stage (the terminal's signal reaches it too, with a grace period before it is
  terminated), releases the lock and exits 130 with a one-line message.

## Changes

### Unreleased

Documentation only. The Install section gives the whole path from nothing (virtual environment, the git-tag line, the
stock Ubuntu `python3.12-venv` case, the uv route, `git` as a prerequisite, `pip show` for the version because there is
no `--version`), and `do` shows the decisions file the text-task pack needs (`method`). The package is not on PyPI.

### 0.2.1

`do` carries the person's choices to the stages; the MCP server is unchanged, and the pin stays `gatedtrain>=0.8,<0.9`.

- `do --scorer NAME [--scorer-param KEY=NUMBER] [--margin X]`: the deciding metric, part of the `preregister` decision.
  With a terminal the walker prints the chosen metric in gatedtrain's own words and the person types `yes`; for a keeper
  project the same decision file goes to `gatedtrain keeper confirm`, and the stop message names the chosen metric.
- `do --decisions FILE`: a JSON object `{stage: decision}` written by the person; each decision is passed to its stage
  (for example a pack's base, method, learning rate and budget). `metric_confirmed`, `accept_inconclusive`, `rerun` and
  every trust stage are refused there. The options are refused with `--campaign`.
- After `preregister` on a project without a keeper, the registration is compared with the confirmed metric and a
  mismatch is refused; the decision file is created fresh; flags that cannot apply are reported. The skill text says
  the metric is the person's choice.
- Used for real in the GPU end-to-end runs of the text-task scenario pack (GRPO and SFT, same-user keeper).
- Known limits: for a keeper project the comparison of the registered and the confirmed metric cannot read the signed
  registration, so it reports "could not be compared" (the keeper's AN-18 match is what protects there); `gatedtrain
  keeper confirm` shows the same plan sentence whatever the scorer parameters and margin are, so a person confirming
  through it does not see them (a framework design defect, still open); a same-user keeper does not seal anything from
  an agent running as the same user. The `GATEDTRAIN_EXT_*` variables stay as they are; their removal is scheduled for
  gatedtrain 0.9.0 and is not part of this release.

### 0.2.0

Campaign tools, for gatedtrain 0.8. The pin changes: the package now needs `gatedtrain>=0.8,<0.9` (0.1.x pinned
gatedtrain 0.5), so it no longer installs next to gatedtrain 0.5 to 0.7; upgrade the keeper and the clients
together (a 0.7.x client does not know a 0.8 keeper's guarantee text).

- Four MCP tools: `campaign_status`, `campaign_round_open`, `campaign_close` and `campaign_report` (see "Campaigns"
  above). There is no tool to create, confirm or approve a campaign, or to abandon a round or waive the closing test:
  those are the person's steps.
- `campaign_status` and `campaign_round_open` return an allowlisted projection of the CLI's JSON (exact keys, checked
  by path); a field outside the allowlist, or a value of the wrong shape, is refused with a message that names the
  field slot and never echoes the value. The result of the campaign's own checks is read, never a score.
- `do --campaign ROOT` walks a campaign (status, then the next step) and stops at every step that belongs to the person
  (approval, confirmation, close); it states the keeper mode on every stop that waits for the person.
- The operator skill describes the campaign rules and matches gatedtrain 0.8 (and the VLM pack 0.3.1 and 0.3.2 facts it
  already carried, which still pin gatedtrain below 0.8).
- CI tests against gatedtrain v0.8.0. The end-to-end tests of the earlier tools need a gatedtrain checkout and are
  skipped without `GATEDTRAIN_SRC`; the campaign tools and the walker are covered by tests with a fake `gatedtrain`
  (their input shapes were checked against output captured from a private same-user gatedtrain 0.8 keeper). No campaign
  has been run through these tools against a separate-user keeper.

### 0.1.1

Fixes five run-lock edge cases:

- Taking over a stale run lock is serialised with a `flock` guard, so two starters can no longer both win.
- `stage_run` kills and reaps its child when a write after the child's start fails.
- `do` records its `gatedtrain` child in the lock, so a SIGKILLed `do` still reads as running while the child runs.
- Ctrl-C during a foreground `do` stops the stage, releases the lock and exits 130 with a one-line message.
- A timed-out call no longer waits for grandchildren that hold its pipes.

Known residual gap, unchanged: if `do` is SIGKILLed in the instant between starting its `gatedtrain` child and
recording that child in the lock, the lock does not cover the child and a second driver can start a stage beside it.

### 0.1.0

First release: the `do` command, the MCP server and the operator skill.

## Tests

CPU only. The end-to-end tests need a checkout of gatedtrain at the v0.8.0 tag (they use its test harness and
synthetic pipeline, which are not in the wheel); without `GATEDTRAIN_SRC` they are skipped and say so.

```sh
pip install -e . "gatedtrain==0.8.0"
GATEDTRAIN_SRC=/path/to/gatedtrain python -m unittest discover -s tests -t tests -v
```

## License

Apache License, Version 2.0 (`LICENSE`). See `NOTICE` for the copyright notice.
