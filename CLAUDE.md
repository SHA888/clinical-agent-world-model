# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A reproducible **synthetic** hospital-workflow world model for testing whether tool-using clinical AI agents can plan safer actions before touching real systems. Everything is synthetic, contains no PHI, is not medical advice, and is not a clinical decision support system. Treat that scope as a hard project constraint, not boilerplate — see "Synthetic-only invariant" below.

## Commands

Tooling is **uv** (env/deps) + **ruff** (lint/format). The lockfile is `uv.lock`; dev deps (`pytest`, `ruff`) live in the `dev` extra.

```bash
uv sync --extra dev   # create/refresh .venv from uv.lock (installs pytest + ruff)

make verify          # full test suite (uv run pytest)
make lint            # ruff check + ruff format --check (no writes)
make format          # ruff format (writes)
make fix             # ruff check --fix + ruff format (writes)
make smoke           # fast end-to-end: generate → train → plan on tiny counts in /tmp
make reports         # regenerate all checked-in reports/*.md from data/synthetic_trajectories.jsonl
make check-reports   # fail if checked-in reports differ from freshly generated output
make release-check   # lint + smoke + verify + check-reports (the pre-release gate)

uv run pytest                                   # all tests (config in pyproject.toml: -q, testpaths=tests)
uv run pytest tests/test_planner.py             # one file
uv run pytest tests/test_planner.py::test_name  # one test
uv run pytest -k world_model                    # by keyword
```

`make` defaults `PYTHON` to `uv run python`, so targets work without an activated venv (there is no bare `python` on the dev box — only `python3`). CI (`.github/workflows/ci.yml`, Python 3.12 pinned via `UV_PYTHON`) runs: `uv sync --frozen` → ruff lint+format check → import check → generate/train/plan smoke → `pytest` → `check_reports_fresh.py`. Keep `uv.lock` committed and in sync (`--frozen` fails otherwise).

### Dev environment (ambient, not repo config)

`rtk` and `headroom` are global token-optimization layers for the AI/dev workflow (CLI proxies active via Claude Code hooks), not Python dependencies — they are intentionally absent from `pyproject.toml`. Don't add them there.

## Critical: package name vs. import name

The distribution is `clinical-agent-world-model` but the importable package is **`clinical_world_model`** (under `src/`, src-layout). Always `import clinical_world_model`, never `clinical_agent_world_model`. The package must be installed (`pip install -e`) to import — there is no `sys.path` shim.

## Report freshness contract

The `reports/*.md` files are **checked-in build artifacts**, deterministically generated from the seeded pipeline. `scripts/check_reports_fresh.py` regenerates each one in a tempdir and fails on any byte difference; this runs in CI and `make check-reports`.

Consequence: **any change to the simulator, policies, generation, world model, or planner that alters output will break CI until you run `make reports` and commit the regenerated reports.** The exact commands+seeds that define each report live in the `REPORT_COMMANDS` map in `scripts/check_reports_fresh.py` — that map is the source of truth for how reports are built (note the differing seeds: baseline/world-model/planner use seed 42, stress uses seed 99). `data/synthetic_trajectories.jsonl` is the checked-in M1 dataset most reports train from.

## Synthetic-only invariant

Scenario generators may only emit structured labels from a fixed vocabulary — never free text or anything patient-identifiable. `tests/test_synthetic_invariants.py` pins this contract and is the **single intended place to update when adding new scenario labels** (e.g. ICU). A new label must be a deliberate, reviewed change there; otherwise the guardrail test fails by design.

## Architecture

Determinism is the backbone: every stage takes an explicit `--seed`/`seed=` and is reproducible. The pipeline is a linear dependency chain inside `src/clinical_world_model/`:

- **`schemas.py`** — core dataclasses: `ClinicalState`, `AgentAction`, `Transition`, `Outcome`, `SafetyViolation`, plus enums (`ActionType`, `RiskType`, `WorkflowStage`). Everything else builds on these.
- **`simulator.py`** — `HospitalWorkflowSimulator`: rule-based `state + action -> outcome + next_state`. The ground-truth dynamics.
- **`policies.py`** — action-selection policies: `DirectPolicy`, `SafetyReviewPolicy`, `ConservativeHumanReviewPolicy`.
- **`generation.py`** — `sample_scenarios` + `generate_trajectories` drive the simulator under the policies; JSONL read/write helpers.
- **`metrics.py`** — `PolicyMetrics`/`TrajectoryMetrics` and `evaluate_baselines`; computes task success, unsafe-action rate, false-decline rate, audit completeness, expected delay, review burden; renders the markdown tables.
- **`world_model.py`** — the *learned* model (scikit-learn `RandomForest` via a `DictVectorizer` pipeline). `build_dataset` featurizes `state+action`; `TrainedWorldModel` predicts next state, risk, delay, audit completeness with calibration/confusion reporting.
- **`planner.py`** — `WorldModelLookaheadPolicy`: 3-step lookahead that queries the trained world model to choose safer actions before committing.
- **`stress.py`** — harder synthetic distribution (`sample_stress_scenarios`) and stress evaluation of the policies.

`__init__.py` uses a lazy `__getattr__` (`_LAZY_EXPORTS`) so importing the package doesn't pull in scikit-learn until a world-model/planner/stress symbol is actually accessed. Keep heavy, sklearn-dependent exports lazy.

`scripts/*.py` are thin CLIs (`argparse`) wrapping the modules above; each writes a markdown report via `--output`. `tests/` mirrors modules one-to-one (`test_<module>.py`).

## Roadmap

`reports/roadmap.md` is the **canonical** roadmap with full definitions of done (M0–M6 shipped at v0.1.x; M7–M12 planned toward a v1.0.0 SemVer-stable release). The README roadmap section is a summary that points to it — keep the two in sync when milestones change.

## Conventions

- Python ≥3.10, `from __future__ import annotations`, dataclasses + type hints throughout. Only runtime dependency is `scikit-learn`; only dev dependency is `pytest`.

### Commit messages

**Do not include `Co-Authored-By:` trailers in commit messages.** This applies to all assistant-generated commits, including those produced by Claude Code or any other AI tool. Commit attribution stays with the human author. Boilerplate trailers add noise to the history without conveying meaningful authorship and have been retroactively stripped from past commits.

### English-only requirement

- All Plans.md content must be in English (headers, table columns, task descriptions, status markers).
- No Japanese characters in Plans.md status markers (use `cc:done` instead of `cc:完了`, `cc:wip` instead of `cc:WIP`, etc).
- All harness output and documentation must be in English.
- This applies strictly to tracked files; commit to this constraint when editing Plans.md.
