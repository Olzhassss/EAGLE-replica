# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## What this is

Replica of EAGLE (Monaco et al., IEEE TNSM 2026): decentralized multi-agent RL that decides, per SDN controller domain, which "support switches" are on. Three processes cooperate over JSON, HTTP and Unix sockets; they never import each other (only the dependency-free `network_schema.py` is shared).

| Component | Runtime | Role |
| --- | --- | --- |
| `EAGLE/` | root uv env (`.venv`, Python 3.14 via `mise.toml`, 3.13 fallback) | Data/network preparation, training, inference, evaluation (`python -m EAGLE <cmd>`) |
| `osken/` | same uv env, os-ken 5 | Supervisor + one os-ken process per controller; HTTP API, routing, telemetry |
| `mininet/` | system Python 3.13+, apt Mininet, root | Builds the emulated network, runs traffic via a Unix-socket control server |

`mininet/` shadows the upstream package name on purpose (`__init__.py` extends `__path__` to the system library). `osken/` does not shadow `os_ken`.

## Commands (from repo root)

```sh
uv sync --locked
make eagle ARGS='train --help'   # = .venv/bin/python -m EAGLE ...
make test                        # EAGLE/tests + osken/tests in .venv, mininet/tests on system python3
make requirements                # regenerate requirements.txt from uv.lock (uv add/remove manage deps)

# One test file / one test (tests dirs have no __init__.py, so use discover)
.venv/bin/python -m unittest discover -s EAGLE/tests -p test_switches.py
.venv/bin/python -m unittest discover -s EAGLE/tests -p test_switches.py -k test_trial_honors_steps
```

`PYTHON` / `SYSTEM_PYTHON` override the Makefile interpreters. Root `pyproject.toml` holds the ruff config for EAGLE and `osken/`; `mininet/pyproject.toml` has its own. Ruff is not a declared dependency.

Live experiment order: `make controllers ARGS='--network networks/v0.json'`, then `make network ARGS='--network networks/v0.json --cli'` (sudo), then `python -m EAGLE train|interactive|eval-* ...`. Restart both services after any network JSON change. Unit tests need none of this.

## Architecture

- **Dispatch**: `EAGLE/src/main.py` maps subcommands to modules lazily (`COMMANDS` dict); each module exposes `main()` with its own argparse. New commands are registered there.
- **Step loop**: `training/train.py` and `evaluation/*` → `experiments/runtime.make_environment` → `experiments/environment.JointEnvironment` (`MultiDiscrete(network.action_sizes)`, reward vector in slot order). A step sends masks via `communication/controller_client.py` (`PUT /model/actions`, acknowledged by action revision), then polls `GET /network/stats` until every slot reports a fresh window after that revision. Traffic start/stop/reset goes to Mininet, and controller restore to the os-ken supervisor, via `communication/socket_commander.py` (socket addresses discovered from `mininet/.socket` and `osken/.socket`).
- **Learning**: `model/` (actor-critic, Feather observation encoder, reward, consensus, learner, checkpoints); `training/agent_pool.py` runs one learner process per controller slot (`--workers local` for in-process); `training/stages.py` defines reward-estimator pretraining followed by policy stages.
- **Network JSON (schema v2)** is the cross-component contract: produced by `EAGLE/src/network_preparation/`, validated by `network_schema.py`, loaded by `EAGLE/src/network.py`, `osken/network.py` and `mininet/network.py`. Its fingerprint is checked across services (`?network=SHA256` on actions).
- **Configuration layers**: preparation constants in `EAGLE/src/config.py`; runtime presets in `settings/*.json`, merged over `default.json` by `EAGLE/src/settings.load_settings` (`--settings PATH`); polling intervals and support-switch lists live in the network JSON; repository paths in `EAGLE/src/paths.py`.
- **Controllers** (`osken/`): os-ken 5 has no WSGI or manager CLI, so `osken/run.py` sets `os_ken.cfg.CONF` and calls `AppManager.run_apps`, and `osken/api.py` is a stdlib HTTP server. Handlers, the reconciliation loop and HTTP requests run on native threads: hold `EagleController.lock` for shared state and stop loops through `stopping`.
- `summary.ipynb` holds the end-to-end V0–V4 recipes; validate its cells, don't run experiments or commit outputs.
