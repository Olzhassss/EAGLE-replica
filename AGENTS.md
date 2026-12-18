# Repository guidance

## Structure and runtimes

- Work from the repository root. `EAGLE/__main__.py` dispatches `python -m EAGLE`.
- `EAGLE/src/` owns preparation, models, training, experiments, communication,
  measurement, and evaluation. Use absolute imports under `EAGLE.src`.
- `osken/` is the OpenFlow service on os-ken 5. It shares the root uv environment
  (`pyproject.toml`, `uv.lock`, Python 3.14 via `mise.toml`, 3.13 fallback) with
  EAGLE. Import the library as `os_ken.*` and local modules as `osken.*`.
  os-ken 5 has no WSGI app or `osken-manager`: `osken/run.py` configures
  `os_ken.cfg.CONF` and calls `AppManager.run_apps`, and `osken/api.py` is a
  standard-library HTTP server. Its hub uses native threads that cannot be killed:
  guard shared controller state with the app's lock and end loops with events.
- `mininet/` is the emulation service for Linux system Python 3.13+ with apt Mininet.
  Keep it out of the uv environment and dependent only on the standard library.
  Keep the directory name `mininet/`; its `__init__.py` extends the package path
  to include the system library.
- Components share JSON and HTTP/Unix socket protocols. Do not import EAGLE
  modules into the controller or Mininet processes.
- `network_schema.py` is the shared, dependency-free network/action contract that
  all three processes use to validate the same data.
- `settings/` contains runtime presets; `EAGLE/src/config.py` contains preparation
  constants; `EAGLE/src/paths.py` resolves repository inputs and outputs.

## Development and verification

```sh
uv sync --locked
.venv/bin/python -m EAGLE --help
make test
make requirements  # after dependency changes; never hand-edit requirements.txt
```

The Makefile accepts `PYTHON` (venv) and `SYSTEM_PYTHON` (Mininet) overrides.
Manage dependencies with `uv add`/`uv remove`; one ruff configuration covers EAGLE
and `osken/`, and `mininet/pyproject.toml` holds the Mininet runner's own.

Tests live in `EAGLE/tests`, `osken/tests`, and `mininet/tests`.
They use fixtures/mocks and a local Unix socket, without live controllers or
root. Run the affected suites, and exercise CLI help when changing entry points.
Validate notebook code cells without running experiments as part of routine
checks. Full emulation requires Linux, root, external captures, and running
services; unit tests do not establish live network correctness.

## Implementation contracts

- Prefer direct functions and small domain modules. Add shared helpers for real
  duplication; avoid compatibility shims, generic registries, and unused hooks.
- Preserve controller slot order across embeddings, actions, rewards, agent
  state, and checkpoints, including controller failover.
- Support-switch counts are configurable, including different counts per domain
  and zero. Each controller has an ordered `support_switches` list; bit i of its
  integer action enables list element i. Actors have 2**count outputs. Preserve
  list order, validate mask ranges, and count set bits in switch evaluations.
- Network manifests use schema version 2; traffic datasets retain version 1. Dataset host identities
  must be explicit and agree with the selected network. Include capture contents
  in dataset fingerprints; preserve network fingerprint checks across services.
- All-on resets, baselines, calibration, topology changes, routing, and interactive
  display must handle every configured support switch. Select supports so all
  disable combinations stay connected, and never attach hosts to supports.
- Store support counts in checkpoints and learner state. Reject incompatible
  target layouts before loading weights; shared reward estimators encode joint
  actions as per-switch bits, so peer estimator dimensions stay consistent.
- Collect telemetry only from fresh, synchronized windows after acknowledged
  actions. Keep action revisions and ownership checks intact.
- Policy training freezes the reward estimator after pretraining. Keep time-limit
  truncation distinct from termination for bootstrapping, and retain optimizer
  and action-RNG state in resumable checkpoints.
- Calibration bounds come from source training and travel with the checkpoint.
  Do not recalibrate them on evaluation datasets or target topologies.
- Measure flow completion from delivered payloads; account for retransmissions
  and retain null completion times for incomplete flows. Keep modeled power
  distinct from physical energy measurements.
- Keep trial cleanup, worker shutdown, atomic checkpoint writes, and output-name
  collision checks when simplifying execution paths.

## Artifacts and documentation

Generated datasets, networks, models, evaluation runs, captures, sockets, and
virtual environments are local artifacts. Preserve existing user artifacts
during code cleanup. Keep generated notebook outputs out of committed changes.
Update the affected component README when commands or responsibilities change;
keep the root README focused on the codebase and workflow overview.
