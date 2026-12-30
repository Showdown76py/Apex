# Contributing to Apex

You can work on steering, replay, the dashboard and most tests without
BeamNG.tech, a GPU or a wheel. Apex is a simulator project. Keep changes
and testing confined to simulation.

## Set up a checkout

Start a branch from `main`. From the repository root in PowerShell, use
64-bit Python 3.12 to run the same CPU checks as [CI](.github/workflows/test.yml).

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[test]"
& $python -m pip check
& $python -X utf8 -m pytest -q -rs tests
```

For comparisons with openpilot, fetch the pinned source without the model
weights and rerun the relevant tests.

```powershell
& $python -X utf8 scripts/setup_springbok.py --sources-only
& $python -X utf8 -m pytest -q -rs tests/test_spring.py tests/test_longitudinal.py
```

See [testing](docs/testing.md) for optional checks and [installation](docs/install.md)
for the model, GPU and simulator. Use `configs/private.json` for local
paths. The tracked `configs/local.json` is a shared default.

## Investigate a driving issue

Start with the [driving rules](AGENTS.md) and [controller notes](docs/comma-realism.md).
Camera images, static road geometry and the car's own telemetry are the
inputs. Keep simulator ground truth out of control decisions.

For a missed turn, find when the route first asked for it. Compare the
model action, the map correction in `visual_mix`, `cmd.steering` and
`sensor.steering_deg`. For late braking, compare the predicted lead,
`longitudinal`, the driver's pedal request and the measured pedals.
Older recordings may lack some of these fields.

If you have a local recording, open the viewer with
`& $python -X utf8 -m apex.replays` and visit [Replay](http://127.0.0.1:8766/replay).
To compare steering commands over a single turn, replace the example
directory and times with your own. Times are seconds from the first tick.

```powershell
& $python -X utf8 -m scripts.replay_steering runs/20260101-120000-drive 14 20
```

The comparison uses the recorded poses and predictions. It cannot prove
that a vehicle would have cleared an obstacle. For a live check, follow
the [BeamNG.tech guide](docs/beam.md) and report the map, vehicle,
traffic settings and whether the simulator held real time.

## Send a change

1. Keep each change focused. Add a regression test that fails on the old
   behavior. For geometry, try the other direction and a different road
   width. For controls, test stale inputs and disengagement.
2. Run the relevant tests and the CPU suite. Report skips and anything
   you couldn't verify. Include before and after measurements with units.
   For UI changes, show desktop and mobile layouts with private data removed.
3. Review `git diff --cached` and `git diff --cached --check`. Keep keys,
   local paths, simulator files, model weights, raw recordings and personal
   audio out of Git. See [what belongs in Git](docs/repository.md).
4. Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/),
   such as `fix(control): restore lane centering after a lane change` or
   `test(replay): cover seeking across a camera gap`.
5. Open a pull request against `main`. Describe the failure, the cause,
   the fix and remaining limits. Link any upstream code you adapted at
   its exact revision and preserve [third-party notices](THIRD_PARTY_NOTICES.md).

For a bug report, include the commit, profile, expected and observed
behavior, steps to reproduce and the first relevant replay timestamp.
Small anonymized numeric samples are especially useful for regression tests.
