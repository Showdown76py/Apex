# Working on Apex

Apex runs comma.ai's Springbok model in BeamNG.tech. Keep it a real-time
simulator experiment. The goal is to learn what the model can do from
camera images and a route, including where it fails.

## What the driver may know

- Use the camera stream for moving traffic, lane markings, lights, signs
  and obstacles. Use the static road graph for routing and lane geometry.
  Ego pose, speed, steering, pedals and timing are available for
  localization, feedback and vehicle calibration.
- Never feed BeamNG's signal phase, traffic AI, object list, perfect
  distances to other cars, collision events or future poses into driving
  decisions. Keep evaluation data separate from policy inputs. This also
  applies to routing hints, speed targets and fallback paths.
- Never hardcode a fix for a map, junction, coordinate, node, vehicle
  encounter, replay ID or timestamp. Don't script stops, rolling stops,
  turn angles, overtakes or intersection speeds. A destination or spawn
  belongs in session setup. A reproduced failure belongs in a test.
- Explain the source and units of control constants. Use upstream values,
  vehicle measurements or geometry. Don't tune a threshold just to pass
  a particular drive. Keep explicit user settings and hardware limits.
- The only automatic throttle nudge is the documented one-shot
  [departure aid](apex/departure.py) for hesitant starts in software-only
  sessions. Never rearm it at later stops or use it to force a turn.
  Record driver throttle, departure help and model demand separately.

## Start with openpilot

1. Read [how Apex drives](docs/comma-realism.md) and the corresponding
   code at the [pinned openpilot revision](https://github.com/commaai/openpilot/tree/8773a6b3f7a92479638e2e97829a10d067f61e27).
   Use `.artifacts/openpilot` when available. Check `modeld`, `radard`,
   `desire_helper.py` and the longitudinal planner as appropriate.
2. Before changing the controller, check camera intrinsics and mounting,
   crop, frame order, exposure time, recurrent history, units, signs and
   actuator delay. Compare raw predictions, filtered targets, commands and
   the measured response at the same simulation time.
3. Use the model's outputs wherever available. A lane change request
   conveys intent. Never prescribe a steering angle for it. Keep map
   centering from fighting a confirmed change and restore it afterwards.
4. Document any departure from upstream and why the simulator needs it.
   The NumPy lead planner is an approximation. Preserve the upstream
   notices when adapting code. Never claim parity without a comparison.

## Protect the current session

- Leave a user's drive running while you work. Test offline first. When
  asked to relaunch, archive the replay, reuse the running simulator when
  possible and distinguish resuming in place from repeating the start.
  Verify pose, destination and cockpit status. Leave engagement to the user.
- Preserve real-time x1 operation. Measure latency and dropped frames.
  Don't slow simulation time to hide inference delays. Avoid competing
  with an active session for GPU time without the user's agreement.
- Web driving must leave the G29 motors inaccessible. Preserve the manual
  20 km/h limit and distinguish a manual nudge from autonomous driving.
  In coupled mode, keep physical L3 engagement, rolling handover, brake
  and steering takeover, and explicit re-engagement. Don't add an L2 step.
  Follow [the wheel guide](docs/beam.md) before powered tests.

## Verify and publish

- Reproduce the issue, add a small regression test and compare other
  routes or mirrored cases. Use only past frames for inference. Replays
  compare commands on recorded poses. Only a fresh simulation can show
  whether the new commands changed the outcome.
- Keep the cockpit readable in French. Keep code, comments and project
  documentation in plain English. Comment non-obvious decisions briefly.
  Avoid filler, em dashes and middle dots in code comments.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for tests and Conventional
  Commits. Review staged files before publishing. Keep the BeamNG.tech,
  comma.ai and GPT-6.3 Astra credits and the MIT and third-party notices.
