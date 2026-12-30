# BeamNG.tech cameras, timing and G29 controls

The [Italy profile](../configs/italy.json) runs a Vivace E on the Italy
level with a real-time camera stream. See [installation](install.md) for
BeamNG.tech, BeamNGpy and the optional DirectInput bridge.

## Choose a session

For the Web cockpit without a physical wheel, run this from the repository
root in PowerShell. The explicit host keeps the cockpit on this computer.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m apex --config configs/italy.json --web-drive --ui-host 127.0.0.1
```

Manual joystick input is limited to 20 km/h in either direction. The manual
**Accélérer** button uses the same limit. Taking control at a higher speed
slows the car progressively while you hold the stick. Releasing it returns
control to the game. With Apex engaged, **Accélérer** requests extra throttle
under the automatic speed setting.

The simulator starts paused. Choose a driving mode in the
[local cockpit](http://127.0.0.1:8765/). Italy leaves the simulator
paused on exit. Close the previous cockpit before reconnecting.
Append at most one of these options to the command above.

| Option | Effect on an existing Apex scenario |
| --- | --- |
| `--resume-here` | Reopens the Web cockpit without moving the car or respawning traffic. The level and vehicle must match the profile. |
| `--reload-scenario` | Loads a fresh scenario in the existing simulator, replacing the paused scenario and its traffic. |
| `--reuse` | Repositions the car at the configured start. Use this for a matching scenario with just the player vehicle. |

## Physical G29 mode

**The wheel can move under motor power.** Secure the wheel, clear the rim
and check the pedals and buttons with the [read-only monitor](install.md)
before using this mode. The Italy profile enables coupled steering during
interactive wheel sessions. The [command-line setup](../apex/cli.py)
sets `allow_ffb` at runtime even though the JSON starts with it disabled.
Use `--web-drive` for a session without G29 access.

```powershell
& $python -X utf8 -m apex --config configs/italy.json --follow-g29 --smooth-g29
```

- With the wheel steady and pedals released, press and release **L3**
  (button 11) to request engagement. A previous press cannot rearm the
  motor. The dashboard cannot arm a physical wheel.
- At rest the brake stays applied while the wheel synchronizes. Apex
  then waits for a new prediction. During a rolling handover, keep
  driving until the cockpit confirms automatic control.
- **L3**, **R3** (button 10), the brake or **F12** requests disengagement.
  The coupled mode also treats a detected steering intervention as a
  takeover. The accelerator can request acceleration while engaged.

[Wheel tracking](../apex/wheel.py) compares simulated and measured
steering-wheel angles in degrees, positive to the left. The Italy
and City profiles limit autonomous steering commands to 250°/s, including
in the Web cockpit. The G29 reference stays at 240°/s. Actual rim
speed and torque depend on the hardware.

The [BeamNG bridge](../apex/beam.py) prepares input bindings under
`beam.user` and disables the game's own force feedback. Keep that user
folder separate from your regular BeamNG settings. The DirectInput
bridge handles motor commands independently.

To inspect command timing offline, choose a log with recorded automatic
steering. [replay_wheel](../scripts/replay_wheel.py) drives a virtual
wheel at the recorded intervals and at three fixed rates. Its simplified
response cannot validate physical tracking or motor calibration.

```powershell
$log = Read-Host 'Path to a recorded drive.jsonl'
& $python -X utf8 -m scripts.replay_wheel $log
```

## Camera geometry

Italy mounts the virtual camera 1.85 m forward of the rear axle, on the
centreline, 1.30 m above the ground. Keep `model.camera_lever` aligned
with the forward component of `beam.spring_mount` when changing the mount.

The real-time stream uses one 1024 × 608 frame for both 512 × 256
[Springbok views](springbok.md). The default sampling follows the
[openpilot camera geometry](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/common/transformations/model.py).
For an output pixel at zero-based coordinates `(x, y)`, the corresponding
source pixels are as follows.

| View | Focal length | Source pixel |
| --- | --- | --- |
| Narrow | 910 px | `(x + 256, y + 256)` |
| Wide | 455 px | `(2x, 2y)` |

The [real-time reader](../apex/realtime_beam.py) copies the shared frame
and checks it against a second read. It skips duplicates, empty frames,
unstable reads and stale samples. Italy requests 30 camera updates per
second. The model reconstructs a 20 Hz history from available frames.

## Interpreting timing

[ExposureHistory](../apex/continuous.py) interpolates the vehicle pose at
the estimated exposure time, 60 ms before readout in Italy. The exposure
estimate is already included in plan age. Recorded JPEG names use readout
time in microseconds. If the vehicle clock jumps backwards, the
[recorder](../apex/record.py) adds a replay offset to keep names unique.

| Diagnostic | Clock | Meaning |
| --- | --- | --- |
| `sample_age_ms` | Vehicle | Age of the telemetry sample when BeamNG handles the command |
| `source_age_ms` | Vehicle | Age of the command source, normally the plan in automatic mode |
| `ack_wall_ms` | Wall | Elapsed time until the bridge receives the reply |

Italy sets a 205 ms plan age limit in the supervisor. The
[vehicle-side checks](../apex/beam_lua.py) independently reject telemetry
older than 120 ms and command sources aged 285 ms or more. A command
expires after at most 120 ms of simulation time, possibly sooner if its
source expires.

To isolate camera capture, the following benchmark starts a separate
headless simulator session without traffic, applies 13% throttle to the
simulated vehicle and compares stepped capture modes. Close other
BeamNG sessions first. The benchmark uses no driving model or wheel
service. Its timing excludes real-time inference.

```powershell
& $python -X utf8 -m scripts.probe_spring_cameras --config configs/italy.json --single --count 25
```
