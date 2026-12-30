# Inspecting Springbok navigation pulses

Use [audit_policy70.py](../scripts/audit_policy70.py) to answer a narrow
question about a recorded maneuver. How would the model's prediction
change if it received a different direction request on one frame?
The script runs offline on CPU and never sends commands to BeamNG.

## Find a maneuver

Choose a real-time Springbok session with `drive.jsonl`, detailed plan
events and continuous vehicle telemetry. Start with the overview, which
only reads the log. Run from the repository root in PowerShell.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = Read-Host 'Path to a Springbok recording'
& $python -X utf8 -m scripts.audit_policy70 $run
```

Look for `pulses` in the JSON output. Each entry gives the time `t` in
seconds since the first telemetry tick, the request, speed and the
corresponding `desire_state` value. A high value alone cannot tell you
whether the vehicle completed the maneuver. Compare `period_ms` between
predictions with `age_ms` when the controller received them.

A turn selects a branch at a junction. A lane change asks to cross into
an adjacent lane. [RouteIntent](../apex/guidance.py) chooses requests
using the route and profile. [Springbok](../apex/spring.py) sends a pulse
for a new maneuver. In Italy, `retain_turn: "approach"` allows another
turn pulse while approaching if the previous one has left the queue.
Returning to neutral leaves earlier pulses in the history.

## Change one pulse

This step also needs the [openpilot parser and full ONNX graph](install.md)
and the saved narrow and wide JPEG pairs in `frames/`. Choose a recording
without clock resets, since the script looks up images by vehicle time.
Pick a left turn from the overview and enter its `t` when prompted.

```powershell
$at = Read-Host 'Seconds since the first tick'
& $python -X utf8 -m scripts.audit_policy70 $run --at $at --replace none keepLeft laneChangeLeft --duration 4.5 --step 0.25
```

The script selects the nearest plan within 50 ms, reconstructs the
preceding history and changes only that pulse. Later pulses and camera
images stay the same. A break in prediction history ends the comparison.
The first line after the overview identifies the branches.

| Field | How to read it |
| --- | --- |
| `recorded` | Action logged by the original session, including its configured longitudinal source |
| `A` | CPU prediction with the recorded pulse |
| `B`, `C`, `D` | CPU predictions in the order of the replacements, here neutral, keep left and change lane left |
| `lane_probs` | Recorded probabilities for the four lane lines |

In each branch array, the first two numbers are the model's direct
lateral and longitudinal acceleration estimates in m/s². Positive lateral
acceleration points **right**. The next four numbers are predicted
rear-axle positions in metres, positive **left**, at 1, 2, 3 and 4 seconds
from that row's prediction. The remaining fields describe lateral
uncertainty at 2 seconds, a steering disengagement estimate and six
maneuver scores.

Compare each alternative with **A**. JPEG compression and CPU inference
can change the result relative to the original session. Italy also
[derives its longitudinal command from the plan](comma-realism.md).
Changing a pulse cannot change the recorded images, so the comparison
cannot establish where the simulated car would have gone.

## Check timing and state

```powershell
& $python -X utf8 -m scripts.audit_policy70 $run --camera
& $python -X utf8 -m scripts.audit_policy70 $run --queues 4
```

`--camera` tracks features between wide frames and compares their motion
with interpolated vehicle poses at candidate exposure delays. This needs
moving footage with enough trackable detail. The minimum median error
estimates the delay. It does not measure a hardware timestamp.

`--queues` uses the full CPU graph to check that image, feature and
desire histories shift correctly and leave the input buffers intact.
For a separate timing experiment, use `--at` with `--lateral-ms` alone
to change the total lateral horizon while retaining the original pulse.
