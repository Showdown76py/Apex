<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/apex-dark.svg">
    <img alt="Apex for BeamNG.tech" src="docs/brand/apex.svg" width="350">
  </picture>
</h1>

<p align="center">Apex lets comma.ai’s openpilot model drive in BeamNG.tech using camera images and a planned route.</p>

![Apex switches from the route map to the camera as the Vivace E takes the first exit at a roundabout](docs/apex-city.gif)

*Apex signals automatically and exits a roundabout in Italy behind another car. Replayed in the French web cockpit.*

Choose a destination in the browser, watch the Vivace E drive through
Italy, then replay a turn to compare the prediction with the path the
car actually took.

The simulator is [BeamNG.tech](https://www.beamng.tech/) by **BeamNG GmbH**.
The driving model is **Springbok** from [comma.ai's openpilot 1.0](https://blog.comma.ai/1.0release/).

**This is for simulation only.** Apex has no rule that enforces a stop at a STOP sign
or red light. It can drive through either, miss a turn or stay stopped
when the road clears. Be ready to take over.

## Quick start on Windows

Use 64-bit Python 3.12 and Git for Windows. Run the PowerShell commands
from the repository root in the same window.

### Run the CPU checks

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[test]"
& $python -m pip check
& $python -X utf8 -m pytest -q -rs tests
```

The CPU checks and Replay work without BeamNG, a GPU or a wheel.
The [testing guide](docs/testing.md) explains which checks pytest
skips when optional files are missing.

### Drive in Italy

Driving requires a licensed copy of [BeamNG.tech](https://beamng.tech/)
(>=0.41.0.0 recommended) and an NVIDIA GPU. Install a driver compatible
with CUDA 12.
Follow the [installation guide](docs/install.md) to set up CUDA 12 and
cuDNN 9 and point `beam.home` at the simulator. The
[Italy profile](configs/italy.json) expects
`.artifacts/BeamNG.tech.v0.41.0.0/` by default.

Install the driving dependencies and download the pinned openpilot
source and Springbok weights. The setup script builds the compact ONNX
graph locally.

```powershell
& $python -m pip install -e ".[drive,test]"
& $python -X utf8 scripts/setup_springbok.py --compact
```

Close BeamNG before the first launch. This command starts the Web
cockpit on this computer with physical wheel access disabled.

```powershell
& $python -X utf8 -m apex --config configs/italy.json --web-drive --ui-host 127.0.0.1
```

Open the [cockpit](http://127.0.0.1:8765/). The simulation starts paused.
Keep the preset destination or pick another one on the map.

| Control (french) | Action |
| --- | --- |
| **Démarrer** or **Manuel** | Start with Apex driving or take the controls yourself. |
| **Reprendre la main** | Return control to the driver. Esc in the cockpit or F12 also disengages Apex. |
| **Activer la conduite** | Ask Apex to drive again. |
| **Quitter** then **Quitter la session** | Finish recording and leave the simulator paused. |

The joystick and the manual accelerator share a **20 km/h** limit in
forward and reverse. With automatic steering engaged, the accelerator
uses the automatic speed setting.

For a physical Logitech G29, read the [wheel setup and controls](docs/beam.md)
before launching. The wheel can move under motor power.

## Replay a session

Apex saves telemetry and camera frames under `runs/`. To review your
recordings with BeamNG closed, start the standalone viewer.

```powershell
& $python -X utf8 -m apex.replays
```

Open [Replay](http://127.0.0.1:8766/replay), select a recording and use
**Plan précédent** or **Plan suivant** to step between predictions.
The viewer and MP4 clips show the recorded turn signals and highlight
driver throttle input in blue. The bar shows the model's filtered request
in black for acceleration and green for deceleration. In manual mode or
when the recording lacks that request, **Pédales** shows pedal input instead.
Zoom follows vehicle speed, so a change in prediction length leaves the
scale alone.

Choose a start and end time for a shorter clip. **Export MP4** requires
FFmpeg with `libx264`. Recordings stay local and a fresh checkout starts
with an empty library.

## How the Italy profile drives

- **With vision:** the [camera bridge](docs/beam.md#camera-geometry) extracts
  narrow and wide views from one frame. Springbok uses recent images and
  [navigation requests](docs/policy70.md) to predict a 10-second path.
- **Steering:** In Italy the [controller](docs/comma-realism.md) starts
  with Springbok's direct steering action. It checks the resulting arc
  against the static lane geometry. This correction affects steering only.
- **Pedals:** Springbok supplies a direct acceleration request. Apex
  smooths it and compares it with cruise control and a vision-only
  following planner adapted from openpilot. The planner uses the
  predicted speed and acceleration of vehicles ahead.
  The vehicle adapter translates the result into throttle and brake.
  A red light can still be missed, and a green light can leave the car
  waiting. Signal annotations only appear on the dashboard and in logs.

In software-only sessions, Italy's `hesitant_start` can help a stationary
car move off once after you engage Apex. It requires a complete camera
pair, a forecast of forward movement and room ahead according to the
model. The [short pedal request](docs/comma-realism.md) can override
slight braking at standstill. It stays off at subsequent stops during
that engagement and never applies to the physical G29.

## Contributing

The [contributor guide](CONTRIBUTING.md) covers setup, replay comparisons
and pull requests. Read the [driving rules](AGENTS.md) before changing
what the model sees or how Apex applies its predictions.

## Credits

The simulator is provided by BeamNG GmbH (2026). [BeamNG.tech](https://www.beamng.tech/),
[version 0.41.0.0](https://beamng.tech/blog/beamng-tech-041/).
Bremen, Germany. The vehicle physics, road network, traffic and camera
images come from BeamNG.tech via [BeamNGpy](https://github.com/BeamNG/BeamNGpy).

As **driving model**, we are using [comma.ai's](https://comma.ai/)
[Springbok](https://blog.comma.ai/1.0release-model-card/) and
[openpilot](https://github.com/commaai/openpilot).
Apex uses the published model weights and openpilot's output parser.
The [inference guide](docs/springbok.md) identifies the exact artifacts
and the changes made for ONNX Runtime. Apex handles routing, simulated
vehicle control, the cockpit and replay.

Development of this project was assisted by **GPT-6.3 Astra**.

See the [third-party notices](THIRD_PARTY_NOTICES.md) for citation details
and the openpilot license. The [repository guide](docs/repository.md)
lists the files that stay local.

## License

Apex is released under the [MIT License](LICENSE). BeamNG.tech and the
model weights are distributed separately under their own terms.
