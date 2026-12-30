# Install Apex on Windows

Use 64-bit Python 3.12 and Git for Windows. Run the PowerShell commands from
the repository root. Apex reads profiles, scripts and local files relative
to the checkout, so keep the source tree in place.

## Set up Python

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[test]"
& $python -m pip check
& $python -X utf8 -m pytest -q -rs tests
```

This is enough for the CPU tests and replay tools. The [testing guide](testing.md)
explains optional checks and how to get just the openpilot parser. For MP4
export, put FFmpeg with the `libx264` encoder on `PATH`. The export test also
uses `ffprobe`.

Keep using the same PowerShell window or set `$python` again in a new one.
For a driving session, add BeamNGpy, ONNX and ONNX Runtime for CUDA.

```powershell
& $python -m pip install -e ".[drive,test]"
```

## Prepare Springbok

Driving requires an NVIDIA GPU and a driver compatible with CUDA 12.
Apex uses ONNX Runtime with CUDA 12 and cuDNN 9. It stops if the CUDA
provider fails to load. If these libraries are already available, skip
the next command. Otherwise the Windows PyTorch build below supplies the
DLLs Apex looks for in `torch/lib`.

```powershell
& $python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
```

Leave several GB free for the openpilot checkout, the 766 MB ONNX download
and the converted graphs. Run the first command with internet access.
The second checks the local files and can regenerate missing conversions.

```powershell
& $python -X utf8 scripts/setup_springbok.py --compact
& $python -X utf8 scripts/setup_springbok.py --offline --compact
```

The [setup script](../scripts/setup_springbok.py) checks the revision of
[openpilot v1.0](https://github.com/commaai/openpilot/tree/8773a6b3f7a92479638e2e97829a10d067f61e27)
in `.artifacts/openpilot/`. Keep its `.git` directory and model parser intact.
It verifies the SHA-256 hashes of the [original model](https://huggingface.co/commaai/openpilot_driving_models/blob/579406b426fe1f98066f27a5463522ea980f9087/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/big_driving_supercombo.onnx)
and the converted graphs under `.artifacts/springbok/`. The Italy profile
uses the compact graph. For offline setup, supply the checkout and
`.artifacts/springbok/big_driving_supercombo.onnx` first.

## Connect BeamNG.tech

Use a licensed [BeamNG.tech](https://beamng.tech/) 0.41.0.0 installation
with BeamNGpy 1.38. Follow the activation instructions supplied with your
build. Apex checks for Tech camera access when it connects.

The [Italy profile](../configs/italy.json) expects the simulator root at
`.artifacts/BeamNG.tech.v0.41.0.0/`. Check that this directory contains
`settings/inputmaps/c24f046d.json`. Apex reads it during startup even in
web mode.

If BeamNG.tech lives elsewhere, copy `configs/italy.json` to
`configs/private.italy.json` and change `beam.home` in the copy. Use forward
slashes in JSON. The profile path takes precedence over `BNG_HOME`.
Keep `beam.user` set to `.artifacts/beam-user` so Apex can write its own
input bindings separately from your regular profile. Use the private
filename after `--config` below.

Close the simulator before the first launch. This command starts the Italy
scenario without a physical wheel and keeps the cockpit on this computer.

```powershell
& $python -X utf8 -m apex --config configs/italy.json --web-drive --ui-host 127.0.0.1
```

Open the [cockpit](http://127.0.0.1:8765/). The simulation stays paused
until you choose a driving mode. Keep license files, model downloads,
private profiles and recordings [out of commits](repository.md).

## Optional Logitech G29

Install the wheel driver, Visual Studio Build Tools
with MSVC x64 and the Windows SDK. With the cockpit closed, build the
DirectInput bridge and run its read-only input monitor.

```powershell
.\scripts\build-g29.ps1
& $python -X utf8 -m apex.wheel
```

The build writes `.artifacts/g29.dll`. Check the steering, pedals and
zero-based button numbers against the profile. Press F12 to exit.
