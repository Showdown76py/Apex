# Running the tests

The [Windows workflow](../.github/workflows/test.yml) runs the CPU suite on
pushes and pull requests. To reproduce it in PowerShell, start at the repository
root with 64-bit Python 3.12.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[test]"
& $python -m pip check
& $python -X utf8 -m pytest -q -rs tests
```

After installation, the tests run offline. They use synthetic inputs, recorded
wheel samples and temporary files. The dashboard tests briefly open local HTTP
ports. No test needs a running simulator or a connected wheel.

The `-rs` summary lists the reason for each skip. A clean checkout skips the
checks below until their inputs are available.

## openpilot reference tests

Four tests use the openpilot v1.0 parser or curve speed calculation. With Git
installed, run the [setup script](../scripts/setup_springbok.py) once to get
the source without downloading the Springbok weights.

```powershell
& $python -X utf8 scripts/setup_springbok.py --sources-only
& $python -X utf8 -m pytest -q -rs tests/test_cadence.py tests/test_comma_realism.py tests/test_policy70.py tests/test_spring.py
```

The script checks the revision in `.artifacts/openpilot` against
`8773a6b3f7a92479638e2e97829a10d067f61e27`. Add `--offline` to verify a
local checkout with downloads disabled. Once the directory exists, missing
or incompatible imports fail the reference tests.

## Other local inputs

| Check | What enables it |
| --- | --- |
| West Coast signal geometry | Two tests read `configs/maps/west_coast_usa.json` if you have the local survey. Synthetic tests cover missing and invalid maps, camera classification and triangulation. |
| MP4 export | Put `ffmpeg` with the `libx264` encoder and `ffprobe` on `PATH`. |

## Full Springbok model

Follow [Prepare Springbok](install.md#prepare-springbok) first. Enable the
CPU queue test in a new PowerShell window.

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:APEX_TEST_SPRING_CPU = '1'
& $python -X utf8 -m pytest -q -rs tests/test_policy70.py::test_full_onnx_queues
```

On a CUDA machine, run the recurrent model checks below. The compact and
pooled comparisons need the corresponding graphs. The setup script generates
both with `--pooled`.

```powershell
$env:APEX_TEST_SPRING_CUDA = '1'
& $python -X utf8 -m pytest -q -rs tests/test_spring_runtime.py
```

Close that PowerShell window to clear the test flags.
