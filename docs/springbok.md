# Springbok inference

The [Italy profile](../configs/italy.json) runs the full-size Springbok
network developed by [comma.ai for openpilot 1.0](https://blog.comma.ai/1.0release/). Its compact ONNX graph reduces the amount of
history copied to the GPU. The weights and the prediction format stay the
same. See [installation](install.md) for the required local files.

## Source and conversion

[Setup](../scripts/setup_springbok.py) pins the
[openpilot parser](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/modeld/parse_model_outputs.py)
and downloads comma.ai's
[big_driving_supercombo.onnx](https://huggingface.co/commaai/openpilot_driving_models/blob/579406b426fe1f98066f27a5463522ea980f9087/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/big_driving_supercombo.onnx).
The [model card](https://blog.comma.ai/1.0release-model-card/) describes
Springbok. See also the [openpilot license notice](../THIRD_PARTY_NOTICES.md).

The conversion replaces the tinygrad `Contiguous` operation with ONNX
`Identity` and removes the unused operator domain. This produces the
`.ort.onnx` graph with full recurrent state. The `--compact` conversion
produces `.compact.onnx` for real-time operation with `current_only`.
[SpringRuntime](../apex/spring_runtime.py) holds the expected SHA-256
digests, input shapes and checkpoint identifier. It checks the graph and
reads the output slices from its metadata before inference.

## What one prediction consumes

The [adapter](../apex/spring.py) converts each 512 × 256 RGB view to I420
and packs four luma planes followed by U and V in
[tinygrad's plane order](https://github.com/tinygrad/tinygrad/blob/9ae5c0bd3d41b172e156ad3298b7be17d9321afe/examples/openpilot/compile_warp.py#L24-L90).
The narrow view comes first, then the wide view. Both come from the
[same simulated exposure](beam.md).

| Input | Full graph | Compact graph |
| --- | --- | --- |
| `new_img` | 2 × 6 × 128 × 256 | Same |
| `state_img_q` | 2 × 5 × 6 × 128 × 256 | 2 × 1 × 6 × 128 × 256 |
| `state_feat_q` | 128 × 1 × 16384 | 32 × 1 × 16384 |
| `state_desire_q` | 132 × 1 × 8 | Same |
| `desire` | 8 | Same |
| `traffic_convention` | 1 × 2 | Same |
| `action_t` | 1 × 2 | Same |

Images use `uint8`. All other inputs use `float32`. Italy supplies
`[1, 0]` for left-hand drive and action horizons of 0.175 s laterally
and 0.575 s longitudinally. Each configured delay includes an additional
75 ms for capture and the midpoint of a model interval. The longitudinal
horizon also accounts for 300 ms of smoothing.

## History and outputs

At the model's nominal 20 Hz, the full graph shifts its queues by one
sample and returns three `next_state_*` arrays. For variable frame
intervals, [Cadence](../apex/cadence.py) uses simulation timestamps to
select the nearest real observations. Missing history starts at zero.
Non-increasing time or a gap over 250 ms invalidates the history.

The compact graph takes the previous image pair at 200 ms and samples
features at 200 ms intervals. It keeps the 50 ms grid for navigation
pulses. It returns a single vector of 18,452 values, including the hidden
state. Apex stores that state with the current images and pulse for
subsequent predictions.

The parser recovers a 33-point plan spanning 10 seconds, acceleration
estimates, lane lines, road edges and lead estimates. See
[how Apex turns predictions into commands](comma-realism.md) and
[how to inspect navigation pulses](policy70.md).

## Measure inference without BeamNG

After setup, run these PowerShell examples from the repository root.
The first command uses synthetic input and the full graph. It needs
CUDA and `nvidia-smi`. The timer excludes image preparation and skips
eight warm-up steps before measuring 120 calls.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m scripts.bench_springbok --warmup 8 --count 120
```

For a real-time recording, select a folder with `drive.jsonl` and at
least 212 matching narrow and wide JPEG pairs in `frames/`.

```powershell
$run = Read-Host 'Path to a Springbok recording'
& $python -X utf8 -m scripts.bench_current $run --compact --count 200
```

[The comparison](../scripts/bench_current.py) alternates execution order,
maintains independent histories and checks exact equality of every output
value. It injects its own navigation pulses. Timing excludes the first
12 pairs. Neither benchmark measures camera latency or simulator throughput.
