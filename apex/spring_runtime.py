"""Full-size Springbok v1.0, single-step inference for the BeamNG simulator."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import os
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / ".artifacts" / "springbok"
SOURCE = MODEL_DIR / "big_driving_supercombo.onnx"
SOURCE_SHA256 = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
SOURCE_SIZE = 766_137_036
CHECKPOINT = "f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768"
MODEL = SOURCE.with_suffix(".ort.onnx")
MODEL_SHA256 = "54d9fb4451345c5534d8294018a4fc8ef256c814557dfa88a4bac8f68ca23b6d"

POOLED_MODEL = SOURCE.with_suffix(".cuda.onnx")
POOLED_SHA256 = "8234f067ca8993f2e822c702932c261822733b945a44e48a708d6e21c1da8d40"

COMPACT_MODEL = SOURCE.with_suffix(".compact.onnx")
COMPACT_SHA256 = "2bd5e77a3c05ff3e9c34d803ae176b5ffd238579c64b842c6eb185cce9123fe7"

MODEL_HZ = 20
COMPACT_STRIDE = 4
# Images group the two cameras before time. Features and desires put time first.
QUEUE_AXES = {"state_img_q": 1, "state_desire_q": 0, "state_feat_q": 0}
INPUTS = {
    "new_img": ((2, 6, 128, 256), np.dtype("uint8")),
    "desire": ((8,), np.dtype("float32")),
    "traffic_convention": ((1, 2), np.dtype("float32")),
    "action_t": ((1, 2), np.dtype("float32")),
    "state_img_q": ((2, 5, 6, 128, 256), np.dtype("uint8")),
    "state_desire_q": ((132, 1, 8), np.dtype("float32")),
    "state_feat_q": ((128, 1, 16384), np.dtype("float32")),
}
COMPACT_INPUTS = dict(
    INPUTS,
    state_img_q=((2, 1, 6, 128, 256), np.dtype("uint8")),
    state_feat_q=((32, 1, 16384), np.dtype("float32")),
)
POOLED_INPUTS = {k: v for k, v in COMPACT_INPUTS.items() if k not in ("desire", "state_desire_q")}
POOLED_INPUTS["amax"] = ((33, 1, 8), np.dtype("float32"))
STATE_PAIRS = {name: "next_" + name for name in QUEUE_AXES}
OUTPUTS = {"outputs": ((1, 18452), np.dtype("float32"))}
OUTPUTS.update({out: INPUTS[key] for key, out in STATE_PAIRS.items()})


def verify_file(path: Path, expected: str) -> None:
    if not path.is_file():
        option = {POOLED_MODEL: " --pooled", COMPACT_MODEL: " --compact"}.get(path, "")
        raise FileNotFoundError(f"{path} missing. Run scripts/setup_springbok.py{option} first.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: invalid Springbok SHA-256 {digest}, expected {expected}")


class _SliceReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("builtins", "slice"):
            return slice
        raise ValueError("unexpected type in output_slices")


def _read_slices(metadata: dict[str, str]) -> dict[str, slice]:
    if metadata.get("model_checkpoint") != CHECKPOINT:
        raise ValueError("wrong checkpoint, expected openpilot v1.0 Springbok")
    slices = _SliceReader(io.BytesIO(base64.b64decode(metadata["output_slices"]))).load()
    start = 0
    for key, part in slices.items():
        if (
            not isinstance(key, str)
            or not isinstance(part, slice)
            or part.start != start
            or part.step is not None
            or part.stop <= start
        ):
            raise ValueError(f"invalid Springbok slice {key}")
        start = part.stop
    if start != OUTPUTS["outputs"][0][1] or slices.get("action") != slice(2062, 2066):
        raise ValueError("unexpected Springbok output layout")
    return slices


def _specs(data):
    types = {"tensor(float)": np.dtype("float32"), "tensor(uint8)": np.dtype("uint8")}
    return {entry.name: (tuple(entry.shape), types[entry.type]) for entry in data}


def pooled_inputs(inputs):
    """Pool groups of four ticks after appending the pulse, leaving history intact."""
    feed = {k: inputs[k] for k in POOLED_INPUTS if k != "amax"}
    shifted = np.concatenate((inputs["state_desire_q"][1:], inputs["desire"][None, None]))
    feed["amax"] = shifted.reshape(-1, COMPACT_STRIDE, *shifted.shape[1:]).max(axis=1)
    return feed


def _cuda_session(ort, path, *, pooled):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1 if pooled else 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    cuda = {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC", "use_tf32": 0}
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=[("CUDAExecutionProvider", cuda)]
    )
    session.disable_fallback()
    providers = session.get_providers()
    if not providers or providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider did not load: {providers}")
    return session, providers


class SpringRuntime:
    """The caller owns recurrence and may reset it without reloading the network."""

    input_shapes = {key: pair[0] for key, pair in INPUTS.items()}
    input_dtypes = {key: pair[1] for key, pair in INPUTS.items()}
    output_shapes = {key: pair[0] for key, pair in OUTPUTS.items()}
    output_dtypes = {key: pair[1] for key, pair in OUTPUTS.items()}
    state_pairs = STATE_PAIRS
    checkpoint = CHECKPOINT

    compact = False

    _binding = None

    def __init__(self, *, compact=False, pooled=False):
        import onnxruntime as ort

        self.compact = compact
        path, digest = (COMPACT_MODEL, COMPACT_SHA256) if compact else (MODEL, MODEL_SHA256)
        if pooled:
            if not compact:
                raise ValueError("Pooled inputs require the compact real-time model")
            path, digest = POOLED_MODEL, POOLED_SHA256
        verify_file(path, digest)
        # The caller supplies compact inputs even when the graph expects pooled desires.
        graph_inputs = POOLED_INPUTS if pooled else self._input_specs
        outputs = {"outputs": OUTPUTS["outputs"]} if compact else OUTPUTS
        if compact:
            self.input_shapes = {key: pair[0] for key, pair in self._input_specs.items()}
            self.output_shapes = {"outputs": outputs["outputs"][0]}
            self.output_dtypes = {"outputs": outputs["outputs"][1]}
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("onnxruntime-gpu with CUDA is required for Springbok")
        self._preload_cuda(ort)
        self.session, self.providers = _cuda_session(ort, path, pooled=pooled)
        if (
            _specs(self.session.get_inputs()) != graph_inputs
            or _specs(self.session.get_outputs()) != outputs
        ):
            raise ValueError("unexpected Springbok input/output contract")
        self.output_slices = _read_slices(self.session.get_modelmeta().custom_metadata_map)
        self._current_options = ort.RunOptions()
        self._current_options.only_execute_path_to_fetches = True
        if pooled:
            self._bind_buffers(ort, graph_inputs)

    @property
    def _input_specs(self):
        return COMPACT_INPUTS if self.compact else INPUTS

    def _preload_cuda(self, ort):
        """Keep Windows library handles alive for the lifetime of the session."""
        self._dll_dir = None
        if os.name != "nt":
            return
        # Locate CUDA 12 and cuDNN 9 bundled with PyTorch without importing it.
        torch = importlib.util.find_spec("torch")
        lib = Path(torch.origin).parent / "lib" if torch and torch.origin else None
        if not lib or not (lib / "cudnn64_9.dll").exists():
            ort.preload_dlls()
            return
        from ctypes import WinDLL

        self._dll_dir = os.add_dll_directory(str(lib))
        ort.preload_dlls(directory=str(lib))
        # cuDNN loads NVRTC by basename, outside Python's DLL search flags.
        self._nvrtc = WinDLL(str(lib / "nvrtc64_120_0.dll"))

    def _bind_buffers(self, ort, graph_inputs):
        """Reuse the planner's GPU buffers across predictions."""
        self._binding = self.session.io_binding()
        self._gpu_inputs = {}
        for name, (shape, dtype) in graph_inputs.items():
            tensor = ort.OrtValue.ortvalue_from_shape_and_type(shape, dtype, "cuda", 0)
            self._binding.bind_ortvalue_input(name, tensor)
            self._gpu_inputs[name] = tensor
        self._gpu_output = ort.OrtValue.ortvalue_from_shape_and_type(*OUTPUTS["outputs"], "cuda", 0)
        self._binding.bind_ortvalue_output("outputs", self._gpu_output)

    def warmup(self):
        """Allocate CUDA kernels on disposable inputs, outside the control loop."""
        run = self.current if self.compact else self.run
        run({name: np.zeros(shape, dtype) for name, (shape, dtype) in self._input_specs.items()})

    def _check_inputs(self, inputs):
        specs = self._input_specs
        if inputs.keys() != specs.keys():
            raise ValueError(f"unexpected Springbok inputs: {inputs.keys() ^ specs.keys()}")
        for key, (shape, dtype) in specs.items():
            value = inputs[key]
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(
                    f"{key}: expected {shape} {dtype}, got {value.shape} {value.dtype}"
                )

    def current(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Fetch predictions only. The caller can recover queue tails from inputs and hidden_state."""
        self._check_inputs(inputs)
        if self._binding is None:
            (y,) = self.session.run(["outputs"], inputs, self._current_options)
        else:
            for name, value in pooled_inputs(inputs).items():
                self._gpu_inputs[name].update_inplace(np.ascontiguousarray(value))
            self.session.run_with_iobinding(self._binding)
            y = self._gpu_output.numpy()
        if not np.isfinite(y).all():
            raise FloatingPointError("Springbok produced a non-finite prediction")
        return y

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.compact:
            raise RuntimeError("Compact Springbok exposes only the current prediction")
        self._check_inputs(inputs)
        result = dict(zip(OUTPUTS, self.session.run(list(OUTPUTS), inputs), strict=True))
        if not np.isfinite(result["outputs"]).all():
            raise FloatingPointError("Springbok produced a non-finite prediction")
        return result
