"""NVIDIA Alpamayo 2 Edge, one resident model per planning worker."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .history import OFFSETS, POSE_COUNT
from .types import Observation, Prediction

CHECKPOINT = Path(__file__).resolve().parents[1] / ".artifacts" / "Alpamayo2-Edge-model"
CAMERAS = {
    0: "cross_left",
    1: "front_wide",
    2: "cross_right",
    3: "rear_left",
    5: "rear_right",
    6: "front_tele",
}
VQA_OFFSETS = dict.fromkeys(CAMERAS.values(), (-0.3, -0.2, -0.1, 0.0))


def limit_allocator(mib: int):
    """Cap PyTorch's caching allocator only. Other processes and CUDA overhead are separate."""
    import torch

    if type(mib) is not int or mib <= 0:
        raise ValueError("Limite mémoire attendue en Mio entiers positifs")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, mib * 2**20 / total), device=0)


def _ego_history(obs: Observation):
    """Validate the current origin and right-handed rotation matrices before sampling."""
    xyz = np.asarray(obs.xyz, dtype=np.float32)
    rot = np.asarray(obs.rotations, dtype=np.float32)
    identity = np.eye(3)
    if (
        xyz.shape != (POSE_COUNT, 3)
        or rot.shape != (POSE_COUNT, 3, 3)
        or not np.isfinite(xyz).all()
        or not np.isfinite(rot).all()
        or not np.allclose(xyz[-1], 0, atol=1e-4)
        or not np.allclose(rot[-1], identity, atol=1e-4)
        or not np.allclose(rot.swapaxes(1, 2) @ rot, identity, atol=1e-4)
        or not np.allclose(np.linalg.det(rot), 1, atol=1e-4)
    ):
        raise ValueError("Historique invalide ou exprimé hors du repère courant")
    return xyz, rot


def pack_sample(obs: Observation) -> dict:
    """Match NVlabs' PhysicalAI loader, retaining actual simulation timestamps."""
    import torch

    xyz, rot = _ego_history(obs)
    nav = obs.navigation if obs.navigation is not None else "Continue straight"
    if not nav.strip() or len(nav) > 160 or "<" in nav or ">" in nav:
        raise ValueError("Instruction de navigation invalide")

    return {
        **_camera_inputs(obs.images, obs.t, obs.timestamps, OFFSETS),
        "ego_history_xyz": torch.from_numpy(xyz[None]),
        "ego_history_rot": torch.from_numpy(rot[None]),
        "nav_text": [nav.strip()],
    }


def pack_vqa(images: dict[str, np.ndarray], timestamps: np.ndarray) -> dict:
    """Visual questions use four synchronous frames per camera."""
    timestamps = np.asarray(timestamps)
    if timestamps.shape != (4,):
        raise ValueError("Quatre instants synchronisés sont requis pour la VQA")
    stamps = dict.fromkeys(VQA_OFFSETS, timestamps)
    return _camera_inputs(images, timestamps[-1], stamps, VQA_OFFSETS)


def _capture_times(name, t, stamps, offsets):
    nominal = t + np.asarray(offsets)
    ts = nominal if stamps is None else np.asarray(stamps[name])
    if (
        ts.shape != nominal.shape
        or not np.isfinite(ts).all()
        or np.any(np.diff(ts) <= 0)
        or np.max(np.abs(ts - nominal)) > 0.05
        or ts[-1] > t + 1e-6
    ):
        raise ValueError(f"Horodatage invalide pour {name}")
    return ts


def _camera_inputs(images, t, stamps, offsets):
    """Pack RGB frames by camera ID and then by capture time, in microseconds."""
    import torch

    if set(images) != set(CAMERAS.values()) or not np.isfinite(t):
        raise ValueError("Six caméras et un temps de simulation fini sont requis")
    if stamps is not None and set(stamps) != set(images):
        raise ValueError("Il manque des horodatages de caméra")
    ids, timestamps = [], []
    count = sum(map(len, offsets.values()))
    frames = None
    for camera_id, name in CAMERAS.items():
        rgb = images[name]
        n = len(offsets[name])
        if (
            rgb.ndim != 4
            or rgb.shape[0] != n
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[1:3]) < 1
        ):
            raise ValueError(f"{name} doit contenir {n} images RGB uint8")
        if frames is None:
            frames = np.empty((count, 1, 3, *rgb.shape[1:3]), dtype=np.uint8)
        if rgb.shape[1:3] != frames.shape[-2:]:
            raise ValueError("Résolutions des caméras différentes")
        ts = _capture_times(name, t, stamps, offsets[name])
        frames[len(ids) : len(ids) + n, 0] = rgb.transpose(0, 3, 1, 2)
        ids.extend([camera_id] * n)
        timestamps.extend(ts)
    return {
        "image_frames": torch.from_numpy(frames),
        "camera_indices": torch.tensor(ids, dtype=torch.int64),
        "absolute_timestamps": torch.from_numpy(
            np.rint(np.array(timestamps) * 1e6).astype(np.int64)
        ),
    }


class Alpamayo:
    """Run on a single thread, separate from control and manual override."""

    def __init__(
        self,
        checkpoint=CHECKPOINT,
        *,
        accel="off",
        dtype="bfloat16",
        seed=43,
        batch_vision=False,
        max_vram_mib=None,
    ):
        import torch
        from alpamayo2_edge.checkpoint import load_model
        from alpamayo2_edge.helper import get_processor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible pour Alpamayo")
        if max_vram_mib is not None:
            limit_allocator(max_vram_mib)
        if dtype not in ("bfloat16", "float16") or accel not in ("off", "compile", "tuned"):
            raise ValueError("Configuration Edge inconnue")
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU sans BF16")
        self.acceleration = None
        if accel != "off":
            from alpamayo2_edge.accel import AccelConfig, enable_acceleration, resolve_kernels

            if dtype != "bfloat16" or resolve_kernels("auto", "cuda")["decode"] is None:
                raise RuntimeError("Accélération NVIDIA indisponible sans BF16 et FlashAttention 2")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model, _ = load_model(
            str(Path(checkpoint).resolve()),
            device="cuda",
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        self.processor = get_processor(self.model.tokenizer, self.model.config)
        if batch_vision:
            from .vision_sdpa import batch_vision as group_vision_frames

            group_vision_frames(self.model)
        if accel != "off":
            self.acceleration = enable_acceleration(self.model, AccelConfig(mode=accel))
            if self.acceleration.skipped:
                raise RuntimeError(str(self.acceleration.skipped))
        self.settings = dict(
            seed=seed,
            top_p=0.98,
            top_k=None,
            temperature=0.6,
            num_traj_sets=1,
            num_traj_samples=1,
            max_generation_length=256,
            diffusion_kwargs={"inference_step": 10},
        )
        self.last_metrics = {}

    def prepare(self, data: dict) -> dict:
        # Same code path as prepare_model_inputs, but keep the checkpoint processor resident.
        from alpamayo2_edge.helper import _tokenize_messages, create_messages

        messages = create_messages(data, self.model.config)
        return {
            "tokenized_data": _tokenize_messages(
                messages, self.processor, include_closed_thinking=True
            ),
            "ego_history_xyz": data["ego_history_xyz"].reshape(1, 1, POSE_COUNT, 3),
            "ego_history_rot": data["ego_history_rot"].reshape(1, 1, POSE_COUNT, 3, 3),
        }

    def predict(self, observation: Observation) -> Prediction:
        return self.predict_data(pack_sample(observation))

    def answer(
        self,
        images: dict[str, np.ndarray],
        timestamps: np.ndarray,
        question: str,
        max_tokens: int = 128,
    ) -> str:
        """VQA for offline or stationary supervision. Never supplies driving commands."""
        import torch
        from alpamayo2_edge.helper import prepare_vqa_inputs, to_device
        from alpamayo2_edge.text_tasks import generate_vqa_answer

        if (
            not question.strip()
            or len(question) > 512
            or "<|" in question
            or not 1 <= max_tokens <= 512
        ):
            raise ValueError("Question ou longueur de réponse invalide")
        raw = pack_vqa(images, timestamps)
        with torch.inference_mode():
            inputs = prepare_vqa_inputs(raw, self.model.config, self.model.tokenizer, question)
            with torch.autocast("cuda", dtype=self.model.dtype):
                return generate_vqa_answer(
                    self.model, to_device(inputs, "cuda"), max_new_tokens=max_tokens
                )

    def predict_data(self, data: dict, *, reference=False) -> Prediction:
        """Use reference=True to exercise NVIDIA's unmodified input preparation."""
        import torch
        from alpamayo2_edge.helper import prepare_model_inputs, to_device
        from alpamayo2_edge.inference import predict, validate_predictions

        started = perf_counter()
        try:
            with torch.inference_mode():
                prepared = (
                    prepare_model_inputs(data, self.model.config, self.model.tokenizer)
                    if reference
                    else self.prepare(data)
                )
                prepared = to_device(prepared, device="cuda")
                processing = perf_counter()
                xyz, rot, extra = predict(self.model, prepared, self.settings, "cuda")
                validate_predictions(xyz, rot, 1, 1)
                points = xyz[0, 0, 0].float().cpu().numpy()
                self.last_metrics = {
                    "prepare_ms": (processing - started) * 1000,
                    "inference_ms": (perf_counter() - processing) * 1000,
                    "prompt_tokens": prepared["tokenized_data"]["input_ids"].shape[-1],
                    "generated_tokens": int((extra["generated_ids"] >= 0).sum().item()),
                    "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                    "reserved_mib": torch.cuda.memory_reserved() / 2**20,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                }
                return Prediction(points, str(extra["cot"][0, 0, 0]))
        except torch.cuda.OutOfMemoryError:
            self.last_metrics = {}
            torch.cuda.empty_cache()
            raise
