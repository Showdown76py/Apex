"""Answer questions about a single image in a separate CPU process."""

import os
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Full
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / ".artifacts/Qwen3.5-0.8B"
SYSTEM_PROMPT = (
    "You are a read-only observer in a driving simulator. Reply in the user's language in at most "
    "two short sentences. Describe only visible evidence. Distinguish hypotheses from facts. "
    "If uncertain, say so. No control commands. You cannot see Springbok's internal reasoning."
)


def _load_model():
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        CHECKPOINT, local_files_only=True, use_safetensors=True, dtype=torch.float32
    ).eval()
    return model, processor


def _answer(model, processor, query, context, image):
    import torch
    from PIL import Image

    content = [
        {"type": "image", "image": Image.fromarray(image)},
        {"type": "text", "text": context + "\n" + query},
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    return processor.decode(outputs[0, prompt_length:], skip_special_tokens=True).strip()


def worker(requests, responses):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    if os.name == "nt":
        import ctypes

        below_normal_priority = 0x4000
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), below_normal_priority)
    model = None
    while (item := requests.get()) is not None:
        stamp, query, context, image = item
        start = perf_counter()
        try:
            if model is None:
                model, processor = _load_model()
            loaded = perf_counter()
            answer = _answer(model, processor, query, context, image)
            responses.put(
                (stamp, query, answer, round(loaded - start, 3), round(perf_counter() - loaded, 3))
            )
        except Exception as exc:
            responses.put((stamp, query, "Assistant indisponible : " + str(exc)[:240], 0, 0))
        finally:
            del item, image


class Observer:
    """Keep one request in flight so a slow answer cannot build up a backlog."""

    def __init__(self):
        context = get_context("spawn")
        self.requests = context.Queue(1)
        self.responses = context.Queue(1)
        self.proc = context.Process(
            target=worker, args=(self.requests, self.responses), daemon=True
        )
        self.busy = False
        self.proc.start()

    def ask(self, t, text, context, image):
        if self.busy or not self.proc.is_alive():
            return False
        try:
            self.requests.put_nowait((t, text, context, image))
        except Full:
            return False
        self.busy = True
        return True

    def poll(self):
        try:
            output = self.responses.get_nowait()
        except Empty:
            return None
        self.busy = False
        return output

    def close(self):
        try:
            self.requests.put_nowait(None)
        except Full:
            pass
        self.proc.join(0.5)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(1)
        for q in (self.requests, self.responses):
            q.cancel_join_thread()
            q.close()


if __name__ == "__main__":
    import sys

    import numpy as np

    with np.load(sys.argv[1], allow_pickle=False) as data:
        image = data["wide"]
        stamp = float(data["t"])
    observer = Observer()
    try:
        for query in ("What is visible on the road ahead?", "La route est-elle dégagée ?"):
            observer.ask(stamp, query, "Simulated front view", image)
            print(observer.responses.get(timeout=130), flush=True)
            observer.busy = False
    finally:
        observer.close()
