"""Reproduce the exact openpilot 1.0 source and full Springbok weights."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apex.spring_runtime import (
    CHECKPOINT,
    COMPACT_MODEL,
    COMPACT_SHA256,
    MODEL,
    MODEL_DIR,
    MODEL_SHA256,
    POOLED_MODEL,
    POOLED_SHA256,
    ROOT,
    SOURCE,
    SOURCE_SHA256,
    SOURCE_SIZE,
    _read_slices,
    verify_file,
)

OPENPILOT = ROOT / ".artifacts" / "openpilot"
COMMIT = "8773a6b3f7a92479638e2e97829a10d067f61e27"
REVISION = "579406b426fe1f98066f27a5463522ea980f9087"
URL = (
    f"https://huggingface.co/commaai/openpilot_driving_models/resolve/{REVISION}/"
    f"{CHECKPOINT.split('/', 2)[2]}/{SOURCE.name}"
)


def sources(offline: bool):
    if not OPENPILOT.exists() and not offline:
        OPENPILOT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                "v1.0",
                "https://github.com/commaai/openpilot.git",
                str(OPENPILOT),
            ],
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
            check=True,
        )
    if not (OPENPILOT / ".git").is_dir():
        raise FileNotFoundError(f"openpilot checkout required at {OPENPILOT}")
    git = [
        "git",
        "-c",
        f"safe.directory={OPENPILOT.as_posix()}",
        "-c",
        f"core.excludesFile={os.devnull}",
        "-C",
        str(OPENPILOT),
    ]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise ValueError(f"{OPENPILOT} must be pinned to {COMMIT}")
    subprocess.run(
        git + ["diff", "--quiet", "HEAD", "--", "openpilot/selfdrive/modeld/*.py"], check=True
    )


def download():
    print(f"Downloading Springbok from {URL}", flush=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        path = Path(tmp) / SOURCE.name
        with urlopen(URL, timeout=90) as response, path.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=2**20)
        if path.stat().st_size != SOURCE_SIZE:
            raise ValueError(f"expected {SOURCE_SIZE} ONNX bytes")
        verify_file(path, SOURCE_SHA256)
        path.replace(SOURCE)


def convert():
    import onnx

    graph = onnx.load(SOURCE, load_external_data=False)
    _read_slices({item.key: item.value for item in graph.metadata_props})
    (custom,) = [node for node in graph.graph.node if node.domain]
    if (custom.domain, custom.op_type) != ("org.tinygrad", "Contiguous"):
        raise ValueError("unexpected custom operator")
    # Contiguous is a storage requirement in tinygrad. ONNX tensors carry only values.
    custom.op_type, custom.domain = "Identity", ""
    if graph.opset_import[1].domain != "org.tinygrad":
        raise ValueError("unexpected opset")
    del graph.opset_import[1]
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        path = Path(tmp) / MODEL.name
        onnx.save(graph, path)
        onnx.checker.check_model(str(path))
        verify_file(path, MODEL_SHA256)
        path.replace(MODEL)


def compact_graph(model):
    """Move two fixed sampling operations out of the verified v1.0 graph.

    On the prediction branch the image FIFO is shifted, the new pair
    appended, then slots 0 and 4 gathered for each camera. Supply the
    former slot 1 and new_img directly. Sample the feature FIFO at
    indices 0,4,...,124 before transfer. Keep the original desire subgraph.
    The host's timestamped history already owns the next FIFO entries.
    """
    g = model.graph
    inputs = {x.name: x for x in g.input}
    edges = {k: n for n in g.node for k in n.output}
    replacements = {
        "slice_1": "state_img_q",
        "slice_3": "select",
        "slice_4": "select_1",
        "slice_5": "state_feat_q",
    }
    if len(g.node) != 837 or any(
        edges[key].op_type != "Slice" or edges[key].input[0] != value
        for key, value in replacements.items()
    ):
        raise ValueError("Unexpected Springbok queue layout")
    inputs["state_img_q"].type.tensor_type.shape.dim[1].dim_value = 1
    inputs["state_feat_q"].type.tensor_type.shape.dim[0].dim_value = 32
    # Retain exactly the prediction's ancestors in their original order.
    # No learned initializer or arithmetic on these tensors is changed.
    for i in reversed(range(len(g.output))):
        if g.output[i].name != "outputs":
            del g.output[i]
    required = {"outputs"}
    for i in reversed(range(len(g.node))):
        node = g.node[i]
        if required.isdisjoint(node.output):
            del g.node[i]
            continue
        for j, key in enumerate(node.input):
            if key in replacements:
                node.input[j] = replacements[key]
        required.update(node.input)
    if not required.issuperset(inputs):
        raise ValueError("Missing input after projecting Springbok")
    del g.value_info[:]
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in required:
            del g.initializer[i]
    return model


def gpu_graph(model):
    """Supply the 33 pooled desire pulses as one input before GPU transfer."""
    g = model.graph
    inputs = {x.name: x for x in g.input}
    nodes = {k: n for n in g.node for k in n.output}
    steps = {
        "amax": ("ReduceMax", "view_1"),
        "view_1": ("Reshape", "next_state_desire_q"),
        "next_state_desire_q": ("Concat", "slice_2"),
        "slice_2": ("Slice", "state_desire_q"),
        "view": ("Reshape", "desire"),
    }
    if any((nodes[k].op_type, nodes[k].input[0]) != v for k, v in steps.items()):
        raise ValueError("Unexpected Springbok desire layout")
    if nodes["next_state_desire_q"].input[1] != "view":
        raise ValueError("Unexpected desire insertion")
    pooled = inputs["state_desire_q"]
    pooled.name = "amax"
    pooled.type.tensor_type.shape.dim[0].dim_value = 33
    g.input.remove(inputs["desire"])
    for k in steps:
        g.node.remove(nodes[k])
    used = {name for node in g.node for name in node.input}
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in used:
            del g.initializer[i]
    return model


def convert_pooled():
    import onnx

    verify_file(COMPACT_MODEL, COMPACT_SHA256)
    graph = gpu_graph(onnx.load(COMPACT_MODEL, load_external_data=False))
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        path = Path(tmp) / POOLED_MODEL.name
        onnx.save(graph, path)
        onnx.checker.check_model(str(path))
        verify_file(path, POOLED_SHA256)
        path.replace(POOLED_MODEL)


def convert_compact():
    import onnx

    verify_file(MODEL, MODEL_SHA256)
    graph = compact_graph(onnx.load(MODEL, load_external_data=False))
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        path = Path(tmp) / COMPACT_MODEL.name
        onnx.save(graph, path)
        onnx.checker.check_model(str(path))
        verify_file(path, COMPACT_SHA256)
        path.replace(COMPACT_MODEL)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--offline", action="store_true", help="Use local files without downloading anything."
    )
    cli.add_argument(
        "--sources-only", action="store_true", help="Prepare openpilot without model weights."
    )
    cli.add_argument(
        "--compact",
        action="store_true",
        help="Also project the real-time history before GPU transfer.",
    )
    cli.add_argument(
        "--pooled",
        action="store_true",
        help="Include the compact model with host-side desire pooling.",
    )
    args = cli.parse_args(argv)
    if args.sources_only and (args.compact or args.pooled):
        cli.error("--sources-only cannot be combined with --compact or --pooled")
    sources(args.offline)
    if args.sources_only:
        print(f"openpilot {COMMIT}")
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists() and not args.offline:
        download()
    verify_file(SOURCE, SOURCE_SHA256)
    if not MODEL.exists():
        convert()
    verify_file(MODEL, MODEL_SHA256)
    if args.compact or args.pooled:
        if not COMPACT_MODEL.exists():
            convert_compact()
        verify_file(COMPACT_MODEL, COMPACT_SHA256)
        print(f"{COMPACT_SHA256}  {COMPACT_MODEL}")
    if args.pooled:
        if not POOLED_MODEL.exists():
            convert_pooled()
        verify_file(POOLED_MODEL, POOLED_SHA256)
        print(f"{POOLED_SHA256}  {POOLED_MODEL}")
    print(
        f"openpilot {COMMIT}\nSpringbok {CHECKPOINT}\n{SOURCE_SHA256}  {SOURCE}\n{MODEL_SHA256}  {MODEL}"
    )


if __name__ == "__main__":
    main()
