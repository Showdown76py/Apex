"""Questionner Alpamayo hors conduite à partir des 24 images d'une capture VQA."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from apex.model import CAMERAS, Alpamayo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("question")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as data:
        if "timestamps" not in data:
            parser.error("Une capture vqa.npz à 24 images est requise")
        stamps = data["timestamps"]
        images = {name: data[name] for name in CAMERAS.values()}
    model = Alpamayo()
    start = perf_counter()
    answer = model.answer(images, stamps, args.question, args.max_tokens)
    print(f"Alpamayo 2 Edge · VQA · t={stamps[-1]:.3f}s · {perf_counter() - start:.2f}s")
    print(answer)


if __name__ == "__main__":
    main()
