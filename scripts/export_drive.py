"""Export an Apex replay or a selected interval with synchronized telemetry."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from time import monotonic

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apex import replays  # noqa: E402
from apex.clip import FPS, HEIGHT, WIDTH, Clip  # noqa: E402
from apex.exports import output_file  # noqa: E402


class Cancelled(Exception):
    pass


def export(run, view="wide", fps=FPS, start=0.0, end=None, *, job=None, progress=None, cancel=None):
    if view not in replays.NAMES:
        raise ValueError("Caméra inconnue")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg est introuvable sur ce PC")
    cv2.setNumThreads(1)
    folder = replays.directory_for(run)
    clip = Clip(folder, view, start, end, fps)
    if job is not None:
        path = output_file(folder, view, start, end, job)
        path.parent.mkdir(exist_ok=True)
    elif not start and end is None:
        path = folder / f"{view}.mp4"
    else:
        path = folder / f"{view}-{round(start * 1000)}-{round(clip.end * 1000)}.mp4"
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Emplacement du clip invalide")
    if cancel is not None and cancel.is_set():
        raise Cancelled
    if progress:
        progress(0, clip.count)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial.mp4", delete=False) as f:
        temp = Path(f.name)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        last = monotonic()
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr,
            creationflags=flags,
        ) as video:
            try:
                for index in range(clip.count):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled
                    video.stdin.write(clip.render(index).tobytes())
                    if progress and monotonic() - last >= 0.35:
                        last = monotonic()
                        progress(index + 1, clip.count)
            finally:
                video.stdin.close()
            if video.wait():
                raise RuntimeError("Échec du codage H.264")
        if not clip.decoded:
            raise ValueError("Aucune image lisible dans cet extrait")
        if cancel is not None and cancel.is_set():
            raise Cancelled
        temp.replace(path)
        if progress:
            progress(clip.count, clip.count)
        return path
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--view", choices=replays.NAMES, default="wide")
    parser.add_argument(
        "--start", type=float, default=0.0, help="Début en secondes depuis le premier relevé"
    )
    parser.add_argument("--end", type=float, help="Fin en secondes depuis le premier relevé")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    cancel = threading.Event()

    def watch():
        try:
            os.read(0, 1)
        finally:
            cancel.set()

    def progress(done, total):
        print(json.dumps(dict(done=done, total=total)), flush=True)

    if args.job:
        if args.end is None:
            parser.error("Horodatage de fin manquant")
        threading.Thread(target=watch, daemon=True, name="export-cancel").start()
    try:
        path = export(
            args.run,
            args.view,
            start=args.start,
            end=args.end,
            job=args.job,
            progress=progress if args.job else None,
            cancel=cancel,
        )
    except Cancelled:
        return 2
    except Exception as exc:
        if not args.job:
            raise
        message = (
            str(exc) if isinstance(exc, (ValueError, RuntimeError)) else "Échec de l’export MP4"
        )
        print(json.dumps(dict(error=message)), flush=True)
        return 1
    if not args.job:
        print(path, path.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
