"""Manage local MP4 export jobs and stream the resulting clips."""

import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
from pathlib import Path
from time import monotonic

from . import replays

KEY = re.compile(r"[0-9a-f]{24}")
ACTIVE = {"pending", "rendering", "cancelling"}
CLIP_NAME = re.compile(
    r"Apex-([0-9]{8}-[0-9]{6})-([a-z_]+)-([0-9]{1,13})-([0-9]{1,13})-([0-9a-f]{8})\.mp4"
)


class Busy(RuntimeError):
    pass


def output_file(folder, view, start, end, key):
    if not KEY.fullmatch(key) or view not in replays.NAMES:
        raise ValueError("Identifiant de clip invalide")
    target = folder / "clips"
    if not target.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Dossier d’export invalide")
    name = f"Apex-{folder.name[:15]}-{view}-{round(start * 1000)}-{round(end * 1000)}-{key[:8]}.mp4"
    return target / name


def parse_clip(body):
    if not isinstance(body, dict):
        raise ValueError("Extrait invalide")
    run, view, start, end = (body.get(k) for k in ("run", "view", "start", "end"))
    if not isinstance(run, str) or not replays.ID.fullmatch(run) or view not in replays.NAMES:
        raise ValueError("Trajet ou caméra invalide")
    if (
        not all(type(v) in (float, int) and 0 <= v < 1e9 and math.isfinite(v) for v in (start, end))
        or start >= end
    ):
        raise ValueError("Le début doit précéder la fin")
    folder = replays.directory_for(run)
    log = folder / "drive.jsonl"
    if not replays.safe(folder, log):
        raise ValueError("Trajet introuvable")
    return run, view, start, end, log.stat().st_size


def _saved_clips(run):
    """Yield complete exports matching this drive's generated filenames."""
    folder = replays.directory_for(run)
    root = folder / "clips"
    if not root.is_dir() or not root.resolve().is_relative_to(folder.resolve()):
        return
    for path in root.glob("Apex-*.mp4"):
        match = CLIP_NAME.fullmatch(path.name)
        if not match:
            continue
        stamp, view, start_ms, end_ms, prefix = match.groups()
        start, end = int(start_ms) / 1000, int(end_ms) / 1000
        if stamp != run[:15] or view not in replays.NAMES or start >= end:
            continue
        try:
            if not replays.safe(folder, path):
                continue
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size:
            yield stat.st_mtime_ns, path.name, stat.st_size, view, start, end, prefix


class ExportService:
    """Run a single encoder and share duplicate requests between clients."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.active = self.worker = self.process = None
        self.closed = False

    def start(self, body):
        spec = parse_clip(body)
        run, view, start, end, _ = spec
        with self.lock:
            if self.closed:
                raise Busy("Serveur en fermeture")
            for key, job in reversed(self.jobs.items()):
                if job["spec"] == spec and (
                    job["status"] in ACTIVE
                    or (job["status"] == "ready" and self._file(job).is_file())
                ):
                    return self._public(job)
            if self.active:
                raise Busy("Un autre export est déjà en cours")
            key = secrets.token_hex(12)
            created = monotonic()
            job = dict(
                id=key,
                run=run,
                view=view,
                start=start,
                end=end,
                status="pending",
                done=0,
                total=0,
                error="",
                spec=spec,
                created=created,
            )
            self.jobs[key] = job
            self.active = key
            self.worker = threading.Thread(
                target=self._encode, args=(job,), name="replay-mp4", daemon=True
            )
            self.worker.start()
            return self._public(job)

    @staticmethod
    def _file(job):
        return output_file(
            replays.directory_for(job["run"]), job["view"], job["start"], job["end"], job["id"]
        )

    @staticmethod
    def _public(job):
        return {k: v for k, v in job.items() if k not in ("spec", "created")}

    def status(self, key=None):
        with self.lock:
            if key is not None:
                return self._public(self.jobs[key])
            return [self._public(self.jobs[k]) for k in list(self.jobs)[-12:][::-1]]

    def history(self, run):
        """Restore download IDs after a restart without caching stale renders."""
        files = sorted(_saved_clips(run), reverse=True)
        with self.lock:
            by_name = {
                j.get("filename"): j
                for j in self.jobs.values()
                if j["run"] == run and j["status"] == "ready"
            }
            pending = self.jobs.get(self.active)
            result = [self._public(pending)] if pending else []
            for _, name, size, view, a, b, prefix in files:
                if pending and pending["run"] == run and pending["id"].startswith(prefix):
                    continue
                job = by_name.get(name)
                if job is None:
                    key = prefix + secrets.token_hex(8)
                    job = dict(
                        id=key,
                        run=run,
                        view=view,
                        start=a,
                        end=b,
                        status="ready",
                        filename=name,
                        size=size,
                        error="",
                        spec=None,
                    )
                    if self._file(job).name != name:
                        continue
                    self.jobs[key] = job
                result.append(self._public(job))
            return result

    def download(self, key):
        with self.lock:
            job = self.jobs[key]
            if job["status"] != "ready":
                raise KeyError(key)
            path = self._file(job)
        if not replays.safe(replays.directory_for(job["run"]), path):
            raise KeyError(key)
        return path

    def cancel(self, key):
        with self.lock:
            job = self.jobs[key]
            if job["status"] in ("pending", "rendering"):
                job["status"] = "cancelling"
                if self.process is not None:
                    # The encoder watches stdin for EOF.
                    self.process.stdin.close()
            return self._public(job)

    def close(self):
        with self.lock:
            self.closed = True
            active = self.active
        if active:
            self.cancel(active)
            self.worker.join(2.0)

    def _encode(self, job):
        args = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "scripts.export_drive",
            job["run"],
            "--view",
            job["view"],
            "--start",
            str(job["start"]),
            "--end",
            str(job["end"]),
            "--job",
            job["id"],
        ]
        flags = (
            (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            if os.name == "nt"
            else 0
        )
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        error = "Le codage MP4 a échoué"
        size = 0
        try:
            path = self._file(job)
            with subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                creationflags=flags,
            ) as child:
                with self.lock:
                    self.process = child
                    if job["status"] == "cancelling":
                        child.stdin.close()
                for line in child.stdout:
                    try:
                        info = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(info, dict):
                        continue
                    if info.get("error"):
                        error = str(info["error"])[:230]
                    if "done" in info and "total" in info:
                        with self.lock:
                            if job["status"] != "cancelling":
                                job.update(
                                    status="rendering", done=info["done"], total=info["total"]
                                )
                if child.wait() == 0 and path.is_file():
                    size = path.stat().st_size
        except (OSError, ValueError) as exc:
            error = f"Export indisponible ({type(exc).__name__})"
        finally:
            with self.lock:
                self.process = self.active = None
                if size:
                    job.update(
                        status="ready",
                        done=job["total"],
                        size=size,
                        filename=path.name,
                        elapsed=round(monotonic() - job["created"], 2),
                    )
                elif job["status"] == "cancelling":
                    job.update(status="cancelled")
                else:
                    job.update(status="error", error=error)


def byte_range(header, size):
    """Single HTTP range, expressed as an inclusive pair of file offsets."""
    if header is None:
        return 0, size - 1
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", header.strip())
    if not match or not any(match.groups()):
        raise ValueError("Invalid byte range")
    start, end = match.groups()
    if not start:
        a, b = max(size - int(end), 0), size - 1
    else:
        a, b = int(start), min(size - 1, int(end) if end else size - 1)
    if a < 0 or a > b or a >= size:
        raise ValueError("Outside video")
    return a, b


def stream(handler, path, *, inline=False, head=False):
    """Serve the MP4 incrementally. Browser seeking must not load it all."""
    with path.open("rb") as media:
        size = os.fstat(media.fileno()).st_size
        request = handler.headers.get("Range")
        try:
            a, b = byte_range(request, size)
        except ValueError:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        handler.send_response(206 if request else 200)
        if request:
            handler.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        mode = "inline" if inline else "attachment"
        handler.send_header("Content-Disposition", f'{mode}; filename="{path.name}"')
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Cache-Control", "private, max-age=3600")
        handler.send_header("Content-Length", str(b - a + 1))
        handler.end_headers()
        if head:
            return
        media.seek(a)
        remaining = b - a + 1
        while remaining:
            block = media.read(min(remaining, 256 * 1024))
            if not block:
                handler.close_connection = True
                return
            handler.wfile.write(block)
            remaining -= len(block)
