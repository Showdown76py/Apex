"""Play optional cockpit cues on the host, independent of browser focus."""

from pathlib import Path
from queue import SimpleQueue
from threading import Thread

from .supervision import Mode


def _play(path: str | Path):
    if not Path(path).is_file():
        return

    import winsound

    # A takeover cue can interrupt an engagement cue.
    winsound.PlaySound(
        str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
    )


class CockpitCues:
    def __init__(self, play=_play):
        self.active = False
        self.queue = SimpleQueue()
        self.thread = Thread(target=self._run, args=(play,), name="cockpit-audio", daemon=True)
        self.thread.start()

    def _run(self, play):
        folder = Path(__file__).with_name("sounds")
        while (name := self.queue.get()) is not None:
            try:
                play(folder / name)
            except (ImportError, OSError, RuntimeError) as exc:
                print(f"Son indisponible · {name} · {exc}", flush=True)

    def update(self, sup, wheel, *, web=False):
        # A replan can interrupt AUTO while the wheel stays engaged.
        ready = sup.planning and (
            web
            or (
                wheel.connected
                and wheel.armed
                and not (sup.wait_follow or wheel.synchronizing or wheel.interlock or wheel.fault)
            )
        )
        self._set(ready and (self.active or sup.mode == Mode.AUTO))

    def _set(self, active):
        if active != self.active:
            self.active = active
            self.queue.put("ap-engage.wav" if active else "ap-disengage.wav")

    def close(self):
        self._set(False)
        self.queue.put(None)
        self.thread.join(timeout=0.5)
