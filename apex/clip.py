"""Render replay video frames from synchronized camera images and telemetry."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import clip_art, replays

WIDTH, HEIGHT, FPS = 1280, 720, 20
PAPER, PANEL, INK, SOFT = "#fbfcfd", "#f0f3f6", "#161c23", "#647181"
MINT, GOLD, CORAL, BLUE = "#12936c", "#b36b11", "#dc4749", "#2372ed"
GRID, LINE = "#e3e8ed", "#dce2e9"
CAMERAS = {
    "wide": "Avant large",
    "narrow": "Avant étroit",
    "front_wide": "Avant",
    "front_tele": "Téléobjectif",
    "cross_left": "Latérale gauche",
    "cross_right": "Latérale droite",
    "rear_left": "Arrière gauche",
    "rear_right": "Arrière droite",
}
SIGNALS = {
    "stop": ("Feu rouge", CORAL),
    "go": ("Feu vert", MINT),
    "alert": ("Feu orange", GOLD),
    "briefStop": ("Stop", CORAL),
    "unknown": ("Feu incertain", SOFT),
}


@lru_cache(28)
def font(size, bold=False):
    for name in (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def stamp(seconds):
    m, s = divmod(round(max(seconds, 0.0) * 100), 6000)
    return f"{m:02d}:{s // 100:02d},{s % 100:02d}"


def interval(duration, start, end, fps=FPS):
    """Use seconds relative to the first replay tick. End is exclusive."""
    if end is None:
        end = duration
    if not all(type(v) in (float, int) and isfinite(v) for v in (duration, start, end, fps)):
        raise ValueError("Temps ou cadence invalide")
    if fps <= 0 or not 0 <= start < end <= duration + 0.001 or start >= duration:
        raise ValueError("Choisis un début avant la fin, dans les limites de l’essai")
    end = min(duration, end)
    return start, end, max(1, round((end - start) * fps))


def label(g, x, y, text, size=18, color=INK, bold=False, anchor="lm", limit=None):
    f = font(size, bold)
    text = str(text).replace("\n", " ")
    if limit is not None and f.getlength(text) > limit:
        text = text[: max(1, round(len(text) * limit / f.getlength(text)))]
        while text and f.getlength(text + "…") > limit:
            text = text[:-1]
        text += "…"
    g.text((x, y), text, font=f, fill=color, anchor=anchor)


def distance(metres):
    return f"{metres / 1000:.2f} km".replace(".", ",") if metres >= 1000 else f"{metres:.0f} m"


def bearing(s):
    f = np.array(s["dir"][:2], dtype=float)
    return f / max(0.001, np.linalg.norm(f))


def pointlist(points):
    return list(map(tuple, np.rint(points).astype(int).tolist()))


def dotted(g, points, width, on=10.0, period=17.0):
    """Space the dashes by arc length, including across irregular samples."""
    if len(points) < 2:
        return
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if not 0.0 < cumulative[-1] < 1e5:
        return
    starts = np.arange(0.0, cumulative[-1], period)
    at = np.column_stack((starts, np.minimum(starts + on, cumulative[-1]))).ravel()
    lines = np.stack([np.interp(at, cumulative, c) for c in points.T], 1).reshape(-1, 4)
    for line in np.rint(lines).astype(int).tolist():
        g.line(line, fill=PAPER, width=width + 3)
        g.line(line, fill=INK, width=width)


def text_status(s):
    status = s.get("status", "")
    return "" if status in ("Suivi de la trajectoire", s["mode"]) else status


class Clip:
    """One bounded interval. Cache static artwork and the most recent image."""

    def __init__(self, folder, view, start=0.0, end=None, fps=FPS):
        self.folder = folder
        self.view = view
        self.shots = replays.frames(folder).get(view)
        if not self.shots:
            raise ValueError("Cette caméra ne contient aucune image")
        self.images = sorted(self.shots)
        self.data = replays.timeline(folder)
        self.ticks = self.data["ticks"]
        self.t = np.array([s["t"] for s in self.ticks], float)
        elapsed = np.diff(self.t)
        if not np.isfinite(self.t).all() or np.any(elapsed < 0):
            raise ValueError("Horloge du replay incohérente")
        self.t0 = self.t[0].item()
        self.start, self.end, self.count = interval(self.data["end"] - self.t0, start, end, fps)
        self.fps = fps
        self.begin = self.t0 + self.start
        self.limit = self.t0 + self.end
        self.first = max(0, bisect_right(self.t, self.begin + 1e-6) - 1)
        self.last = min(len(self.t), max(self.first + 1, bisect_right(self.t, self.limit + 1e-6)))
        self.positions = np.array([s["pos"][:2] for s in self.ticks])
        step = np.linalg.norm(np.diff(self.positions, axis=0), axis=1)
        self.breaks = np.r_[False, (step > 1.0 + 80.0 * elapsed) | (elapsed > 0.55)]
        for note in self.data["notes"]:
            if note["kind"] == "interruption":
                j = bisect_left(self.t, note["t"])
                if j < len(self.t):
                    self.breaks[j] = True
        self.cuts = np.flatnonzero(self.breaks)
        self.travel = np.cumsum(np.where(self.breaks, 0.0, np.r_[0.0, step]))
        self.plans = sorted(self.data["plans"], key=lambda p: p["t"])
        self.ready = [p["t"] for p in self.plans]
        self.last_shot = self.camera = None
        self.decoded = 0
        self.template = self._template()

    def _template(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        g = ImageDraw.Draw(image)
        g.rectangle((0, 0, 879, 439), fill="#1e2228")
        g.rectangle((880, 0, 1279, 439), fill=PANEL)
        g.line((0, 440, 1279, 440), fill="#d8dde3", width=1)
        g.line((36, 680, 1243, 680), fill=LINE, width=4)
        g.rounded_rectangle((36, 463, 41, 476), radius=2, fill=BLUE)
        label(g, 51, 468, "APEX", 15, SOFT, True)
        for x in (267, 589, 921):
            g.line((x, 530, x, 639), fill="#e1e4e9", width=1)
        path = self.positions[self.first : self.last]
        scale = np.min([245, 102] / np.maximum(np.ptp(path, axis=0), 1.0))
        mid = (path.min(axis=0) + path.max(axis=0)) * 0.5
        self.route = (path - mid) * np.array([scale, -scale]) + np.array([1084.0, 571.0])
        prev = self.first
        for hi in [*self.cuts, self.last]:
            if hi <= prev or hi > self.last:
                continue
            points = self.route[prev - self.first : hi - self.first]
            if len(points) > 1:
                g.line(pointlist(points), fill="#adb9c6", width=4, joint="curve")
            prev = hi
        x, y = self.route[-1]
        g.ellipse((x - 5, y - 5, x + 5, y + 5), fill=INK, outline=PAPER, width=2)
        return image

    def _camera(self, t):
        shot = self.images[max(0, bisect_right(self.images, t + 1e-5) - 1)]
        if shot != self.last_shot:
            self.last_shot = shot
            path, index = self.shots[shot]
            self.camera = None
            try:
                if not replays.safe(self.folder, path):
                    raise OSError("Image indisponible")
                raw = replays.jpeg(path, self.view, index)
                src = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if src is None:
                    raise ValueError
                h, w = src.shape[:2]
                ratio = min(880.0 / w, 440.0 / h)
                scaled = cv2.resize(
                    src, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_CUBIC
                )
                self.camera = Image.fromarray(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB))
                self.decoded += 1
            except (OSError, ValueError, KeyError, IndexError, cv2.error):
                pass
        status = "Aperçu" if t < shot - 1e-5 else "Image figée" if t - shot > 0.55 else None
        return self.camera, status

    def _trajectory(self, image, g, i, s, t):
        k = bisect_right(self.ready, t + 1e-5) - 1
        plan = self.plans[k] if k >= 0 else None
        before = bisect_right(self.cuts, i)
        lo = max(self.first, self.cuts[before - 1] if before else 0, bisect_left(self.t, t - 5.0))
        hi = min(
            self.last,
            self.cuts[before] if before < len(self.cuts) else self.last,
            bisect_right(self.t, t + (10.0 if plan and plan.get("action") else 6.4)),
        )
        # Predictions survive trimming but expire at an interruption.
        if not (
            plan
            and plan["points"]
            and t - plan["t"] <= 0.55
            and (not before or plan["t"] >= self.t[self.cuts[before - 1]] - 1e-5)
        ):
            plan = None
        tone = BLUE if plan and plan["valid"] else CORAL if plan else SOFT
        g.line((915, 29, 944, 29), fill=tone, width=4)
        label(
            g,
            954,
            28,
            ("Prévue" if plan["valid"] else "Écartée") if plan else "Sans plan",
            16,
            tone,
            True,
        )
        for cx in (1111, 1125, 1139):
            g.line((cx, 29, cx + 8, 29), fill=INK, width=3)
        label(g, 1158, 28, "Réalisée", 16, INK, True)
        # Work at twice the resolution of the plot for subpixel lane lines.
        w, h = 800, 770
        graph = Image.new("RGB", (w, h), PANEL)
        p = ImageDraw.Draw(graph)
        f = bearing(s)
        a, b = f
        m = np.array([[-b, a], [a, b]])
        origin = self.positions[i]
        offset = np.array([w / 2, h * 0.795])
        ahead = s["ahead_m"]
        step = 5
        q = h * 0.77 / ahead

        def screen(world):
            return offset - (np.asarray(world)[:, :2] - origin) @ m * q

        for n in range(-int(ahead / step) - 1, int(ahead / step) + 2):
            x, y = np.rint(offset + n * step * q).astype(int).tolist()
            p.line((x, 0, x, h), fill=GRID, width=2)
            p.line((0, y, w, y), fill=GRID, width=2)
        if plan:
            info = plan.get("details") or {}
            axes = np.array(plan["rotation"])[:2, :2]
            origin_xy = np.array(plan["origin"])[:2]
            for key, shade in (("edges", "#bac1ca"), ("lanes", "#a0abb8")):
                for n, ys in enumerate(info.get(key) or []):
                    if key == "lanes" and (
                        n >= len(info.get("probs", [])) or info["probs"][n] < 0.4
                    ):
                        continue
                    xs = info.get("camera_lever", 0.0) + 192.0 * np.linspace(0.0, 1.0, len(ys)) ** 2
                    points = origin_xy + np.column_stack((xs, ys)) @ axes.T
                    if len(points) > 1 and np.isfinite(points).all():
                        p.line(pointlist(screen(points)), fill=shade, width=3, joint="curve")
            path = screen([plan["origin"], *plan["points"]])
            p.line(pointlist(path), fill="#c9ddff", width=24, joint="curve")
            p.line(pointlist(path), fill=tone, width=11, joint="curve")
        dotted(p, screen(self.positions[lo:hi]), 5, 16.0, 27.0)
        x, y = offset
        vehicle = clip_art.car(round(np.clip(q * 2.0, 33.0, 72.0)), s["lamps"])
        graph.paste(vehicle, (int(x - vehicle.width / 2), int(y - vehicle.height * 0.78)), vehicle)
        reduced = cv2.resize(np.asarray(graph), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        image.paste(Image.fromarray(reduced), (880, 55))
        g.line((900, 419, 900 + q * step * 0.5, 419), fill=SOFT, width=2)
        label(g, 900, 405, f"{step} m", 13, SOFT)
        if plan and plan["ms"] is not None:
            label(g, 1255, 414, f"{round(plan['ms'])} ms", 14, SOFT, False, "rm")

    def _status(self, g, s, t, warning):
        tone = BLUE if s["mode"] == "Autonome" else INK
        label(g, 132, 468, s["mode"], 19, tone, True, limit=222)
        note = warning or text_status(s) or CAMERAS[self.view]
        label(g, 356, 468, note, 16, GOLD if warning else SOFT, limit=385)
        signal = SIGNALS.get(s.get("signal"))
        if signal:
            label(g, 897, 468, signal[0], 16, signal[1], True, "rm")
        label(g, 1133, 468, stamp(t - self.t0), 20, INK, True, "rm")
        label(g, 1146, 468, "/  " + stamp(self.end), 17, SOFT)

    @staticmethod
    def _speed(image, g, s):
        speed = round(abs(s["speed"]) * 3.6)
        label(g, 110, 560, speed, 82, INK, False, "mm")
        label(g, 110, 625, "km/h", 18, SOFT, False, "mm")
        for bit, x in ((1, 31), (2, 150)):
            if (s["indicators"] | s["lamps"]) & bit:
                arrow = clip_art.indicator(bit == 2, bool(s["lamps"] & bit))
                image.paste(arrow, (x, 613), arrow)
        target = s.get("target")
        if target is not None:
            g.ellipse((177, 532, 239, 594), outline="#b6c1ce", width=2)
            label(g, 208, 561, round(target * 3.6), 24, BLUE, True, "mm")
            label(g, 208, 616, "Cible", 15, SOFT, False, "mm")

    def _steering(self, image, g, s):
        rim_image = clip_art.wheel(round(s["steer"]) % 360)
        image.paste(rim_image, (299, 516), rim_image)
        rim = s.get("wheel") or {}
        simulated = self.data["virtual_rim"]
        connected = (
            rim.get("virtual") if simulated else not rim.get("virtual") and rim.get("connected")
        )
        second = connected and rim.get("steering_deg") is not None
        row = 537 if second else 570
        label(g, 459, row, "En jeu", 15, SOFT)
        label(g, 459, row + 28, f"{round(s['steer']):+d}°", 27, INK, True)
        if second:
            label(g, 459, 606, "G29 simulé" if simulated else "G29", 15, SOFT)
            label(g, 459, 631, f"{round(rim['steering_deg']):+d}°", 23, INK, True)

    @staticmethod
    def _pedals(g, s):
        left, mid, right = 618, 755, 892
        accel = s["model_accel"]
        if accel is None:
            title, value = "Pédales", f"{abs(s['effort']) * 100:.0f} %"
        else:
            title = "Consigne lissée"
            value = f"{accel:+.2f} m/s²".replace(".", ",").replace("-", "−")
        label(g, left, 530, title, 17, SOFT)
        label(g, right, 530, value, 20, INK, True, "rm")
        g.rounded_rectangle((left, 554, right, 564), radius=5, fill=LINE)
        delta = round((right - mid) * s["effort"])
        if delta:
            start, end = sorted((mid, mid + delta))
            g.rounded_rectangle(
                (start, 554, end, 564),
                radius=min(abs(delta) // 2, 5),
                fill=MINT if delta < 0 else INK,
            )
        g.line((mid, 549, mid, 569), fill="#8a939e", width=2)
        label(g, left, 585, f"Frein {s['brake'] * 100:.0f} %", 16, MINT)
        label(g, right, 585, f"Gaz {s['gas'] * 100:.0f} %", 16, INK, False, "rm")
        if s["manual_gas"]:
            g.rounded_rectangle((left, 608, right, 644), radius=9, fill="#e1edff")
            text = "Pédale bloquée" if s.get("pedal_block") else "Accélérateur manuel"
            label(g, left + 11, 625, text, 16, "#155ac4", True)
            label(g, right - 11, 625, f"{s['manual_gas'] * 100:.0f} %", 17, "#155ac4", True, "rm")
        elif s.get("status") == "Aide au démarrage":
            label(g, left, 625, "Aide au démarrage", 16, BLUE, True)

    def render(self, index):
        t = self.begin + index / self.fps
        i = max(self.first, min(self.last - 1, bisect_right(self.t, t + 1e-5) - 1))
        s = self.ticks[i]
        image = self.template.copy()
        g = ImageDraw.Draw(image)
        camera, warning = self._camera(t)
        if camera is not None:
            image.paste(camera, (440 - camera.width // 2, 220 - camera.height // 2))
        else:
            label(g, 440, 220, "Image indisponible", 20, PAPER, True, "mm")
        self._trajectory(image, g, i, s, t)
        self._status(g, s, t, warning)
        self._speed(image, g, s)
        self._steering(image, g, s)
        self._pedals(g, s)
        x, y = self.route[i - self.first]
        g.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BLUE, outline=PAPER, width=3)
        travelled = distance(self.travel[i] - self.travel[self.first])
        total = distance(self.travel[self.last - 1] - self.travel[self.first])
        label(g, 1084, 646, f"{travelled}  /  {total}", 16, SOFT, False, "mm")
        g.line((36, 680, 36 + round(1207 * (index + 1) / self.count), 680), fill=BLUE, width=4)
        return image
