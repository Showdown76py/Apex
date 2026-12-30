"""Dashboard annotations from static map geometry and the wide RGB camera."""

import json
from pathlib import Path

import numpy as np

SIGNAL_MAP_DIR = Path(__file__).resolve().parents[1] / "configs" / "maps"


class VisualSignals:
    def __init__(self, cfg):
        self.observed = {}
        level = cfg.get("beam", {}).get("level")
        self.features = cfg.get("road_features", []) if level == cfg.get("feature_level") else []
        if cfg.get("signal_map"):
            if not level or not level.replace("_", "").isalnum():
                raise ValueError("Nom de carte invalide")
            path = SIGNAL_MAP_DIR / f"{level}.json"
            # Local surveys are optional. A supplied survey must match the level.
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["level"] != level:
                    raise ValueError("Carte de signalisation incompatible")
                self.features = data["features"]
        self.positions = np.asarray([f["pos"] for f in self.features])
        self.directions = np.asarray([f["dir"] for f in self.features])
        self.mount = cfg.get("beam", {}).get("spring_mount", (1.85, 0.0, 1.65))
        self.current = None
        self.last = self.confirmed_t = -np.inf
        self.greens = 0
        self.action = "unknown"
        self.last_box = {}

    def ahead(self, pose):
        if not self.features:
            return None
        x, y, z = pose.local(self.positions).T
        visible = np.flatnonzero(
            (x > 0)
            & (x < 75.0)
            & (abs(y) < 7.0)
            & (abs(z) < 5.0)
            & (self.directions @ pose.rotation[:2, 0] > 0.72)
        )
        return self.features[visible[x[visible].argmin()]] if visible.size else None

    def observe(self, pose, wide=None):
        f = self.ahead(pose)
        key = f["id"] if f else None
        if key != self.current or pose.t < self.last:
            self.current = key
            self.last = self.confirmed_t = -np.inf
            self.greens = 0
            self.action = "unknown"
            self.last_box = {}
        if not f:
            return {}
        info = dict(id=key, pos=f["pos"])
        if f["kind"] == "stop":
            return dict(info, action="briefStop", source="map")
        if wide is not None and pose.t > self.last and "lamp" in f:
            if pose.t - self.last > 0.2:
                self.greens = 0
            self.last = pose.t
            state, box = classify(whole=wide, local=pose.local(np.asarray(f["lamp"])) - self.mount)
            self.last_box = box
            if state == "go":
                self.greens += 1
                if self.greens >= 3:
                    self.action, self.confirmed_t = "go", pose.t
            else:
                self.greens = 0
                if state in ("stop", "alert"):
                    self.action, self.confirmed_t = state, pose.t
        if pose.t - self.confirmed_t > 0.18:
            self.action = "unknown"
        return dict(info, action=self.action, source="camera", **self.last_box)


def classify(whole, local):
    """Project a mapped signal head, then find the lit slot against the two dark ones."""
    x, y, z = local
    if x < 3 or whole.shape[:2] != (256, 512):
        return "unknown", {}
    scale = 455.0 / x
    cx, cy = 256.0 - scale * y, 151.8 - scale * z
    spacing = 0.32 * scale
    # The three radiometric samples per slot need room to distinguish
    # the lens from neighbouring bulbs and the housing edge.
    if spacing < 3.25 or not (4 < cx < 508 and 2 * spacing < cy < 256 - 2 * spacing):
        return "unknown", {}
    # Small image-space search for camera pitch lag and subpixel alignment.
    row = np.arange(-2, 3) * 0.17 * spacing
    delta = np.arange(-1, 2) * 0.20 * spacing
    xx = np.rint(cx + row[:, None] + delta).astype(int).clip(0, 511)
    yy = np.rint(cy + row[:, None, None] + delta + np.arange(-1, 2)[:, None] * spacing).astype(int)
    patch = whole[yy[:, None, :, :, None], xx[None, :, None, None, :], :3]
    rgb = patch.mean(axis=(3, 4))
    lum = rgb.mean(axis=-1)
    k = lum.argmax(axis=-1)
    lo, mid, hi = np.sort(lum, axis=-1).transpose(2, 0, 1)
    merit = (
        hi
        - mid
        - 0.55 * (lo + mid - 135).clip(0)
        - 6 * (np.abs(np.arange(5) - 2)[:, None] + np.abs(np.arange(5) - 2))
    )
    # The upper edge of the housing can be surrounded by bright blue sky.
    merit[(k == 0) & (rgb[:, :, 0, 2] > rgb[:, :, 0, 0] + 12)] = -1000
    # Colour is evidence in shade. A bright sky through a neighbouring
    # pixel is not a lit green lens. Check the lit slot before maximising.
    red, green, blue = np.take_along_axis(rgb, k[:, :, None, None], axis=2)[:, :, 0, :].transpose(
        2, 0, 1
    )
    warm = (red - green > 12) & (red - blue > 1)
    cool = (green - red > 10) & (blue - red > 4) & (blue - green < 9)
    chromatic = ((k == 0) & warm) | ((k == 2) & cool)
    green_ok = ((green - red >= 3) | (green >= 227)) & (green + 3 >= red) & (blue < green + 9)
    red_ok = ((red - green >= 3) | (red >= 227)) & (red + 4 >= green) & (red + 6 >= blue)
    merit[((k == 2) & ~green_ok) | ((k == 0) & ~red_ok) | ((k == 1) & (red < blue + 8))] = -1000
    merit[chromatic] += 18.0
    candidates = (
        (hi >= np.where(chromatic, 96, 152)) & (mid <= 137) & (hi - mid >= 57) & (merit >= 25)
    )
    # A shift of a pixel can expose the sky beyond the housing. Do not
    # assign a colour if two alignments support opposite indications.
    if np.any(candidates & (k == 0)) and np.any(candidates & (k == 2)):
        return "unknown", {}
    i, j = np.unravel_index(merit.argmax(), merit.shape)
    winner = k[i, j]
    r, g, b = rgb[i, j, winner]
    box = dict(
        uv=[round(float(cx), 1), round(float(cy), 1)],
        spacing=round(float(spacing), 2),
        levels=lum[i, j].round(1).tolist(),
    )
    if not candidates[i, j] or (winner == 2 and (r > g + 14 or b < r - 25)):
        return "unknown", box
    return ("stop", "alert", "go")[winner], box
