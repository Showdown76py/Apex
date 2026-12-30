"""Stepped simulation, vehicle telemetry and camera capture for BeamNG.tech 0.41."""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .beam_lua import (
    CHECK_BINDINGS,
    CHECK_SCENARIO,
)
from .beam_lua import CLOSE_SPRING_STEP as _CLOSE_SPRING_STEP
from .beam_lua import COLLECT_RGB as _COLLECT_RGB
from .beam_lua import SPRING_RGB as _SPRING_RGB
from .beam_lua import SPRING_STEP as _SPRING_STEP
from .beam_lua import VEHICLE_SETUP as _SETUP
from .wheel import button_ids


@dataclass(frozen=True)
class Telemetry:
    t: float
    pos: tuple[float, float, float]  # world, below rear axle at tyre contact height
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    vel: tuple[float, float, float]
    steering_deg: float  # simulated steering wheel, left positive
    damage: float
    throttle: float = 0.0
    brake: float = 0.0
    gear: float = 0.0
    reset_id: int = 0
    indicators: int = 0  # Switches, bit 0 left and bit 1 right
    lamps: int = 0  # Actual light pulses, same bit order
    horn: bool = False

    @classmethod
    def from_lua(cls, raw: str) -> Telemetry:
        """Decode apexBridge.read(), including packets without lights and horn."""
        fields = _numbers(raw, 19 if raw.count(",") == 18 else 22)
        indicators, lamps, horn = fields[19:] or (0, 0, False)
        return cls(
            t=fields[0],
            pos=fields[1:4],
            forward=fields[4:7],
            up=fields[7:10],
            vel=fields[10:13],
            steering_deg=fields[13],
            damage=fields[14],
            throttle=fields[15],
            brake=fields[16],
            gear=fields[17],
            reset_id=int(fields[18]),
            indicators=int(indicators),
            lamps=int(lamps),
            horn=bool(horn),
        )


# CARLA's public Alpamayo rig, PhysicalAI validation sample. x/y/z (FLU),
# yaw left, pitch up, roll right-side-up and horizontal FoV in degrees.
# BeamNG is rectilinear, so this approximates the wide-angle lens projection.
RIG = {
    "front_wide": (1.696904, -0.010188, 1.435701, -0.489230, -0.443195, -0.155228, 120),
    "front_tele": (1.667030, 0.073855, 1.443884, -0.872023, 0.575408, 0.244831, 30),
    "cross_left": (2.472564, 0.937820, 0.917814, 66.083303, -0.909268, 0.289044, 120),
    "cross_right": (2.478202, -0.954542, 0.928658, -66.837341, 1.410818, 0.175652, 120),
    "rear_left": (2.028755, 1.039446, 0.885386, 151.680637, -3.134268, -0.666026, 70),
    "rear_right": (2.007933, -1.005456, 0.896404, -162.200838, -1.211118, -0.535919, 70),
}

# openpilot/common/transformations/model.py, calibrated model coordinates.
# Two coaxial rectilinear images. Keep enough vertical margin to move the
# principal point to cy=47.6 and 151.8 without filling the road with padding.
SPRING_FOCALS = {"narrow": 910.0, "wide": 455.0}
SPRING_SIZE = (512, 420)
SPRING_COMBINED = (1024, 608)


def spring_rig(cfg):
    mounting = tuple(map(float, cfg.get("spring_mount", (1.85, 0.0, 1.65))))
    if len(mounting) != 3 or not all(map(math.isfinite, mounting)):
        raise ValueError("Position FLU des caméras Springbok invalide")
    combined = cfg.get("spring_single", False)
    width = SPRING_COMBINED[0] if combined else SPRING_SIZE[0]
    focal = {"combined": 910.0} if combined else SPRING_FOCALS
    return {
        name: (*mounting, 0.0, 0.0, 0.0, math.degrees(2 * math.atan(width / (2 * f))))
        for name, f in focal.items()
    }


def spring_crops(rgba, *, scale=1, integrate=False):
    """Extract both views from one exposure after reducing any supersampling."""
    import cv2

    width, height = SPRING_COMBINED
    if (
        scale not in (1, 1.5, 2)
        or rgba.dtype != np.uint8
        or rgba.ndim != 3
        or rgba.shape[:2] != (height * scale, width * scale)
        or rgba.shape[2] not in (3, 4)
    ):
        raise ValueError("Taille de la caméra combinée Springbok invalide")
    if scale != 1:
        rgba = cv2.resize(rgba, SPRING_COMBINED, interpolation=cv2.INTER_AREA)
    # K_big K_model^-1 gives (x+256, y+256.4) and (2x, 2y+0.4).
    # tinygrad compile_warp.py rounds the floating coordinates before indexing.
    narrow = rgba[256:512, 256:768]
    wide = cv2.resize(
        rgba[:512], (512, 256), interpolation=cv2.INTER_AREA if integrate else cv2.INTER_NEAREST
    )
    if rgba.shape[2] == 4:
        narrow = cv2.cvtColor(narrow, cv2.COLOR_RGBA2RGB)
        wide = cv2.cvtColor(wide, cv2.COLOR_RGBA2RGB)
    return {"narrow": np.ascontiguousarray(narrow), "wide": wide}


SPAWNS = {
    "west_coast_usa": ((-717.121, 101, 118.675), (0, 0, 0.3826834, 0.9238795)),
    "east_coast_usa": ((-426.68, -43.59, 31.11), (0, 0, 1, 0)),
    "gridmap_v2": ((0, 0, 1), (0, 0, 1, 0)),
    "tech_ground": ((0, 0, 1), (0, 0, 1, 0)),
}


def camera_args(calibration, origin, resolution):
    x, y, z, yaw, pitch, roll, hfov = calibration
    width, height = resolution
    a, b, r = map(math.radians, (yaw, pitch, roll))
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cr, sr = math.cos(r), math.sin(r)
    # JBeam axes point left, backwards and up. Cameras use the vehicle
    # origin, while getNodePosition measures from the reference node.
    return dict(
        pos=(origin[0] + y, origin[1] - x, origin[2] + z),
        dir=(sa * cb, -ca * cb, sb),
        up=(ca * sr - sa * sb * cr, sa * sr + ca * sb * cr, cb * cr),
        resolution=resolution,
        field_of_view_y=math.degrees(
            2 * math.atan(math.tan(math.radians(hfov / 2)) * height / width)
        ),
    )


def _numbers(value, count):
    data = tuple(map(float, value.split(",")))
    if len(data) != count or not all(map(math.isfinite, data)):
        raise ValueError(f"Télémétrie BeamNG invalide ({count} nombres attendus)")
    return data


def _drive_args(steering, throttle, brake) -> str | None:
    """Encode BeamNG's steering sign and give braking priority over throttle."""
    if not (-1 <= steering <= 1 and 0 <= throttle <= 1 and 0 <= brake <= 1):
        return None
    throttle = 0.0 if brake > 0 else throttle
    return f"{-float(steering):.8f},{float(throttle):.8f},{float(brake):.8f}"


def _wheel_diff(home, cfg):
    protected = {f"button{i}" for i in button_ids(cfg)}
    rotation = float(cfg.get("rotation_deg", 900))
    if not 180 <= rotation <= 900:
        raise ValueError("Rotation du G29 hors plage")
    original = Path(home) / "settings/inputmaps/c24f046d.json"
    defaults = json.loads(original.read_text(encoding="utf-8-sig"))["bindings"]
    removed = [
        {"control": b["control"], "action": b["action"]}
        for b in defaults
        if b["control"] in protected
    ]
    return {
        "version": 1,
        "apexG29": True,
        "bindings": [
            {
                "control": "xaxis",
                "action": "steering",
                "angle": rotation,
                "lockType": 3,
                "isForceEnabled": False,
                "useLogitechSDK": False,
                "ffb": {
                    "forceCoef": 0,
                    "softlockForce": 0,
                    "isVibrationEnabled": False,
                    "enableThrottleForceFeedback": False,
                    "enableBrakeForceFeedback": False,
                },
            }
        ],
        "removed": removed,
    }


_LEGACY_DIFF = {
    "version": 1,
    "bindings": [
        {
            "control": "xaxis",
            "action": "steering",
            "angle": 900,
            "isForceEnabled": False,
            "useLogitechSDK": False,
        }
    ],
    "removed": [
        {"control": f"button{i}", "action": action}
        for i, action in [
            (7, "look_back"),
            (7, "cui_subtab_r"),
            (10, "switch_camera_next"),
            (11, "center_camera"),
        ]
    ],
}


def prepare_profile(user, home=None, wheel_cfg=None):
    """Disable native wheel output in the isolated BeamNG profile."""
    root = Path(user).resolve()
    project = Path(__file__).resolve().parents[1]
    home = Path(
        home or os.getenv("BNG_HOME") or project / ".artifacts/BeamNG.tech.v0.41.0.0"
    ).resolve()
    if not root.is_relative_to(project / ".artifacts") or root.is_relative_to(home):
        raise ValueError("Le profil BeamNG isolé doit être dans .artifacts")
    diff = _wheel_diff(home, wheel_cfg or {})
    pending = []
    for location in (root, root / "current", root / "0.41"):
        path = location / "settings/inputmaps/c24f046d.diff"
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Chemin de profil G29 non isolé {path}")
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8-sig"))
            if existing == diff:
                continue
            if existing != _LEGACY_DIFF and existing.get("apexG29") is not True:
                raise RuntimeError(
                    f"Profil G29 personnalisé à vérifier avant lancement dans {path}"
                )
        pending.append(path)
    for path in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(diff, indent=2, allow_nan=False), encoding="utf-8")


def _check_bindings(bng, cfg):
    """Verify the live input map, including vehicle-specific actions."""
    reserved = ",".join(f"button{i}=true" for i in button_ids(cfg))
    result = bng.control.queue_lua_command(CHECK_BINDINGS % reserved, response=True)
    if result == "absent" and not cfg.get("required") and not cfg.get("allow_ffb"):
        return
    if result != "ok":
        raise RuntimeError(f"Profil G29 incompatible dans BeamNG ({result})")


def _check_scenario_reload(bng, expected):
    """Require a paused APEX scenario with only the player and managed traffic."""
    if bng.process:
        raise RuntimeError("Rechargement réservé à une instance BeamNG existante")
    current = bng.scenario.get_current(connect=False)
    if getattr(current, "name", None) != expected:
        raise RuntimeError("Rechargement réservé au scénario APEX")
    ready = bng.control.queue_lua_command(CHECK_SCENARIO, response=True)
    if ready != "ready":
        raise RuntimeError("Fermez le cockpit précédent et laissez le scénario APEX seul en pause")
    return current


def _rpc_timeout(endpoint, seconds):
    # BeamNGpy 1.38 creates a separate, unbounded vehicle socket. Apply the
    # deadline to the open socket and to any future connection after loading.
    connection = endpoint.connection
    if connection and connection.skt:
        connection.timeout = connection.skt.timeout = seconds
        connection.skt.skt.settimeout(seconds)


_HEADLESS_GRAPHICS = {
    "GraphicDisplayResolutions": "768 432",
    "GraphicDynMirrorsQuality": "Disabled",
    "GraphicShadowsQuality": "Low",
    "GraphicCloudsQuality": "Low",
    "PostFXSSAOGeneralQuality": "Off",
    "PostFXScreenSpaceShadowsEnabled": False,
}


class Beam:
    """Manage a paused scenario and advance the simulation in fixed steps."""

    def __init__(self, cfg, wheel_cfg=None):
        self.cfg = cfg
        self.wheel_cfg = wheel_cfg or {}
        self.hz = int(cfg.get("hz", 50))
        self.resolution = int(cfg.get("width", 576)), int(cfg.get("height", 320))
        self.spring = cfg.get("camera_profile") == "springbok"
        self.single = self.spring and bool(cfg.get("spring_single", False))
        if self.spring:
            self.resolution = SPRING_COMBINED if self.single else SPRING_SIZE
        self.sensor_scale = cfg.get("spring_supersample", 1)
        self.integrate_wide = bool(cfg.get("spring_integrate_wide", False))
        if self.sensor_scale not in (1, 1.5, 2):
            raise ValueError("Échelle de capture Springbok invalide")
        if self.single:
            self.resolution = tuple(int(n * self.sensor_scale) for n in self.resolution)
        self.rig = spring_rig(cfg) if self.spring else RIG
        self.cameras = {}
        self.bng = self.vehicle = None
        self._installed = self._owned = self._paused = False
        self._time = None
        self._next = None
        self._initial = None
        self.on_camera_wait = None
        self._restore_graphics = {}
        self._restore_background = False
        self._substeps, self._spring_fast = self._rate_mode()
        self._step_rgb = self._captured_at = None
        self._pipeline_installed = False
        self.prefetch_ms = 0.0
        self.prefetch_started = None
        self.pipeline_reads = self.pipeline_fallbacks = 0

    @property
    def _pipeline(self):
        return (
            self._spring_fast
            and self.cfg.get("spring_blocking", True)
            and self.cfg.get("spring_pipeline", False)
        )

    def _rate_mode(self):
        fixed = self.spring and self.hz == 20
        substeps = 5 if fixed and self.cfg.get("spring_interpolate", False) else 1
        return substeps, fixed and substeps == 1 and self.cfg.get("spring_fast", True)

    def _enable_background_input(self):
        """Enable background input only after verifying that game FFB is off."""
        if not (
            self.cfg.get("background_controls")
            and self.wheel_cfg.get("coupled_l3")
            and self.wheel_cfg.get("required")
            and not self.cfg.get("headless")
        ):
            return
        profile = Path(self.cfg.get("user") or ".artifacts/beam-user").resolve()
        if not profile.is_relative_to(Path(__file__).resolve().parents[1] / ".artifacts"):
            raise ValueError("Lecture en arrière-plan réservée au profil isolé")
        if not self._installed or not self._paused:
            raise RuntimeError("Configuration des entrées hors pause")
        _check_bindings(self.bng, self.wheel_cfg)
        if (
            self.vehicle.queue_lua_command(
                "return tostring(apexBridge ~= nil and hydros.enableFFB == false)", response=True
            )
            != "true"
        ):
            raise RuntimeError("Retour de force du jeu encore actif")
        query = self.bng.control.queue_lua_command
        value = query('return tostring(settings.getValue("unfocusedInput"))', response=True)
        if value == "true":
            return
        if value != "false":
            raise RuntimeError("Lecture des entrées en arrière-plan indisponible")
        self._restore_background = True
        result = query(
            'settings.setValue("unfocusedInput",true) '
            'return tostring(settings.getValue("unfocusedInput"))',
            response=True,
        )
        if result != "true":
            raise RuntimeError("Entrées en arrière-plan refusées par BeamNG")

    def _restore_background_input(self):
        if self._restore_background:
            result = self.bng.control.queue_lua_command(
                'settings.setValue("unfocusedInput",false) '
                'return tostring(settings.getValue("unfocusedInput"))',
                response=True,
            )
            if result != "false":
                raise RuntimeError("Restauration des entrées en arrière-plan refusée")
            self._restore_background = False

    def _configure_rate(self):
        substeps, fixed = self._rate_mode()
        if fixed:
            # A speed factor of one advances 50 ms per graphics frame.
            self.bng.settings.set_deterministic(120, speed_factor=1)
        else:
            self.bng.settings.set_deterministic(self.hz * substeps)
        self._substeps, self._spring_fast = substeps, fixed

    def _setup_script(self):
        if self.cfg.get("ev_two_pedal") is True:
            return _SETUP.replace("local twoPedal = false", "local twoPedal = true", 1)
        return _SETUP

    def _camera_transport(self):
        return dict(requested_update_time=-1.0, is_using_shared_memory=False)

    def _set_headless_graphics(self):
        # Keep the camera resolutions independent of the display resolution.
        b = self.bng
        if not b.process or not self.cfg.get("headless", False):
            return
        keys = ",".join(f'"{key}"' for key in _HEADLESS_GRAPHICS)
        previous = json.loads(
            b.control.queue_lua_command(
                "local result = {} for _,key in ipairs({" + keys + "}) do "
                "result[key] = settings.getValue(key) end return jsonEncode(result)",
                response=True,
            )
        )
        for key, value in _HEADLESS_GRAPHICS.items():
            if previous.get(key) is not None and previous[key] != value:
                self._restore_graphics[key] = previous[key]
                b.settings.change(key, value)
        if self._restore_graphics:
            b.settings.apply_graphics()

    def _new_client(self):
        from beamngpy import BeamNGpy

        cfg = self.cfg
        home = cfg.get("home") or os.getenv("BNG_HOME")
        user = cfg.get("user") or str(Path(__file__).resolve().parents[1] / ".artifacts/beam-user")
        if cfg.get("launch", True):
            prepare_profile(user, home, self.wheel_cfg)
        return BeamNGpy(
            "127.0.0.1",
            int(cfg.get("port", 25252)),
            home=str(Path(home).resolve()) if home else None,
            user=str(Path(user).resolve()),
            headless=cfg.get("headless", False),
            gfx=cfg.get("gfx"),
            quit_on_close=False,
            socket_timeout=cfg.get("socket_timeout", 360),
        )

    def _resume_scenario(self, level, name):
        scenario = _check_scenario_reload(self.bng, name)
        if str(getattr(scenario.level, "name", scenario.level)) != level:
            raise RuntimeError("La carte active ne correspond pas au profil demandé")
        scenario.connect(self.bng, connect_player=True, connect_existing=False)
        self.vehicle = scenario.vehicles["ego"]
        if self.vehicle.model != self.cfg["model"]:
            raise RuntimeError("Le véhicule actif ne correspond pas au profil demandé")
        self._configure_rate()

    def _reuse_scenario(self, level, name, pos, rot):
        bng = self.bng
        scenario = bng.scenario.get_current(connect=False)
        if (
            bng.process
            or scenario.name != name
            or str(getattr(scenario.level, "name", scenario.level)) != level
        ):
            raise RuntimeError(f"Scénario incompatible {scenario.name} / {scenario.level}")
        scenario.connect(bng)
        self.vehicle = scenario.vehicles["ego"]
        if self.vehicle.model != self.cfg["model"] or len(scenario.vehicles) != 1:
            raise RuntimeError("Véhicules incompatibles")
        # Traffic spawned after loading can be absent from scenario.vehicles.
        if self.cfg.get("traffic") and set(bng.vehicles.get_current_info(include_config=False)) != {
            "ego"
        }:
            raise RuntimeError("Trafic ou autre véhicule déjà présent dans le scénario")
        bng.control.pause()
        self._configure_rate()
        if not self.vehicle.teleport(tuple(pos), rot_quat=tuple(rot), reset=True, safe_spawn=False):
            raise RuntimeError("Remise en place refusée")

    def _create_scenario(self, level, name, pos, rot):
        from beamngpy import Scenario, Vehicle

        scenario = Scenario(level, name)
        self.vehicle = Vehicle(
            "ego",
            model=self.cfg.get("model", "etk800"),
            part_config=self.cfg.get("part_config"),
            license="APEX",
        )
        scenario.add_vehicle(self.vehicle, pos=tuple(pos), rot_quat=tuple(rot))
        scenario.make(self.bng)
        self._configure_rate()
        self.bng.scenario.load(scenario)
        self.bng.scenario.start()

    def _prepare_scenario(self, level, pos, rot, resume):
        name = "apex_springbok" if self.spring else "apex_alpamayo"
        if self.cfg.get("reload_scenario"):
            _check_scenario_reload(self.bng, name)
        if self.cfg.get("low_vram", False):
            self._set_headless_graphics()
        if resume:
            self._resume_scenario(level, name)
        elif self.cfg.get("reuse_scenario"):
            self._reuse_scenario(level, name, pos, rot)
        else:
            self._create_scenario(level, name, pos, rot)
        if not resume and self.cfg.get("traffic", 0):
            self.bng.traffic.spawn(
                max_amount=int(self.cfg["traffic"]), extra_amount=0, parked_amount=0
            )
        self.bng.control.pause()
        self._paused = True

    def _set_view(self):
        resolution = self.cfg.get("window_resolution")
        if not self.cfg.get("headless") and resolution:
            current = self.bng.control.queue_lua_command(
                'return settings.getValue("GraphicDisplayResolutions")', response=True
            )
            if current != resolution:
                self.bng.settings.change("GraphicDisplayResolutions", resolution)
                self.bng.settings.apply_graphics()
        if self.cfg.get("view"):
            self.bng.camera.set_player_mode(self.vehicle, self.cfg["view"], {})

    def _install_bridge(self, *, after_reset=False):
        # Close must restore force feedback even if the setup reply fails.
        self._installed = True
        raw = self.vehicle.queue_lua_command(self._setup_script(), response=True)
        geometry = _numbers(raw, 5)
        wheelbase, lock_deg = geometry[3:]
        if not 1.5 < wheelbase < 5 or not 1 < lock_deg < 1500:
            if after_reset:
                raise ValueError("Géométrie du véhicule invalide après téléportation")
            raise ValueError(f"Géométrie de véhicule incompatible {geometry}")
        self.origin, self.wheelbase, self.lock_deg = geometry[:3], wheelbase, lock_deg

    def _mount_cameras(self):
        from beamngpy.sensors import Camera

        self.calibration = {}
        for name, calibration in self.rig.items():
            # Raise the ETK's front cameras to clear the roof and A-pillars.
            if name.startswith("front_") and self.cfg.get("model", "etk800") == "etk800":
                x, y, z, *angles = calibration
                calibration = (x + 0.15, y, z + 0.22, *angles)
            if not self.spring:
                calibration = self.cfg.get("rig", {}).get(name, calibration)
            args = camera_args(calibration, self.origin, self.resolution)
            self.calibration[name] = args
            self.cameras[name] = Camera(
                "apex_" + name,
                self.bng,
                self.vehicle,
                **args,
                **self._camera_transport(),
                near_far_planes=(0.12, 350),
                is_render_colours=True,
                is_render_depth=False,
                is_render_annotations=False,
                is_snapping_desired=False,
                is_force_inside_triangle=False,
            )

    def __enter__(self):
        cfg = self.cfg
        level = cfg.get("level", "west_coast_usa")
        pos, rot = SPAWNS.get(level, (None, None))
        pos, rot = cfg.get("pos", pos), cfg.get("rot_quat", rot)
        if pos is None or rot is None:
            raise ValueError("Définir pos et rot_quat pour cette carte")
        launch = cfg.get("launch", True)
        resume = cfg.get("resume_here", False)
        if resume and (launch or cfg.get("reuse_scenario") or cfg.get("reload_scenario")):
            raise ValueError(
                "La reprise sur place exige un scénario existant sans réinitialisation"
            )
        if cfg.get("reload_scenario") and (launch or cfg.get("reuse_scenario")):
            raise ValueError(
                "Le rechargement exige une instance ouverte sans réutilisation du scénario"
            )

        self.bng = self._new_client()
        try:
            self.bng.open(launch=launch)
            if not self.bng.tech_enabled:
                raise RuntimeError("Licence BeamNG.tech nécessaire aux caméras")
            self._prepare_scenario(level, pos, rot, resume)
            self._set_view()
            _rpc_timeout(self.vehicle, float(cfg.get("rpc_timeout", 10)))
            self.vehicle.ai.stop(brake=False)
            _check_bindings(self.bng, self.wheel_cfg)
            # Stepping a resumed car can let it roll before the driver is ready.
            if not resume:
                self.step(self.hz)
            self._install_bridge()
            self._mount_cameras()
            _rpc_timeout(self.bng, float(cfg.get("rpc_timeout", 10)))
            self._enable_background_input()
            return self
        except BaseException:
            self.close()
            raise

    def read(self):
        if self._next is not None:
            sample, self._next = self._next, None
            return sample
        raw = self.vehicle.queue_lua_command("return apexBridge.read()", response=True)
        return self._telemetry(raw)

    def _telemetry(self, raw):
        sample = Telemetry.from_lua(raw)
        self._time = sample.t
        if self._initial is None:
            self._initial = sample
        return sample

    def reset_trial(self, pos=None, rot_quat=None):
        """Return ego to the start in this scenario, retaining the process and cameras."""
        if not self._installed or not self._paused:
            raise RuntimeError("Réinitialisation hors scénario en pause")
        if self.cfg.get("traffic", 0):
            raise ValueError("Le trafic doit être désactivé pour des essais répétés")
        default = SPAWNS.get(self.cfg.get("level", "west_coast_usa"), (None, None))
        original = pos is None and rot_quat is None
        pos = tuple(self.cfg.get("pos", default[0]) if pos is None else pos)
        rot = tuple(self.cfg.get("rot_quat", default[1]) if rot_quat is None else rot_quat)
        if (
            len(pos) != 3
            or len(rot) != 4
            or not all(map(math.isfinite, pos + rot))
            or not math.isclose(math.hypot(*rot), 1.0, abs_tol=0.005)
        ):
            raise ValueError("Position ou orientation initiale invalide")
        self.on_camera_wait = None
        self.release()
        self._time = self._next = None
        self.pipeline_reads = self.pipeline_fallbacks = 0
        self.prefetch_ms = 0.0
        self.bng.control.pause()
        if self._rate_mode() != (self._substeps, self._spring_fast):
            self._configure_rate()
        if not self.vehicle.teleport(pos, rot_quat=rot, reset=True, safe_spawn=False):
            raise RuntimeError("BeamNG a refusé la remise en place du véhicule")
        self.vehicle.ai.stop(brake=False)
        # Let input, hydros and suspension settle after the onReset hook.
        self.step(self.hz)
        self._install_bridge(after_reset=True)
        sample = self.read()
        if (
            math.dist(sample.pos, pos) > 4.0
            or math.hypot(*sample.vel) > 0.75
            or sample.damage > 20
            or sample.up[2] < 0.8
        ):
            raise RuntimeError(f"Départ instable après téléportation {sample}")
        if original and np.dot(sample.forward, self._initial.forward) < 0.95:
            raise RuntimeError("Orientation initiale différente après téléportation")
        self._next = sample
        return sample

    def fps(self):
        raw = self.bng.control.queue_lua_command(
            'return VariableRegistry.get("$fps::avg",0)', response=True
        )
        value = float(raw)
        return value if math.isfinite(value) and value > 0 else None

    def _batch(self, operation, by_camera):
        # Submit all cameras before reading replies to share a single render.
        responses = {
            k: self.bng.connection.send(dict(type=operation, **fields))
            for k, fields in by_camera.items()
        }
        result = {k: response.recv()["data"] for k, response in responses.items()}
        if self.on_camera_wait:
            self.on_camera_wait()
        return result

    def _collect_rgb(self, ids, deadline):
        size = math.prod(self.resolution)
        command = _COLLECT_RGB % (",".join(str(int(i)) for i in ids.values()), 3 * size, 4 * size)
        while True:
            raw = self.bng.control.queue_lua_command(command, response=True)
            if self.on_camera_wait:
                self.on_camera_wait()
            if time.monotonic() > deadline:
                raise TimeoutError("Lot de caméras BeamNG en retard")
            if raw != "wait":
                break
        return self._split_rgb(raw)

    def _split_rgb(self, raw):
        size = math.prod(self.resolution)
        buf = raw.encode("utf-8") if isinstance(raw, str) else raw
        stride, remainder = divmod(len(buf), len(self.cameras))
        if remainder or stride not in (3 * size, 4 * size):
            raise ValueError("Lot d’images BeamNG incomplet")
        view = memoryview(buf)
        return {
            name: {"colour": view[i * stride : (i + 1) * stride]}
            for i, name in enumerate(self.cameras)
        }

    def _capture_script(self):
        size = math.prod(self.resolution)
        names = ",".join(json.dumps(cam.name) for cam in self.cameras.values())
        return _SPRING_RGB % (names, 3 * size, 4 * size)

    def _blocking_rgb(self, deadline):
        raw = self.bng.control.queue_lua_command(self._capture_script(), response=True)
        if self.on_camera_wait:
            self.on_camera_wait()
        if time.monotonic() > deadline:
            raise TimeoutError("Lot de caméras Springbok en retard")
        return self._split_rgb(raw)

    def capture(self):
        """Collect fresh renders at the current paused simulation time."""
        if self._time is None:
            self.read()
        self.prefetch_ms = 0.0
        self.prefetch_started = None
        deadline = time.monotonic() + float(self.cfg.get("capture_timeout", 5))
        blocking = self.spring and self.cfg.get("spring_blocking", True)
        if self._pipeline and not self._pipeline_installed:
            setup = _SPRING_STEP % self._capture_script()
            if self.bng.control.queue_lua_command(setup, response=True) != "ok":
                raise RuntimeError("Initialisation de la capture synchronisée refusée")
            self._pipeline_installed = True
        if self._step_rgb is not None:
            stamp, raw, self.prefetch_ms, self.prefetch_started = self._step_rgb
            self._step_rgb = None
            if stamp != self._time:
                raise RuntimeError("Horodatage de la capture anticipée invalide")
        elif blocking:
            raw = self._blocking_rgb(deadline)
        else:
            raw = self._ad_hoc_rgb(deadline)
        if not blocking or self.cfg.get("spring_verify_clock", False):
            stamp = float(self.vehicle.queue_lua_command("return obj:getSimTime()", response=True))
            if not math.isclose(stamp, self._time, abs_tol=1e-6):
                raise RuntimeError("La simulation a avancé pendant la capture des caméras")
        self._captured_at = self._time
        return self._decode_rgb(raw)

    def _decode_rgb(self, raw):
        width, height = self.resolution
        result = {}
        for key, data in raw.items():
            buf = self.cameras[key].ensure_bytes(data["colour"])
            if len(buf) not in (width * height * 3, width * height * 4):
                raise ValueError(f"Image incomplète {key}")
            rgb = np.frombuffer(buf, np.uint8).reshape(height, width, -1)[:, :, :3]
            if self.single:
                return spring_crops(rgb, scale=self.sensor_scale, integrate=self.integrate_wide)
            result[key] = np.ascontiguousarray(rgb)
        return result

    def _ad_hoc_rgb(self, deadline):
        ids = self._batch(
            "SendAdHocRequestCamera", {k: dict(name=c.name) for k, c in self.cameras.items()}
        )
        if self.cfg.get("batch_rgb", False):
            return self._collect_rgb(ids, deadline)
        requests = {k: dict(requestId=i) for k, i in ids.items()}
        waiting = requests
        while waiting:
            ready = self._batch("IsAdHocPollRequestReadyCamera", waiting)
            waiting = {k: waiting[k] for k, ok in ready.items() if not ok}
            if time.monotonic() > deadline:
                raise TimeoutError(f"Caméras BeamNG en retard {list(waiting)}")
        return self._batch("CollectAdHocPollRequestCamera", requests)

    def control(self, steering, throttle, brake):
        args = _drive_args(steering, throttle, brake)
        if args is None:
            raise ValueError("Commande non finie ou hors plage")
        self._next = None
        self._owned = True
        ramp = f",{self._substeps}" if self._substeps > 1 else ""
        cmd = f"return apexBridge.drive({args}{ramp})"
        if self.spring and self._time is not None:
            # Verify the timestamp and apply the command in the same vehicle tick.
            cmd = (
                f"assert(math.abs(obj:getSimTime()-{self._time:.12f}) < 1e-6, 'Stale camera frame') "
                + cmd
            )
        if (
            self._pipeline
            and self._pipeline_installed
            and self._time is not None
            and self._captured_at == self._time
        ):
            cmd = "apexBridge.reportNext() " + cmd
        if self.vehicle.queue_lua_command(cmd, response=True) != "ok":
            raise RuntimeError("BeamNG n'a pas confirmé la commande")

    def release(self):
        self._step_rgb = self._captured_at = None
        if self._owned:
            self.vehicle.queue_lua_command("apexBridge.release()", response=True)
            self._next = None
            self._owned = False

    def _step_capture(self):
        before = self._time
        begin = time.perf_counter()
        reply = self.bng.connection.send({"type": "ApexStepRGB"}).recv("ApexSteppedRGB")
        if self.on_camera_wait:
            self.on_camera_wait()
        raw = self._split_rgb(reply["rgb"])
        state = reply.get("telemetry")
        if state is not None:
            sample = self._telemetry(state)
            self.pipeline_reads += 1
        else:
            # The vehicle's snapshot can arrive after onPreRender.
            self.pipeline_fallbacks += 1
            sample = self.read()
        if not math.isclose(sample.t - before, 1 / self.hz, abs_tol=1e-5):
            raise RuntimeError(f"Pas BeamNG inattendu ({sample.t - before:.6f} s)")
        elapsed = time.perf_counter() - begin
        if elapsed > float(self.cfg.get("capture_timeout", 5)):
            raise TimeoutError("Pas et capture Springbok en retard")
        self._next = sample
        if self._owned:
            self._step_rgb = (sample.t, raw, elapsed * 1000, begin)

    def step(self, n=1):
        self._next = None
        captured = self._captured_at is not None and self._captured_at == self._time
        self._step_rgb = self._captured_at = None
        if n == 1 and self._pipeline and self._pipeline_installed and self._owned and captured:
            self._step_capture()
            return
        if not (n == 1 and self._time is not None and self.cfg.get("fast_step", False)):
            self.bng.control.step(n * self._substeps, wait=True)
            self._time = None
            return
        # The vehicle can reply before the game engine finishes the step.
        before = self._time
        deadline = time.monotonic() + float(self.cfg.get("rpc_timeout", 10))
        self.bng.control.step(self._substeps, wait=False)
        while True:
            sample = self.read()
            if self._substeps > 1 and self.on_camera_wait:
                self.on_camera_wait()
            if sample.t != before:
                dt = sample.t - before
                if math.isclose(dt, 1 / self.hz, abs_tol=1e-5):
                    self._next = sample
                    return
                if not (self._substeps > 1 and 0 < dt < 1 / self.hz):
                    raise RuntimeError(f"Pas BeamNG inattendu ({sample.t - before:.6f} s)")
            if time.monotonic() >= deadline:
                raise TimeoutError("Horloge BeamNG figée pendant le pas de simulation")
            time.sleep(0.001)

    def close(self):
        if self._pipeline_installed:
            with contextlib.suppress(Exception):
                self.bng.control.queue_lua_command(_CLOSE_SPRING_STEP, response=True)
            self._pipeline_installed = False
        if self._restore_background:
            try:
                self._restore_background_input()
            except Exception as exc:
                print("Réglage BeamNG en arrière-plan à vérifier", exc, flush=True)
        if self._installed:
            with contextlib.suppress(Exception):
                self.vehicle.queue_lua_command(
                    "if apexBridge then apexBridge.close() end", response=True
                )
                self._owned = False
            self._installed = False
        for cam in self.cameras.values():
            with contextlib.suppress(Exception):
                cam.remove()
        self.cameras.clear()
        if self.bng:
            # Never close a BeamNG process started by someone else.
            self.bng.quit_on_close = bool(self.bng.process and self.cfg.get("quit_on_close", True))
            if (
                not self.bng.quit_on_close
                and self._paused
                and not self._owned
                and not self.cfg.get("leave_paused")
            ):
                with contextlib.suppress(Exception):
                    self.bng.control.resume()
            self._paused = False
            with contextlib.suppress(Exception):
                _rpc_timeout(self.bng, 2.0)
            if self._restore_graphics:
                with contextlib.suppress(Exception):
                    for key, value in self._restore_graphics.items():
                        self.bng.settings.change(key, value)
                    self.bng.settings.apply_graphics()
                self._restore_graphics.clear()
            self.bng.close()
            self.bng = None

    def __exit__(self, *exc):
        self.close()
