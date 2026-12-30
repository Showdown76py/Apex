import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import apex.beam as bridge
from apex.beam import RIG, Beam, camera_args, prepare_profile


def test_flu_to_beam_and_fov():
    for name, calibration in RIG.items():
        arg = camera_args(calibration, (1, 2, 3), (576, 320))
        vec, up = arg["dir"], arg["up"]
        assert np.isclose(np.linalg.norm(vec), 1)
        assert np.isclose(np.linalg.norm(up), 1)
        assert np.isclose(np.dot(vec, up), 0)
        hfov = math.degrees(
            2 * math.atan(math.tan(math.radians(arg["field_of_view_y"]) / 2) * 576 / 320)
        )
        assert math.isclose(hfov, calibration[-1])
        assert vec[1] > 0 if "rear" in name else vec[1] < 0
        if "left" in name:
            assert vec[0] > 0
        if "right" in name:
            assert vec[0] < 0
    arg = camera_args((3.0, 1.0, 1.2, 0.0, 0.0, 0.0, 120.0), (0, 1.5, -0.2), (576, 320))
    assert arg["pos"] == (1.0, -1.5, 1.0)
    assert arg["dir"] == (0.0, -1.0, 0.0)
    assert arg["up"] == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("single", [False, True])
def test_springbok_optical_axes_and_model_focal_lengths(single):
    b = Beam(
        {
            "camera_profile": "springbok",
            "spring_single": single,
            "hz": 20,
            "width": 576,
            "height": 320,
        }
    )
    assert b._spring_fast
    assert tuple(b.rig) == (("combined",) if single else ("narrow", "wide"))
    assert b.resolution == ((1024, 608) if single else (512, 420))
    for key, cal in b.rig.items():
        args = camera_args(cal, (0, 0, 0), b.resolution)
        assert args["pos"] == (0.0, -1.85, 1.65)
        assert args["dir"] == (0.0, -1.0, 0.0)
        assert args["up"] == (0.0, 0.0, 1.0)
        focal = b.resolution[1] / (2 * math.tan(math.radians(args["field_of_view_y"] / 2)))
        assert math.isclose(focal, 455.0 if key == "wide" else 910.0)
    assert Beam({"spring_single": True}).rig == RIG
    with pytest.raises(ValueError):
        Beam({"camera_profile": "springbok", "spring_mount": [1.0, 0.0, float("nan")]})


@pytest.mark.parametrize("channels", [3, 4])
def test_springbok_single_projection_matches_nearest_warp(channels):
    frame = np.random.default_rng(42).integers(0, 256, (608, 1024, channels), dtype=np.uint8)
    images = bridge.spring_crops(frame)
    y, x = np.indices((256, 512))
    for name, f, cy in [("narrow", 910.0, 47.6), ("wide", 455.0, 151.8)]:
        u = np.rint(512 + (x - 256) * 910 / f).astype(int)
        v = np.rint(304 + (y - cy) * 910 / f).astype(int)
        assert np.array_equal(images[name], frame[v, u, :3])
        assert images[name].flags.c_contiguous
    with pytest.raises(ValueError):
        bridge.spring_crops(frame[1:])


@pytest.mark.parametrize("single", [False, True])
def test_springbok_blocking_capture_is_one_paused_transaction(single):
    b = Beam({"camera_profile": "springbok", "spring_single": single, "hz": 20})
    b._time = 1.0
    b.cameras = {k: SimpleNamespace(name="apex_" + k, ensure_bytes=bytes) for k in b.rig}
    calls = []

    def execute(command, response):
        calls.append(command)
        assert response and "sendBlockingCameraGpuRequest" in command
        assert command.count("not be:getPhysicsRunning()") == 2
        assert all(camera.name in command for camera in b.cameras.values())
        return b"".join(
            bytes([i, 51, 247, 255]) * math.prod(b.resolution) for i in range(len(b.cameras))
        )

    b.bng = SimpleNamespace(control=SimpleNamespace(queue_lua_command=execute))
    b.vehicle = SimpleNamespace(queue_lua_command=lambda cmd, response: calls.append(cmd) or "ok")
    b.on_camera_wait = lambda: calls.append("revocation check")
    images = b.capture()
    assert len(calls) == 2 and calls[1] == "revocation check"
    assert tuple(images) == ("narrow", "wide")
    for i, image in enumerate(images.values()):
        assert image.shape == (256 if single else 420, 512, 3)
        assert (image == [0 if single else i, 51, 247]).all()
    b.control(0.0, 0.0, 0.1)
    assert "obj:getSimTime()-1.000000000000" in calls[-1]
    with pytest.raises(ValueError):
        b._split_rgb(bytes(11))
    with pytest.raises(TimeoutError):
        b._blocking_rgb(0.0)
    b.cfg["spring_verify_clock"] = True
    b.vehicle.queue_lua_command = lambda cmd, response: "1.05"
    with pytest.raises(RuntimeError, match="avancé"):
        b.capture()


def fake_sim(stamp="12.2", rgba=True):
    b = Beam({"width": 4, "height": 2})
    b.cameras = {k: SimpleNamespace(name=k, ensure_bytes=bytes) for k in RIG}
    b._time = 12.2
    b.vehicle = SimpleNamespace(queue_lua_command=lambda cmd, response: stamp)
    log = []

    def send(msg):
        log.append(msg["type"])
        if msg["type"] == "SendAdHocRequestCamera":
            return SimpleNamespace(recv=lambda: {"data": list(RIG).index(msg["name"])})
        if msg["type"] == "IsAdHocPollRequestReadyCamera":
            return SimpleNamespace(recv=lambda: {"data": True})
        px = [msg["requestId"], 40, 100] + ([255] if rgba else [])
        return SimpleNamespace(recv=lambda: {"data": {"colour": bytes(px * 8)}})

    b.bng = SimpleNamespace(connection=SimpleNamespace(send=send))
    return b, log


@pytest.mark.parametrize("rgba", [True, False])
def test_batched_fresh_rgb(rgba):
    b, log = fake_sim(rgba=rgba)
    images = b.capture()
    assert log[:6] == ["SendAdHocRequestCamera"] * 6
    assert len(log) == 18
    for idx, name in enumerate(RIG):
        x = images[name]
        assert x.shape == (2, 4, 3) and x.dtype == np.uint8 and x.flags.c_contiguous
        assert (x == [idx, 40, 100]).all()


def test_reject_advance_or_bad_telemetry():
    b, _ = fake_sim(stamp="12.21")
    with pytest.raises(RuntimeError):
        b.capture()
    with pytest.raises(ValueError):
        b.read()


@pytest.mark.parametrize("channels", [3, 4])
def test_grouped_rpc_and_takeover_while_waiting(channels):
    b, log = fake_sim()
    b.cfg["batch_rgb"] = True
    rgb = b"".join(bytes([i, 51, 247, 255][:channels]) * 8 for i in range(len(RIG)))
    replies = iter(["wait", rgb])

    def execute(command, response):
        assert response and "{0,1,2,3,4,5}" in command
        data = next(replies)
        log.append("wait" if data == "wait" else "rgb")
        return data

    def interrupt():
        if log[-1] == "wait":
            b.release()

    def vehicle(cmd, response):
        log.append(cmd)
        return "12.2"

    b.bng.control = SimpleNamespace(queue_lua_command=execute)
    b.vehicle.queue_lua_command = vehicle
    b._owned = True
    b.on_camera_wait = interrupt
    frames = b.capture()
    assert log[-4:] == ["wait", "apexBridge.release()", "rgb", "return obj:getSimTime()"]
    assert not b._owned
    for i, frame in enumerate(frames.values()):
        assert (frame == [i, 51, 247]).all()


def test_grouped_rpc_rejects_truncated_video():
    b, _ = fake_sim()
    b.cfg["batch_rgb"] = True
    b.bng.control = SimpleNamespace(queue_lua_command=lambda cmd, response: bytes(6 * 8 * 3 - 1))
    with pytest.raises(ValueError):
        b.capture()


def test_command_conversion_and_release():
    b = Beam({})
    calls = []
    b.vehicle = SimpleNamespace(queue_lua_command=lambda cmd, response: calls.append(cmd) or "ok")
    with pytest.raises(ValueError):
        b.control(math.nan, 0.0, 0.0)
    b.control(0.4, 0.3, 0.7)
    b.release()
    b.release()
    assert calls == [
        "return apexBridge.drive(-0.40000000,0.00000000,0.70000000)",
        "apexBridge.release()",
    ]


def test_isolated_profile_removes_all_actions_and_updates_buttons(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge, "__file__", str(tmp_path / "apex/beam.py"))
    user, home = tmp_path / ".artifacts/beam-user", tmp_path / ".artifacts/beam"
    rel = Path("settings/inputmaps/c24f046d.diff")
    original = home / rel.with_suffix(".json")
    original.parent.mkdir(parents=True)
    original.write_text(
        json.dumps(
            {
                "bindings": [
                    {"control": "button7", "action": "look_back"},
                    {"control": "button7", "action": "cui_subtab_r"},
                    {"control": "button24", "action": "pause"},
                    {"control": "button11", "action": "center_camera"},
                ]
            }
        )
    )
    old = user / "current" / rel
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps(bridge._LEGACY_DIFF))
    prepare_profile(user, home)
    for base in (user, user / "current", user / "0.41"):
        diff = json.loads((base / rel).read_text())
        assert [b["action"] for b in diff["removed"]] == [
            "look_back",
            "cui_subtab_r",
            "center_camera",
        ]
        (steering,) = diff["bindings"]
        assert not steering["isForceEnabled"] and not steering["useLogitechSDK"]
        assert steering["ffb"]["forceCoef"] == steering["ffb"]["softlockForce"] == 0
    prepare_profile(user, home, {"arm_button": 24, "rotation_deg": 720})
    diff = json.loads(old.read_text())
    assert [b["action"] for b in diff["removed"]] == ["pause", "center_camera"]
    assert diff["bindings"][0]["angle"] == 720
    old.write_text('{"bindings": [{"isForceEnabled": true}]}')
    with pytest.raises(RuntimeError):
        prepare_profile(user, home)
    assert json.loads(old.read_text())["bindings"][0]["isForceEnabled"]
    with pytest.raises(ValueError):
        prepare_profile(home, home)
    with pytest.raises(ValueError):
        prepare_profile(tmp_path / "personal", home)


def test_native_bindings_checked_even_on_an_existing_instance():
    def check(answer, **cfg):
        def execute(cmd, response):
            assert response and "button24=true" in cmd and "button7=true" not in cmd
            return answer

        bng = SimpleNamespace(control=SimpleNamespace(queue_lua_command=execute))
        bridge._check_bindings(bng, dict(arm_button=24, **cfg))

    check("ok", required=True)
    check("absent")
    with pytest.raises(RuntimeError):
        check("absent", allow_ffb=True)
    with pytest.raises(RuntimeError):
        check("FFB xaxis")
    with pytest.raises(RuntimeError):
        check("button24 = pause")


def test_runtime_socket_deadlines_apply_to_vehicle_and_reconnect():
    log = []
    connection = SimpleNamespace(skt=SimpleNamespace(skt=SimpleNamespace(settimeout=log.append)))
    bridge._rpc_timeout(SimpleNamespace(connection=connection), 3.0)
    assert connection.timeout == connection.skt.timeout == 3.0
    assert log == [3.0]


@pytest.mark.parametrize("hz", [50, 100])
def test_fast_step_uses_vehicle_clock_and_skips_stale_sample(hz):
    b = Beam({"fast_step": True, "hz": hz})
    steps = []
    b.bng = SimpleNamespace(control=SimpleNamespace(step=lambda n, wait: steps.append((n, wait))))
    times = iter([1.0, 1.0, 1.0 + 1 / hz, 1.2])
    b.vehicle = SimpleNamespace(
        queue_lua_command=lambda cmd, response: str(next(times)) + ",0" * 18
    )
    assert b.read().t == 1.0
    b.step()
    assert steps == [(1, False)]
    assert b.read().t == 1.0 + 1 / hz
    with pytest.raises(RuntimeError, match="Pas BeamNG"):
        b.step()
    b.step(5)
    assert steps[-1] == (5, True)


def test_fast_step_fails_closed_when_clock_stops():
    b = Beam({"fast_step": True, "rpc_timeout": 0.0})
    b.bng = SimpleNamespace(control=SimpleNamespace(step=lambda n, wait: None))
    b.vehicle = SimpleNamespace(queue_lua_command=lambda cmd, response: "1" + ",0" * 18)
    b.read()
    with pytest.raises(TimeoutError):
        b.step()


def test_reset_in_place_drops_history_and_reuses_camera_sessions():
    b = Beam(
        {
            "hz": 20,
            "camera_profile": "springbok",
            "spring_single": True,
            "pos": [1.0, 2.0, 3.0],
            "rot_quat": [0.0, 0.0, 1.0, 0.0],
            "fast_step": True,
        }
    )
    b._installed = b._owned = b._paused = True
    log = []
    camera = object()
    b.cameras = {"combined": camera}
    b._time, b._next = 4.0, object()
    b.on_camera_wait = lambda: pytest.fail("stale callback")

    def execute(command, response):
        log.append(command)
        if command == bridge._SETUP:
            return "0,1.4,0,2.7,510"
        if command == "return apexBridge.read()":
            return "7,1,1,3,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0"

    def teleport(pos, **kwargs):
        log.append((pos, kwargs))
        return True

    b.bng = SimpleNamespace(
        control=SimpleNamespace(
            pause=lambda: log.append("pause"), step=lambda n, wait: log.append((n, wait))
        )
    )
    b.vehicle = SimpleNamespace(
        queue_lua_command=execute,
        teleport=teleport,
        ai=SimpleNamespace(stop=lambda brake: log.append(("ai", brake))),
    )
    result = b.reset_trial()
    assert b.read() is result and result.t == 7.0 and result.pos == (1.0, 1.0, 3.0)
    assert not b._owned and b.on_camera_wait is None and b.cameras["combined"] is camera
    assert log == [
        "apexBridge.release()",
        "pause",
        ((1.0, 2.0, 3.0), {"rot_quat": (0.0, 0.0, 1.0, 0.0), "reset": True, "safe_spawn": False}),
        ("ai", False),
        (20, True),
        bridge._SETUP,
        "return apexBridge.read()",
    ]
    b.cfg["traffic"] = 1
    with pytest.raises(ValueError, match="trafic"):
        b.reset_trial()
    b.cfg["traffic"] = 0
    b.vehicle.teleport = lambda *a, **k: False
    with pytest.raises(RuntimeError, match="refusé"):
        b.reset_trial()


@pytest.mark.parametrize("telemetry", [True, False])
def test_springbok_pipeline_waits_for_step_and_consumes_one_pair(telemetry):
    b = Beam(
        {
            "hz": 20,
            "camera_profile": "springbok",
            "spring_single": True,
            "spring_pipeline": True,
            "fast_step": True,
        }
    )
    b._time = 3.0
    commands, rendered = [], []
    b.cameras = {"combined": SimpleNamespace(name="apex_combined", ensure_bytes=bytes)}

    def frame(value):
        return bytes([value, 4, 5, 255]) * math.prod(b.resolution)

    def command(cmd, response):
        if "ApexStepRGB" in cmd:
            assert "function step:sendACK" in cmd and "handleStep" in cmd
            return "ok"
        rendered.append(True)
        return frame(1)

    def vehicle(cmd, response):
        commands.append(cmd)
        return "3.05" + ",0" * 18 if ".read()" in cmd else "ok"

    def send(message):
        assert message == {"type": "ApexStepRGB"}

        def recv(name):
            assert name == "ApexSteppedRGB"
            return {"rgb": frame(2), "telemetry": "3.05" + ",0" * 18 if telemetry else None}

        return SimpleNamespace(recv=recv)

    b.bng = SimpleNamespace(
        control=SimpleNamespace(queue_lua_command=command), connection=SimpleNamespace(send=send)
    )
    b.vehicle = SimpleNamespace(queue_lua_command=vehicle)
    assert b.capture()["wide"][0, 0, 0] == 1
    b.control(0.1, 0.2, 0)
    assert "reportNext()" in commands[0]
    b.step()
    assert b.read().t == 3.05 and b.pipeline_fallbacks == int(not telemetry)
    assert len(commands) == (1 if telemetry else 2)
    assert b.capture()["wide"][0, 0, 0] == 2 and b.prefetch_ms > 0
    assert len(rendered) == 1
    assert b.capture()["wide"][0, 0, 0] == 1 and b.prefetch_ms == 0
    assert len(rendered) == 2
    with pytest.raises(RuntimeError, match="Pas BeamNG"):
        b.step()  # stale time cannot be paired with the next image
    assert b._step_rgb is None


def test_pipeline_revocation_drops_prefetch_even_during_ack():
    b = Beam({"hz": 20, "camera_profile": "springbok", "spring_pipeline": True})
    b._time = b._captured_at = 9.0
    b._pipeline_installed = b._owned = True
    b.cameras = {"combined": object()}
    b.resolution = (2, 1)
    b.on_camera_wait = b.release
    b.vehicle = SimpleNamespace(queue_lua_command=lambda cmd, response: "ok")
    b.bng = SimpleNamespace(
        connection=SimpleNamespace(
            send=lambda msg: SimpleNamespace(
                recv=lambda name: {"rgb": bytes(8), "telemetry": "9.05" + ",0" * 18}
            )
        )
    )
    b.step()
    assert b.read().t == 9.05 and not b._owned and b._step_rgb is None
    assert not Beam({"hz": 20, "camera_profile": "springbok"})._pipeline


def test_optional_100hz_input_ramp_leaves_planner_at_20hz_and_accepts_takeover():
    b = Beam(
        {
            "hz": 20,
            "camera_profile": "springbok",
            "spring_interpolate": True,
            "spring_pipeline": True,
            "fast_step": True,
        }
    )
    assert b._substeps == 5 and not b._spring_fast and not b._pipeline
    log = []
    b.bng = SimpleNamespace(control=SimpleNamespace(step=lambda n, wait: log.append((n, wait))))
    times = iter([1.0, 1.01, 1.02, 1.04, 1.05])

    def command(cmd, response):
        if ".read()" in cmd:
            return str(next(times)) + ",0" * 18
        log.append(cmd)
        return "ok"

    b.vehicle = SimpleNamespace(queue_lua_command=command)
    b.read()
    b.control(0.4, 0.3, 0.7)
    assert log[-1].endswith("apexBridge.drive(-0.40000000,0.00000000,0.70000000,5)")
    b.on_camera_wait = b.release
    b.step()
    assert b.read().t == 1.05 and not b._owned
    assert log[-2:] == [(5, False), "apexBridge.release()"]
    b.step(20)
    assert log[-1] == (100, True)
    b.bng.settings = SimpleNamespace(
        set_deterministic=lambda hz, speed_factor=None: log.append(("rate", hz, speed_factor))
    )
    b._configure_rate()
    assert log[-1] == ("rate", 100, None)
    b.cfg["spring_interpolate"] = False
    b._configure_rate()
    assert log[-1] == ("rate", 120, 1) and b._pipeline and b._substeps == 1


@pytest.mark.parametrize("owns,headless", [(False, True), (True, False), (True, True)])
def test_headless_profile_is_scoped_and_restored(owns, headless):
    b = Beam({"headless": headless})
    original = {
        "GraphicDisplayResolutions": "1280 720",
        "GraphicShadowsQuality": "Normal",
        "GraphicTextureQuality": "Normal",
        "GraphicMeshQuality": "Normal",
    }
    active = original.copy()
    b.bng = SimpleNamespace(
        process=owns,
        connection=None,
        close=lambda: None,
        control=SimpleNamespace(queue_lua_command=lambda cmd, response: json.dumps(original)),
        settings=SimpleNamespace(change=active.__setitem__, apply_graphics=lambda: None),
    )
    b._set_headless_graphics()
    if owns and headless:
        assert active["GraphicDisplayResolutions"] == "768 432"
        assert active["GraphicShadowsQuality"] == "Low"
        assert active["GraphicTextureQuality"] == active["GraphicMeshQuality"] == "Normal"
    else:
        assert active == original
    b.close()
    assert active == original


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_supersampling_keeps_intrinsics_and_packed_resolution(scale):
    cfg = {"camera_profile": "springbok", "spring_single": True}
    original = Beam(cfg)
    beam = Beam(dict(cfg, spring_supersample=scale, spring_integrate_wide=True))
    assert beam.rig == original.rig
    width, height = beam.resolution
    assert (width, height) == (1024 * scale, 608 * scale)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[int(294 * scale) : int(314 * scale), int(502 * scale) : int(522 * scale), 0] = 220
    rgba[:, :, 3] = 255
    images = bridge.spring_crops(rgba, scale=scale, integrate=True)
    for k, y in (("wide", 152), ("narrow", 48)):
        data = images[k]
        assert data.shape == (256, 512, 3) and data.flags.c_contiguous
        assert data[y, 256].tolist() == [220, 0, 0]
        xy = np.argwhere(data[:, :, 0])
        assert np.max(abs(xy.mean(axis=0) - [y, 256])) <= 0.5
    with pytest.raises(ValueError):
        bridge.spring_crops(rgba[1:], scale=scale)
    with pytest.raises(ValueError):
        Beam(dict(cfg, spring_supersample=1.1))


def background_fixture(monkeypatch, previous="false", ffb_off="true"):
    from unittest.mock import Mock

    b = Beam(
        {"background_controls": True, "user": ".artifacts/beam-user"},
        wheel_cfg={"required": True, "coupled_l3": True},
    )
    b._installed = b._paused = True
    change = Mock(side_effect=[previous, "true", "false"])
    b.bng = SimpleNamespace(control=SimpleNamespace(queue_lua_command=change))
    b.vehicle = SimpleNamespace(queue_lua_command=Mock(return_value=ffb_off))
    binding = Mock()
    monkeypatch.setattr(bridge, "_check_bindings", binding)
    return b, change, binding


def test_native_manual_inputs_while_cockpit_focused_are_session_scoped(monkeypatch):
    b, change, binding = background_fixture(monkeypatch)
    b._enable_background_input()
    binding.assert_called_once_with(b.bng, b.wheel_cfg)
    assert b._restore_background
    assert 'setValue("unfocusedInput",true)' in change.call_args.args[0]
    b._restore_background_input()
    assert (
        not b._restore_background and 'setValue("unfocusedInput",false)' in change.call_args.args[0]
    )
    b._restore_background_input()
    assert change.call_count == 3


def test_existing_background_preference_is_not_overwritten(monkeypatch):
    b, change, _ = background_fixture(monkeypatch, "true")
    b._enable_background_input()
    b._restore_background_input()
    assert not b._restore_background and change.call_count == 1
    assert "setValue" not in change.call_args.args[0]


@pytest.mark.parametrize("event", ["headless", "read_only", "optional", "disabled"])
def test_background_setting_is_unchanged_for_simulations(monkeypatch, event):
    b, change, binding = background_fixture(monkeypatch)
    if event == "headless":
        b.cfg["headless"] = True
    elif event == "read_only":
        b.wheel_cfg["coupled_l3"] = False
    elif event == "optional":
        b.wheel_cfg["required"] = False
    else:
        b.cfg["background_controls"] = False
    b._enable_background_input()
    binding.assert_not_called()
    change.assert_not_called()


@pytest.mark.parametrize(
    "case", ["unsupported", "unpaused", "force", "incompatible", "other_profile"]
)
def test_background_setting_requires_disabled_game_force_on_isolated_profile(monkeypatch, case):
    b, change, binding = background_fixture(
        monkeypatch,
        previous="nil" if case == "unsupported" else "false",
        ffb_off="false" if case == "force" else "true",
    )
    if case == "unpaused":
        b._paused = False
    elif case == "incompatible":
        binding.side_effect = RuntimeError("G29")
    elif case == "other_profile":
        b.cfg["user"] = "."
    with pytest.raises((ValueError, RuntimeError)):
        b._enable_background_input()
    assert not b._restore_background
    assert not any("setValue" in call.args[0] for call in change.call_args_list)


def test_manual_parking_brake_is_not_restored_from_a_stale_spawn_input():
    # The simulation also verifies speed and actuator values on release.
    assert 'keys={"steering", "throttle", "brake"}' in bridge._SETUP
    assert 'input.event("parkingbrake",0' not in bridge._SETUP
    assert "apply(0,0,1,true)" in bridge._SETUP
    assert 'if p.source == "apex" then' in bridge._SETUP


def test_drive_mode_does_not_reselect_first_gear_when_moving():
    drive = bridge._SETUP.split("local function automaticDrive()", 1)[1]
    helper, rest = drive.split("function b.drive(", 1)
    assert "local inGear = (electrics.values.gearIndex or 0) > 0" in helper
    assert "if not inGear then drivetrain.shiftToGear(2) end" in helper
    assert rest.count("automaticDrive()") >= 2
    assert "if (electrics.values.gearIndex or 0) < 0 then" in rest


def test_one_pedal_change_belongs_only_to_automatic_driving():
    legacy = Beam({})._setup_script()
    explicit = Beam({"ev_two_pedal": True})._setup_script()
    assert legacy == bridge._SETUP == Beam({"ev_two_pedal": False})._setup_script()
    assert "local twoPedal = false" in legacy
    assert "local twoPedal = true" in explicit
    before, drive = explicit.split("function b.drive(", 1)
    assert "electrics.values.regenStrength = 0" not in before
    engage = drive.split("if not b.owners then", 1)[1].split("automaticDrive()", 1)[0]
    assert 'if twoPedal and type(electrics.values.regenStrength) == "number" then' in engage
    assert engage.index("b.savedRegen = electrics.values.regenStrength") < engage.index(
        "electrics.values.regenStrength = 0"
    )
    release = before.split("function b.release()", 1)[1].split("local function apply", 1)[0]
    assert "if electrics.values.regenStrength == 0 then" in release
    assert release.index("electrics.values.regenStrength = b.savedRegen") < release.index(
        "b.savedRegen = nil"
    )
    assert "if b.owners and obj:getSimTime() > b.validUntil then" in drive
    assert "b.release()" in drive.split("onReset = function()", 1)[1]


@pytest.mark.parametrize("case", ["running", "player", "other", "unknown", "wrong", "new", "ready"])
def test_reload_needs_paused_isolated_apex(case):
    seen = []

    def get_current(*, connect):
        assert not connect
        seen.append("current")
        return SimpleNamespace(name="free_roam" if case == "wrong" else "apex_springbok")

    def query(command, *, response):
        assert response and "getPhysicsRunning()" in command
        assert 'findObject("ego")' in command and "getPlayerVehicle(0)" in command
        assert "getTrafficList()" in command and "be:getObject(i)" in command
        assert "delete" not in command
        seen.append("paused")
        return case if case != "unknown" else None

    bng = SimpleNamespace(
        process=case == "new",
        scenario=SimpleNamespace(get_current=get_current),
        control=SimpleNamespace(queue_lua_command=query),
    )
    if case == "ready":
        bridge._check_scenario_reload(bng, "apex_springbok")
    else:
        with pytest.raises(RuntimeError):
            bridge._check_scenario_reload(bng, "apex_springbok")
    assert seen == (
        [] if case == "new" else ["current"] if case == "wrong" else ["current", "paused"]
    )


@pytest.mark.parametrize("launch,reuse", [(True, False), (False, True), (True, True)])
def test_reload_and_reuse_are_distinct(launch, reuse):
    b = Beam(
        {
            "level": "west_coast_usa",
            "launch": launch,
            "reuse_scenario": reuse,
            "reload_scenario": True,
        }
    )
    with pytest.raises(ValueError, match="rechargement"):
        b.__enter__()
