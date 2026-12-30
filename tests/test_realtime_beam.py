"""Transport fakes only. Neither BeamNGpy nor a device is opened here."""

from types import SimpleNamespace

import numpy as np
import pytest

from apex.realtime_beam import _NORMAL_CLOCK, _VE_RELEASE, RealTimeBeam


def telemetry(t, reset=0):
    return f"{t},1,2,3,0,1,0,0,0,1,0,0,0,0,0,0,0,1,{reset}"


def fixture(**cfg):
    beam = RealTimeBeam({"hz": 20, **cfg})
    log = []
    raw = np.zeros((608, 1024, 4), dtype=np.uint8)

    class Camera:
        def set_max_pending_requests(self, count):
            log.append(("max_requests", count))

        def stream_raw(self):
            return {"colour": memoryview(raw).cast("B")}

    class VE:
        t = 1.0
        status = "ok"

        def queue_lua_command(self, command, response):
            log.append(command)
            if command == "return apexBridge.read()":
                return telemetry(self.t)
            return "ok"

        def send(self, command):
            log.append(command)

            def recv(name):
                log.append(name)
                return {"resp": self.status + "|" + telemetry(self.t, int(self.status != "ok"))}

            return SimpleNamespace(recv=recv)

    beam._paused = beam._installed = True
    beam.cameras = {"combined": Camera()}
    beam.vehicle = VE()
    beam.vehicle.connection = beam.vehicle
    beam.bng = SimpleNamespace(
        settings=SimpleNamespace(
            set_nondeterministic=lambda: log.append("nondeterministic"),
            remove_step_limit=lambda: log.append("unlimited"),
            set_deterministic=lambda hz, speed_factor: log.append((hz, speed_factor)),
        ),
        control=SimpleNamespace(
            resume=lambda: log.append("resume"),
            pause=lambda: log.append("pause"),
            queue_lua_command=lambda cmd, response: log.append(cmd) or "ok",
        ),
    )
    return beam, log, raw


def test_continuous_setup_and_repeat_trial_without_recreating_camera():
    b, log, raw = fixture(rt_camera_hz=25)
    camera = b.cameras["combined"]
    assert b._camera_transport() == {
        "is_using_shared_memory": True,
        "is_streaming": True,
        "requested_update_time": 0.04,
    }
    assert b.single and b.resolution == (1024, 608) and not b._pipeline
    b.start_realtime()
    assert (
        b.realtime
        and not b._paused
        and log[-4:] == ["nondeterministic", "unlimited", _NORMAL_CLOCK, "resume"]
    )
    assert (
        "setSimulationTimeScale(1)" in _NORMAL_CLOCK
        and "getPhysicsSpeedFactor()==0" in _NORMAL_CLOCK
    )
    with pytest.raises(RuntimeError):
        b.start_realtime()
    with pytest.raises(RuntimeError):
        b.step()
    b.stop_realtime()
    assert not b.realtime and b._paused and log[-2:] == ["pause", (120, 1)]
    raw[:] = 65
    b.start_realtime()
    assert b.cameras["combined"] is camera
    assert b.capture_fresh(b.read()) is None  # old data from a previous trial
    b.stop_realtime()


def test_realtime_copy_requires_distinct_and_consistent_frame_without_rpc():
    b, log, raw = fixture()
    b.start_realtime()
    sensor = b.read()
    start = len(log)
    assert b.capture_fresh(sensor) is None
    raw[:] = [4, 65, 155, 255]
    paired, images = b.capture_fresh(sensor)
    assert paired is sensor and len(log) == start
    raw[:] = 0
    assert b.capture_fresh(sensor) is None
    for frame in images.values():
        assert frame.shape == (256, 512, 3) and frame.flags.c_contiguous
        assert (frame == [4, 65, 155]).all()
    b.vehicle.t = 1.05
    second = b.read()
    assert b.capture_fresh(second) is None

    def unstable():
        # A single bit in the last byte must be checked, even outside both crops.
        raw[-1, -1, -1] ^= 1
        return {"colour": memoryview(raw).cast("B")}

    b.cameras["combined"].stream_raw = unstable
    assert b.capture_fresh(second) is None
    assert b.stats["unstable"] == b.stats["duplicate"] == b.stats["empty"] == 1
    b.cameras["combined"].stream_raw = lambda: {"colour": bytes(15)}
    with pytest.raises(ValueError):
        b.capture_fresh(second)
    b._read_wall -= 1
    assert b.capture_fresh(second) is None


def test_exchange_is_nonblocking_until_read_and_brake_has_priority():
    b, log, _ = fixture(rt_max_age=0.2)
    b.start_realtime()
    init = log[1]
    assert "b.reset ~= generation" in init and "now > b.validUntil" in init
    assert "b.release()" in init and "source + 0.200000000" in init
    assert b.read().t == 1.0
    b.source_t = 0.91
    b.control(0.25, 0.6, 0.2)
    assert b.source_t is None and b._owned
    assert log[-1] == dict(
        type="QueueLuaCommandVE",
        resp=True,
        chunk="return apexBridge.rtControl(1.000000000000,0.910000000000,0,-0.25000000,0.00000000,0.20000000)",
    )
    with pytest.raises(RuntimeError):
        b.control(0.2, 0.0, 0.0)
    b.vehicle.t = 1.05
    assert b.read().t == 1.05 and log[-1] == "ExecutedLuaChunkVE"
    assert b.stats["accepted"] == 1 and not b._pending
    assert b.stats["sample_age_ms"] == {"p50": 50.0, "p95": 50.0, "max": 50.0}
    assert b.stats["source_age_ms"]["max"] == 140.0
    b.control(0.1, 0.2, 0.0)
    b.vehicle.t = 1.10
    b.vehicle.status = "watchdog"
    assert b.read().reset_id == 1 and b.last_rejection == "watchdog"
    assert b.stats["rejected"] == 1 and not b._owned
    assert b.stats["age_samples"] == 1


def test_slow_wall_ack_forces_fresh_telemetry_and_stats_reset(monkeypatch):
    b, log, _ = fixture()
    b.start_realtime()
    now = [1.0]
    monkeypatch.setattr("apex.realtime_beam.time", SimpleNamespace(perf_counter=lambda: now[0]))
    b.read()
    b.control(0.25, 0.6, 0.0)
    b.vehicle.t = 1.01
    now[0] += 0.08
    b.read()
    assert log[-1] == "return apexBridge.read()"
    assert b.stats["ack_wall_ms"]["max"] == 80.0
    assert b.stats["sample_age_ms"]["p95"] == 10.0
    assert b.stats["extra_reads"] == 1
    b.stop_realtime()
    b.start_realtime()
    assert b.stats["age_samples"] == b.stats["commands"] == 0
    assert "source_age_ms" not in b.stats


def test_manual_release_is_sent_before_draining_pending_command():
    b, log, _ = fixture()
    b.start_realtime()
    b.read()
    b.control(0.0, 0.2, 0.0)
    b.source_t = 1.0
    b.release()
    assert log[-2:] == [_VE_RELEASE, "ExecutedLuaChunkVE"]
    assert b._pending is None and not b._owned and b.source_t is None
    assert b.stats["accepted"] == b.stats["commands"] == 1
    assert b.stats["extra_reads"] == 0
    b.release()
    assert log.count(_VE_RELEASE) == 1
    b.control(0.0, 0.1, 0.0)
    b.stop_realtime()
    assert log[-4:] == [_VE_RELEASE, "ExecutedLuaChunkVE", "pause", (120, 1)]


def test_rejected_command_acknowledged_on_shutdown():
    b, log, _ = fixture()
    b.start_realtime()
    b.read()
    b.control(0.25, 0.6, 0.0)
    b.vehicle.status = "stale"
    b.stop_realtime()
    assert b.last_rejection == "stale"
    assert b.stats["rejected"] == b.stats["commands"] == 1
    assert b.stats["accepted"] == b.stats["age_samples"] == 0
    assert log[-4:] == [_VE_RELEASE, "ExecutedLuaChunkVE", "pause", (120, 1)]


def test_failed_realtime_transition_restores_stepped_mode():
    b, log, _ = fixture()

    def broken():
        raise RuntimeError("GE")

    b.bng.settings.remove_step_limit = broken
    with pytest.raises(RuntimeError, match="GE"):
        b.start_realtime()
    assert b._paused and not b.realtime and "resume" not in log
    assert log[-2:] == ["pause", (120, 1)]


def test_duplicate_ve_time_requests_extra_sample_and_nonfinite_data_releases():
    b, log, _ = fixture()
    b.start_realtime()
    b.read()
    b.control(0.2, 0.0, 0.0)
    b.read()
    assert log[-1] == "return apexBridge.read()" and b.stats["extra_reads"] == 1
    with pytest.raises(ValueError):
        b.control(float("nan"), 0.0, 0.0)
    assert not b._owned and log[-1] == _VE_RELEASE


@pytest.mark.parametrize(
    "cfg", [{"rt_camera_hz": 0.0}, {"rt_max_age": 0.31}, {"rt_max_age": float("nan")}]
)
def test_realtime_rejects_invalid_safety_limits(cfg):
    with pytest.raises(ValueError):
        RealTimeBeam(cfg)
