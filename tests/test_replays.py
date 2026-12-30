import io
import json
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from PIL import Image

from apex import replays
from apex.record import Journal, Record
from apex.ui import Dashboard


def sensor(t):
    return dict(
        t=t,
        pos=[1, 0, 0],
        forward=[1, 0, 0],
        vel=[2, 0, 0],
        steering_deg=5,
        throttle=0.25,
        brake=0.0,
        damage=0.0,
    )


def test_replay_keeps_a_pedal_press_separate_from_filtered_model_braking():
    event = dict(
        sensor=sensor(0) | dict(indicators=3, lamps=1),
        mode="Autonome",
        longitudinal=dict(model=-1.75, target=-0.5),
        pedal_request=0.8,
        cmd=dict(throttle=0.4),
    )
    tick = replays._tick(event, 0)
    assert tick["gas"] == 0.25
    assert tick["manual_gas"] == 0.8
    assert tick["model_accel"] == -1.75 and tick["effort"] == -0.5
    assert (tick["indicators"], tick["lamps"]) == (3, 1)
    event.update(pedal_request=0.0, status="Aide au démarrage")
    assert not replays._tick(event, 0)["manual_gas"]
    event.update(mode="Reprise manuelle", joystick_gas=0.75)
    manual = replays._tick(event, 0)
    assert manual["model_accel"] is None
    assert manual["effort"] == 0.25 and manual["manual_gas"] == 0.75


def test_old_drive_uses_measured_pedals_and_recorded_indicator_switch():
    event = dict(
        sensor=sensor(1) | dict(indicators=2),
        cmd=dict(intervention="Joystick · marche avant", throttle=0.5),
    )
    tick = replays._tick(event, 0)
    assert tick["model_accel"] is None and tick["effort"] == 0.25
    assert tick["manual_gas"] == 0.5 and tick["lamps"] == 2
    event.update(cmd=None, wheel=dict(connected=True, throttle=0.66))
    assert replays._tick(event, 0)["manual_gas"] == 0.66


def test_map_range_changes_gradually_in_recording_time_and_resets_at_cuts():
    ticks = [dict(t=i / 20, speed=v) for i, v in enumerate([0, 30, 30, 0, 0, 30, 30])]
    replays._map_ranges(ticks, [dict(t=0.25, kind="interruption")])
    ranges = [s["ahead_m"] for s in ticks]
    assert ranges[0] == 20.0
    assert ranges[0] < ranges[1] < ranges[2] < 21.0
    assert ranges[2] > ranges[3] > ranges[4] > 20.0
    assert ranges[5:] == [75.0, 75.0]


def test_slow_log_can_block_only_the_writer_and_reports_overflow():
    entered, resume = Event(), Event()
    writes = []

    class Slow:
        def write(self, line):
            entered.set()
            if not resume.wait(2.0):
                raise OSError("timeout")
            writes.append(line)

        def close(self):
            writes.append("closed")

    log = Journal(Slow(), capacity=2)
    try:
        log.write("one")
        assert entered.wait(1.0)
        for line in ("two", "three", "full"):
            log.write(line)
        assert not writes and log.dropped == 1
    finally:
        resume.set()
        stats = log.close()
    assert writes == ["one", "two", "three", "closed"]
    assert stats["written"] == 3 and stats["dropped"] == 1 and not stats["failed"]


def test_log_reports_failed_write_and_finishes_after_disk_recovers():
    class BrokenOnce(io.StringIO):
        def write(self, line):
            if line == "bad":
                raise OSError("I/O interrupted")
            return super().write(line)

    log = Journal(BrokenOnce())
    log.write("bad")
    log.write("good")
    stats = log.close()
    assert stats["written"] == stats["failed"] == 1
    assert not stats["dropped"] and stats["error"] == "I/O interrupted"


def test_log_captures_original_values_and_rejects_nonfinite_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Record, "monitor", lambda self: None)
    rec = Record("drive")
    observation = sensor(1.0)
    try:
        rec.write("tick", sensor=observation)
        observation["pos"][0] = 100.0
        with pytest.raises(ValueError):
            rec.write("tick", sensor=sensor(float("nan")))
        rec.write("tick", sensor=observation)
    finally:
        rec.close()
    items = list(replays.rows(rec.path))
    assert [r["sensor"]["pos"][0] for r in items] == [1.0, 100.0]
    assert items[0]["wall"] <= items[1]["wall"]
    summary = json.loads((rec.path / "summary.json").read_text())
    assert summary["journal"]["written"] == 2


def test_smaller_contacts_and_vehicle_reset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Record, "monitor", lambda self: None)
    rec = Record("drive")
    try:
        for t, damage in [
            (0.0, 0.0),
            (40.48, 12.0),
            (40.56, 14.06),
            (205.06, 18.0),
            (205.17, 33.53),
        ]:
            rec.record_damage(t, damage)
        assert rec.collisions == 0 and rec.damage_events == 2
        assert rec.damage_total == pytest.approx(33.53)
        rec.record_damage(205.2, 0.0)
        rec.record_damage(205.25, 21.0)
        rec.record_damage(205.3, 25.0)
    finally:
        rec.close()
    stats = json.loads((rec.path / "summary.json").read_text())
    assert stats["damage_spikes"] == 1 and stats["damage_events"] == 3
    assert stats["damage_total"] == pytest.approx(58.53)


def test_archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Record, "monitor", lambda self: None)
    root = tmp_path / "runs"
    monkeypatch.setattr(replays, "ROOT", root)
    rec = Record("drive")
    rec.write("config", config={"beam": {"level": "east_coast_usa"}}, label="Essai")
    rec.write("tick", sensor=sensor(3.0))
    rec.write("message", t=3.02, value="Wait", answer="Holding")
    rec.write(
        "plan",
        t=3.0,
        age=0.02,
        origin=[1, 0, 0],
        rotation=np.eye(3).tolist(),
        xyz=[[2, 0, 0]] * 64,
        accepted=False,
        reasoning="<NOMINAL>",
        metrics={"planner_ms": 4040},
        status="Destination",
        error="",
        rejection="Consigne remplacée",
    )
    rec.frame(3.02, {k: np.full((16, 24, 3), 110, np.uint8) for k in replays.NAMES})
    rec.close()
    assert not rec.dropped
    run = rec.path.name
    assert len(list(rec.path.glob("frames/*.jpg"))) == len(replays.NAMES)
    assert not list(rec.path.glob("frames/*.part"))
    ui = Dashboard(None, 0)
    try:
        base = "http://" + ui.server.address
        assert "Replay" in urlopen(base).read().decode()
        (info,) = json.load(urlopen(base + "/replay/list"))
        assert info["label"] == "Essai" and info["attempts"] == 1
        data = json.load(urlopen(base + "/replay/data/" + run))
        assert data["end"] == 3.02 and len(data["ticks"]) == 1
        assert data["notes"][0]["answer"] == "Holding" and data["notes"][0]["t"] == 3.02
        assert data["plans"][0]["points"][0] == [3, 0, 0]
        assert data["plans"][0]["error"] == "Consigne remplacée"
        for k in replays.NAMES:
            assert data["frames"][k] == [3.02]
            assert Image.open(urlopen(base + "/replay/frame/" + run + "/" + k + "/3.02")).size == (
                24,
                16,
            )
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/command", b'{"kind":"engage"}'))
        assert err.value.code == 403
        for path in ("/replay/data/..", "/replay/frame/" + run + "/x/3.02", "/state"):
            with pytest.raises(HTTPError) as err:
                urlopen(base + path)
            assert err.value.code == 404
    finally:
        ui.close()


def test_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    folder = tmp_path / "20261229-010101-drive"
    folder.mkdir()
    (folder / "drive.jsonl").write_text(
        json.dumps({"event": "tick", "sensor": sensor(1.0)}) + '\n{"truncated"'
    )
    np.savez(
        folder / "obs-1.0.npz",
        front_wide=np.zeros((2, 4, 8, 3), np.uint8),
        ts_front_wide=[0.500000001, 1.0],
    )
    (folder / "obs-2.npz").write_bytes(b"partial")
    data = replays.timeline(folder)
    assert data["frames"]["front_wide"] == [0.5, 1.0]
    assert data["frames"]["rear_right"] == []
    raw, mime = replays.get("/replay/frame/" + folder.name + "/front_wide/0.5", False)
    assert mime == "image/jpeg" and Image.open(io.BytesIO(raw)).size == (8, 4)


def test_archived_listing_only_reads_header_and_final_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    folder = tmp_path / "20261229-010101-drive"
    folder.mkdir()
    (folder / "drive.jsonl").write_text("header")
    (folder / "summary.json").write_text(
        json.dumps(dict(sim_seconds=219.5, plans=3981, arrived=True))
    )

    def once(path):
        yield dict(
            event="config", config={"beam": {"level": "test"}, "backend": "Springbok"}, label="long"
        )
        raise AssertionError("archived listing read tick data")

    monkeypatch.setattr(replays, "rows", once)
    (info,) = replays.listing()
    assert info["finished"] and info["arrived"] and info["level"] == "test"
    assert info["duration"] == 219.5 and info["attempts"] == 3981 and info["label"] == "long"


def test_timeline_preserves_armed_state_and_navigation_events(tmp_path):
    events = [
        dict(
            event="tick",
            sensor=sensor(1.0),
            wheel=dict(armed=True, steering_deg=11.0, connected=True),
        ),
        dict(event="reroute", before=250.0, after=273.0, t=1.1, count=1),
        dict(event="interruption", status="Commande expirée", t=1.2),
        dict(event="tick", sensor=sensor(1.3), wheel=dict(armed=False, connected=True)),
    ]
    (tmp_path / "drive.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events), encoding="utf-8"
    )
    data = replays.timeline(tmp_path)
    assert [s["wheel"]["armed"] for s in data["ticks"]] == [True, False]
    assert [e["kind"] for e in data["notes"]] == ["reroute", "interruption"]
    assert data["notes"][0]["answer"] == "+23 m"
    assert data["notes"][1]["value"] == "Commande expirée"


def test_springbok_uses_jpeg_index_without_opening_raw_archives(tmp_path, monkeypatch):
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    folder = tmp_path / "20261229-010102-drive"
    images = folder / "frames"
    images.mkdir(parents=True)
    log = folder / "drive.jsonl"
    log.write_text(json.dumps({"event": "tick", "sensor": sensor(1.0)}) + "\n")
    (folder / "obs-1.000.npz").write_bytes(b"raw")
    (images / "1050000-wide.part").write_bytes(b"writing")
    for key in ("narrow", "wide"):
        Image.new("RGB", (512, 256)).save(images / f"1000000-{key}.jpg")
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("raw NPZ read"))
    url = "/replay/data/" + folder.name
    content = replays.get(url, False)[0]
    assert replays.get(url, False)[0] is content
    for key in ("narrow", "wide"):
        assert json.loads(content)["frames"][key] == [1.0]
        buf, _ = replays.get(f"/replay/frame/{folder.name}/{key}/1", False)
        assert Image.open(io.BytesIO(buf)).size == (512, 256)
    # A growing session must not remain stuck at its first cached timeline.
    Image.new("RGB", (512, 256)).save(images / "1050000-wide.jpg")
    with log.open("a") as out:
        out.write(json.dumps({"event": "tick", "sensor": sensor(1.05)}) + "\n")
    assert json.loads(replays.get(url, False)[0])["frames"]["wide"] == [1.0, 1.05]


def test_clock_rollback_preserves_images_and_original_measurements(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Record, "monitor", lambda self: None)
    rec = Record("drive")
    try:
        rec.write("config", config={"beam": {"level": "city"}})
        for i in range(3):
            if i:
                rec.write("interruption", t=1.0, last_t=2.0, status="Horloge réinitialisée")
            rec.write("tick", sensor=sensor(1.0))
            rec.frame(1.0, {"wide": np.full((16, 24, 3), i * 90, np.uint8)})
            rec.write("message", t=1.1, value="Test")
            rec.write(
                "plan",
                t=1.1,
                age=0.04,
                origin=[1, 0, 0],
                rotation=np.eye(3).tolist(),
                xyz=None,
                accepted=False,
                reasoning="",
                metrics={},
                rejection="Exemple",
            )
            rec.write("tick", sensor=sensor(2.0))
    finally:
        rec.close()
    assert [row["sensor"]["t"] for row in replays.rows(rec.path) if "sensor" in row] == [
        1.0,
        2.0,
    ] * 3
    reply = replays.timeline(rec.path)
    assert np.allclose([t["t"] for t in reply["ticks"]], [1.0, 2.0, 2.001, 3.001, 3.002, 4.002])
    assert np.allclose([t["t"] for t in reply["plans"]], [1.14, 2.141, 3.142])
    assert np.allclose([t["t"] for t in reply["notes"]], [1.1, 2.001, 2.101, 3.002, 3.102])
    assert np.allclose(reply["frames"]["wide"], [1.0, 2.001, 3.002])
    for i, stamp in enumerate(reply["frames"]["wide"]):
        file, _ = replays.frames(rec.path)["wide"][stamp]
        with Image.open(file) as jpg:
            assert np.asarray(jpg).mean() == pytest.approx(i * 90, abs=1.0)


def test_replay_moments_are_independent_of_cached_header(tmp_path, monkeypatch):
    notes = tmp_path / "essais.json"
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    monkeypatch.setattr(replays, "NOTES", notes)
    folder = tmp_path / "20261229-123456-drive"
    folder.mkdir()
    (folder / "drive.jsonl").write_text(json.dumps({"event": "config", "config": {"beam": {}}}))
    (folder / "summary.json").write_text(
        json.dumps(dict(sim_seconds=40.0, plans=120, arrived=True))
    )
    assert not replays.listing()[0]["chapters"]
    moments = [dict(at=1.5, label="Le virage")]
    notes.write_text(json.dumps({folder.name: dict(chapters=moments)}))
    assert replays.listing()[0]["chapters"] == moments


def test_partial_itinerary_preserves_earlier_arrival_without_claiming_last(tmp_path, monkeypatch):
    from apex.beam import Telemetry
    from apex.supervision import Supervisor
    from apex.types import Pose
    from apex.wheel import WheelState

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Record, "monitor", lambda self: None)
    rec = Record("drive")
    monkeypatch.setattr(replays, "ROOT", rec.path.parent)
    sup = Supervisor(dict())
    try:
        rec.write("config", config={"beam": {"level": "test"}})
        for t, node, d, arrived in [
            (1.0, 4, 50.0, False),
            (1.1, 4, 4.0, True),
            (1.2, 4, 4.0, True),
            (1.3, 1, 300.0, False),
            (1.4, 1, 225.0, False),
        ]:
            s = Telemetry(
                t, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, 0.0
            )
            sup.nav.destination, sup.nav.remaining, sup.arrived = node, d, arrived
            sup.status = "Destination atteinte" if arrived else "Suivi de la trajectoire"
            rec.tick(s, Pose.from_sensor(s), None, sup, WheelState())
            if t == 1.2:
                rec.write("stage", t=t, value=node)
    finally:
        rec.close(sup)
    path = rec.path / "summary.json"
    values = json.loads(path.read_text())
    assert values["route_completion"] == pytest.approx(0.25)
    assert values["arrivals"] == 1 and not values["arrived"]
    assert replays.timeline(rec.path)["notes"][0]["value"] == "Étape atteinte · 4"
    # Legacy "arrived" tracked any earlier arrival during the session.
    values["arrived"] = True
    path.write_text(json.dumps(values))
    (info,) = replays.listing()
    assert info["finished"] and not info["arrived"]


@pytest.mark.parametrize("old", [True, False])
def test_virtual_label_uses_measured_initial_speed_and_stops_at_header(tmp_path, monkeypatch, old):
    (tmp_path / "summary.json").write_text(json.dumps(dict(sim_seconds=40.0, plans=30)))

    def fake_rows(path):
        start = "départ" if old else "départ souhaité"
        yield dict(
            event="config",
            config=dict(virtual_demo=True, beam={}),
            label=f"test · {start} 45 km/h · virtuel ×1",
        )
        yield dict(event="trial")
        yield dict(event="initial", speed=10.0, **({} if old else {"forward_speed": 9.0}))
        pytest.fail("the replay list should not scan benchmark ticks")

    monkeypatch.setattr(replays, "rows", fake_rows)
    meta = replays.summary(tmp_path, 1)
    assert meta["initial_kmh"] == (36.0 if old else 32.4)
    assert meta["rolling"] and "45 km/h" not in meta["label"]
    assert f"{meta['initial_kmh']:g} km/h" in meta["label"]


def test_route_overview_only_reads_numeric_road_geometry(tmp_path, monkeypatch):
    folder = tmp_path / "20261229-000000-drive"
    folder.mkdir()
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    path = "/replay/map/" + folder.name
    assert replays.get(path, False)[0] == b"{}"
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    archive = folder / "roads.npz"
    np.savez(archive, points=points, edges=np.array([[0, 1]]), labels=np.array(["unneeded"]))
    body, mime = replays.get(path, False)
    assert mime == "application/json"
    assert json.loads(body) == {"points": [[1.0, 2.0], [4.0, 5.0]], "edges": [[0, 1]]}
    for edges in (
        np.array([[1, 2]]),
        np.array([[-1, 0]]),
        np.array([[0.0, 1.0]]),
        np.array([[{}, {}]]),
    ):
        np.savez(archive, points=points, edges=edges)
        assert replays.get(path, False)[0] == b"{}"
    np.savez(archive, points=points * np.nan, edges=np.array([[0, 1]]))
    assert replays.get(path, False)[0] == b"{}"
    archive.write_bytes(b"partial")
    assert replays.get(path, False)[0] == b"{}"
    with pytest.raises(ValueError):
        replays.get("/replay/map/..", False)


def test_reference_trace_is_compact_seekable_and_invalidates_on_growth(tmp_path, monkeypatch):
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    folder = tmp_path / "20261229-000000-drive"
    folder.mkdir()
    log = folder / "drive.jsonl"

    def event(t, x):
        return (
            json.dumps(
                dict(
                    event="tick",
                    sensor=dict(sensor(t), pos=[x, 8.0, 3.0]),
                    wheel={"steering_deg": -2.0},
                    mode="Autonome",
                )
            )
            + "\n"
        )

    log.write_text(event(8.0, 7.0) + event(8.1, 7.5) + event(8.2, 8.5) + event(8.3, 8.5))

    def trace():
        payload, mime = replays.get("/replay/trace/" + folder.name, False)
        assert mime == "application/json"
        return json.loads(payload)

    assert trace() == [
        [0.0, 7.0, 8.0, 3.0, 1.0, 0.0],
        [0.2, 8.5, 8.0, 3.0, 1.0, 0.0],
        [0.3, 8.5, 8.0, 3.0, 1.0, 0.0],
    ]
    with log.open("a") as out:
        out.write(
            json.dumps(dict(event="interruption", replay_offset=9.0)) + "\n" + event(0.1, 10.0)
        )
    assert trace()[-1] == [1.1, 10.0, 8.0, 3.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        replays.get("/replay/trace/..", False)
