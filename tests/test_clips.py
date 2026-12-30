"""Replay clips use archived frames only, never the driving or wheel service."""

import json
import re
import shutil
import subprocess
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from PIL import Image

from apex import exports, replays
from apex.clip import Clip, interval, stamp
from apex.ui import Dashboard
from scripts.export_drive import Cancelled, export


@pytest.fixture
def saved(tmp_path, monkeypatch):
    folder = tmp_path / "20260121-112233-drive"
    (folder / "frames").mkdir(parents=True)
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    rows = [dict(event="config", config={"beam": {}, "backend": "Springbok"})]
    for i in range(13):
        t = 35.25 + i / 10
        sensor = dict(
            t=t,
            pos=[float(i), 0.0, 0.0],
            forward=[1.0, 0.0, 0.0],
            vel=[10.0, 0.0, 0.0],
            throttle=0.4 if i < 4 else 0.0,
            brake=0.55 if i >= 4 else 0.0,
            steering_deg=i * 10.0,
            damage=0.0,
        )
        rows.append(dict(event="tick", sensor=sensor, mode="Autonome", cmd=dict(target=12.0)))
        if i == 0:
            rows.append(
                dict(
                    event="plan",
                    t=t,
                    age=0.22,
                    origin=sensor["pos"],
                    rotation=np.eye(3).tolist(),
                    accepted=True,
                    xyz=[[j * 0.5, 0.1 * j, 0.0] for j in range(33)],
                    metrics={},
                    action=[0.6, 1.0],
                    reasoning="",
                    error="",
                )
            )
        if i in (0, 5, 9):
            c = {0: "red", 5: "green", 9: "blue"}[i]
            Image.new("RGB", (50, 25), c).save(folder / "frames" / f"{round(t * 1e6)}-wide.jpg")
    (folder / "drive.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return folder


@pytest.mark.parametrize(
    "a,b",
    [
        (0, 0),
        (0.3, 0.2),
        (-0.1, 0.1),
        (0.0, 1.0011),
        (True, 1.0),
        (0.0, float("nan")),
        (None, 1.0),
        (0.0, "1"),
        (float("inf"), 1.0),
    ],
)
def test_bad_intervals(a, b):
    with pytest.raises(ValueError):
        interval(1.0, a, b)


def test_timestamps_are_relative_and_end_is_exclusive(saved):
    assert stamp(59.999) == "01:00,00"
    assert interval(1.05, 0.05, None) == (0.05, 1.05, 20)
    clip = Clip(saved, "wide", 0.25, 0.95)
    assert clip.count == 14 and clip.limit == pytest.approx(36.2)
    assert clip.render(0).size == (1280, 720)
    assert clip.render(0).getpixel((22, 20))[0] > 225
    assert clip.render(4).getpixel((22, 20))[0] > 225
    assert clip.render(5).getpixel((22, 20))[1] > 110
    assert clip.render(13).getpixel((22, 20))[2] > 220
    assert clip.ready[0] == pytest.approx(35.47)
    assert clip.travel[clip.last - 1] - clip.travel[clip.first] == 7.0
    with pytest.raises(ValueError, match="caméra"):
        Clip(saved, "narrow", 0.0, 1.0)


def test_trim_preserves_current_prediction_until_a_real_break(saved):
    # Captured at 0 s, available at 0.22 s. The selected start is at 0.35 s.
    full = Clip(saved, "wide")
    cut = Clip(saved, "wide", 0.35, 0.95)

    def legend(frame):
        return frame.getpixel((922, 29))

    assert legend(full.render(7)) == legend(cut.render(0))
    assert legend(cut.render(0)) != legend(cut.render(10))


def test_clip_preserves_the_pedal_source_blink_phase_and_framing_on_seek(saved):
    p = saved / "drive.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    for i, row in enumerate(r for r in rows if r["event"] == "tick"):
        row["sensor"].update(indicators=3, lamps=1 if i < 5 else 2, vel=[i, 0, 0])
        row["pedal_request"] = 0.8 if i < 5 else 0
        row["longitudinal"] = dict(model=-1.75 if i < 5 else 1.75)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    full = Clip(saved, "wide")
    cut = Clip(saved, "wide", 0.3, 0.9)
    after = cut.render(6)
    before = cut.render(0)
    assert before.getpixel((720, 559)) == (18, 147, 108)
    assert after.getpixel((790, 559)) == (22, 28, 35)
    assert before.getpixel((50, 626)) == after.getpixel((168, 626)) == (0, 153, 99)
    assert before.getpixel((168, 626)) == after.getpixel((50, 626))
    assert before.getpixel((622, 625)) != after.getpixel((622, 625))
    # The dashed trail stops at the clip boundaries. Compare the grid and
    # scale to the left of the trail, then seek back to the same frame.
    scale = (880, 55, 1030, 440)
    assert before.crop(scale).tobytes() == full.render(6).crop(scale).tobytes()
    assert after.tobytes() == cut.render(6).tobytes()


def test_trace_break_does_not_add_teleport_distance(saved):
    p = saved / "drive.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    for row in rows:
        if row["event"] == "tick" and row["sensor"]["t"] > 35.7:
            row["sensor"]["pos"][0] += 100.0
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    clip = Clip(saved, "wide")
    assert clip.cuts.tolist() == [5]
    assert clip.travel[-1] == 11.0
    # An otherwise recent plan cannot be drawn after a teleport.
    assert clip.render(9).getpixel((922, 29)) != clip.render(10).getpixel((922, 29))


@pytest.mark.parametrize(
    "request_range,expected",
    [
        (None, (0, 99)),
        ("bytes=7-12", (7, 12)),
        ("bytes=-12", (88, 99)),
        ("bytes=18-", (18, 99)),
        ("bytes=12-120", (12, 99)),
        ("bytes=-120", (0, 99)),
    ],
)
def test_media_ranges(request_range, expected):
    assert exports.byte_range(request_range, 100) == expected


@pytest.mark.parametrize(
    "request_range",
    ["bytes=9-3", "bytes=-0", "bytes=-", "bytes=100-", "items=1-2", "bytes=1-3,4-5"],
)
def test_invalid_ranges(request_range):
    with pytest.raises(ValueError):
        exports.byte_range(request_range, 100)


def test_service_auth_and_streaming(saved, monkeypatch):
    svc = Dashboard(None, 0)
    base = "http://" + svc.server.address

    def request(url, body=None, token="bad"):
        return urlopen(
            Request(
                base + url,
                json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json", "X-Replay": token},
            ),
            timeout=4,
        )

    try:
        page = request("/replay").read().decode()
        token = re.search(r'<meta name="replay-token" content="([^"]+)">', page)[1]
        assert token != "__EXPORT_TOKEN__" and "clipToggle" in page
        assert request("/replay/clip.js").read().startswith(b"/* Replay")
        assert "text/css" in request("/replay/clip.css").headers["Content-Type"]
        spec = dict(run=saved.name, view="wide", start=0.1, end=0.35)
        for route, bad, status in [
            ("/command", dict(kind="engage"), 403),
            ("/replay/export", spec, 403),
        ]:
            with pytest.raises(HTTPError) as err:
                request(route, bad)
            assert err.value.code == status
        for changes in (
            dict(run="../"),
            dict(view="../x"),
            dict(start=-2),
            dict(end=0.1),
            dict(end=False),
        ):
            with pytest.raises(HTTPError) as err:
                request("/replay/export", spec | changes, token)
            assert err.value.code == 400
        hold = Event()

        def fake(job):
            hold.wait(2.0)

        monkeypatch.setattr(svc.exports, "_encode", fake)
        res = json.load(request("/replay/export", spec, token))
        key = res["id"]
        assert res["status"] == "pending"
        assert json.load(request("/replay/export", spec, token))["id"] == key
        with pytest.raises(HTTPError) as err:
            request("/replay/export", spec | dict(end=0.5), token)
        assert err.value.code == 409
        job_url = "/replay/export/" + key
        assert json.load(request(job_url + "/cancel", {}, token))["status"] == "cancelling"
        hold.set()
        svc.exports.worker.join(2.0)
        target = svc.exports._file(res)
        target.parent.mkdir()
        target.write_bytes(bytes(range(200)))
        with svc.exports.lock:
            svc.exports.active = None
            svc.exports.jobs[key].update(status="ready")
        assert json.load(request(job_url))["status"] == "ready"
        assert json.load(request("/replay/export"))[0]["id"] == key
        with urlopen(
            Request(base + job_url + "/preview", headers={"Range": "bytes=20-60"})
        ) as media:
            assert media.status == 206 and media.headers["Content-Range"] == "bytes 20-60/200"
            assert media.read() == bytes(range(20, 61))
            assert media.headers["Content-Disposition"].startswith("inline;")
        with request(job_url + "/file") as media:
            assert media.headers["Content-Type"] == "video/mp4"
            assert media.headers["Content-Disposition"].startswith("attachment;")
            assert media.read() == bytes(range(200))
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + job_url + "/preview", headers={"Range": "bytes=200-"}))
        assert err.value.code == 416
    finally:
        svc.close()


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="FFmpeg unavailable")
def test_real_h264_and_abort_leave_no_partials(saved):
    key = "a" * 24
    calls = []
    path = export(
        saved.name,
        "wide",
        start=0.15,
        end=0.95,
        job=key,
        progress=lambda i, n: calls.append((i, n)),
    )
    assert calls[0] == (0, 16) and calls[-1] == (16, 16)
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    (stream,) = info["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert float(stream["duration"]) == pytest.approx(0.8) and int(stream["nb_frames"]) == 16
    assert b"moov" in path.read_bytes()[:256]
    cancel = Event()
    with pytest.raises(Cancelled):
        export(
            saved.name,
            "wide",
            start=0.1,
            end=0.5,
            job="b" * 24,
            progress=lambda i, n: cancel.set(),
            cancel=cancel,
        )
    assert list(path.parent.iterdir()) == [path]


def test_video_history_is_per_drive_and_restored_after_restart(saved):
    folder = saved / "clips"
    folder.mkdir()
    wanted = [
        exports.output_file(saved, "wide", a, b, k * 24)
        for a, b, k in [(0.0, 1.2, "a"), (0.175, 0.8, "b")]
    ]
    for path in wanted:
        path.write_bytes(b"finished")
    for name in [
        "notes.mp4",
        "Apex-20010101-000000-wide-0-200-ababddef.mp4",
        "Apex-20260121-112233-unknown-1-2-cacacaca.mp4",
        "Apex-20260121-112233-wide-5-1-cacacaca.mp4",
        "rendering.part.mp4",
    ]:
        (folder / name).write_bytes(b"other")
    exports.output_file(saved, "wide", 0.0, 0.5, "c" * 24).touch()
    for _ in range(2):
        svc = exports.ExportService()
        try:
            videos = svc.history(saved.name)
            assert len(videos) == 2 and svc.history(saved.name) == videos
            assert {v["filename"] for v in videos} == {p.name for p in wanted}
            assert {v["start"] for v in videos} == {0.0, 0.175}
            assert all(svc.download(v["id"]) in wanted for v in videos)
            assert not svc.history("20260121-112234-drive")
            with pytest.raises(ValueError):
                svc.history("../")
        finally:
            svc.close()


def test_history_http_survives_file_removal(saved):
    path = exports.output_file(saved, "wide", 0.0, 1.2, "a" * 24)
    path.parent.mkdir()
    path.write_bytes(b"video")
    dash = Dashboard(None, 0)
    try:
        base = "http://" + dash.server.address + "/replay/export/"
        url = base + "history/" + saved.name
        (item,) = json.load(urlopen(url, timeout=2))
        source = base + item["id"] + "/file"
        assert urlopen(source, timeout=2).read() == b"video"
        path.unlink()
        assert json.load(urlopen(url, timeout=2)) == []
        with pytest.raises(HTTPError) as err:
            urlopen(source, timeout=2)
        assert err.value.code == 404
    finally:
        dash.close()
