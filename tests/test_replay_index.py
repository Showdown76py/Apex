"""Refresh recording metadata while a drive is still being written."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from apex import replays


@pytest.fixture
def live(tmp_path, monkeypatch):
    folder = tmp_path / "20261229-123456-drive"
    folder.mkdir()
    monkeypatch.setattr(replays, "ROOT", tmp_path)
    monkeypatch.setattr(replays, "NOTES", tmp_path / "notes.json")
    log = folder / "drive.jsonl"
    log.write_bytes(
        b'{"event":"config","config":{"beam":{},"backend":"Springbok"}}\n'
        b'{"event":"tick","sensor":{"t":10}}\n'
        b'{"event":"plan","t":11,"age":0.1}\n'
    )
    return log


def test_partial_line_and_rollover_then_complete(live):
    with live.open("ab") as out:
        out.write(b'{"event":"ti')
    (item,) = replays.listing()
    assert item["attempts"] == 1 and not item["finished"]
    assert item["duration"] == pytest.approx(1.1)
    assert replays._index[live.parent][3].position == live.stat().st_size - len(b'{"event":"ti')
    with live.open("ab") as out:
        out.write(
            b'ck","sensor":{"t":12}}\n{"event":"interruption","replay_offset":12.001}\n'
            b'{"event":"plan","t":0.2,"age":0.1}\n'
            b'{"event":"tick","sensor":{"t":1}}'
        )
    (item,) = replays.listing()
    assert item["duration"] == pytest.approx(3.001) and item["attempts"] == 2
    with live.open("ab") as out:
        out.write(b'\n{"event":"tick","sensor":{"t":2}}\n')
    (item,) = replays.listing()
    assert item["duration"] == pytest.approx(4.001) and item["attempts"] == 2
    meta = live.parent / "summary.json"
    meta.write_text('{"sim_seconds":')
    assert not replays.listing()[0]["finished"]
    meta.write_text(json.dumps(dict(sim_seconds=5.0, plans=4, arrived=True)))
    (item,) = replays.listing()
    assert (
        item["duration"] == 5.0 and item["attempts"] == 4 and item["finished"] and item["arrived"]
    )


def test_only_new_records_are_scanned_once(live, monkeypatch):
    calls = []
    original = replays._Progress.advance

    def count(progress, folder):
        calls.append(progress.position)
        original(progress, folder)

    monkeypatch.setattr(replays._Progress, "advance", count)
    size = live.stat().st_size
    replays.listing()
    with live.open("ab") as out:
        out.write(b'{"event":"plan","t":11,"age":0.7}\n')
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda _: replays.listing(), range(10)))
    assert all(items[0]["attempts"] == 2 for items in results)
    assert calls == [0, size]


@pytest.mark.parametrize("extra", [0, 20])
def test_rewrite_and_delete(live, extra):
    assert replays.listing()[0]["attempts"] == 1
    live.write_bytes(
        b'{"event":"tick","sensor":{"t":30}}\n' + b'{"event":"tick","sensor":{"t":31}}\n' * extra
    )
    (item,) = replays.listing()
    assert item["duration"] == (1.0 if extra else 0.0) and item["attempts"] == 0
    assert item["backend"] != "Springbok"
    live.unlink()
    assert not replays.listing() and live.parent not in replays._index


def test_bad_neighbour_does_not_hide_replays(live):
    folder = live.parent.parent / "20261229-111111-drive"
    folder.mkdir()
    (folder / "drive.jsonl").write_text('{"event":"config","config":null}\n')
    assert [r["id"] for r in replays.listing()] == [live.parent.name]
