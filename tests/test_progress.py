import json
from datetime import datetime

import pytest

from apex import replays


@pytest.fixture
def reports(tmp_path, monkeypatch):
    folder = tmp_path / "reports"
    monkeypatch.setattr(replays, "NOTES", folder / "essais.json")
    return folder


@pytest.mark.parametrize("live", [False, True])
def test_tracker_routes_and_replay_link(live, reports):
    html, mime = replays.get("/replay/suivi", live)
    assert mime.startswith("text/html")
    assert b"/replay/suivi.json" in html and b"Suivi des essais" in html
    assert b"/replay/suivi" in replays.get("/replay", live)[0]
    content, mime = replays.get("/replay/suivi.json", live)
    assert mime.startswith("application/json")
    data = json.loads(content)
    datetime.fromisoformat(data["date"] + "T" + data["time"])
    assert data["items"] == []
    assert not reports.exists()


@pytest.mark.parametrize("live", [False, True])
def test_tracker_reads_local_report_on_each_request(live, reports):
    reports.mkdir()
    replays.NOTES.write_bytes(b'{"private": true}')
    assert json.loads(replays.get("/replay/suivi.json", live)[0])["items"] == []
    report = reports / "suivi.json"
    task = dict(
        id="TEST-1",
        priority="Normale",
        status="À vérifier",
        area="Replay",
        title="Vérifier le lien",
        finding="Le trajet est enregistré.",
        check="Ouvrir la vidéo au bon moment.",
        replay=dict(run="20250101-120000-drive", at=2.5, label="Virage"),
    )
    content = json.dumps(
        dict(date="2025-01-01", time="12:30", items=[task]), ensure_ascii=False
    ).encode()
    report.write_bytes(content)
    assert replays.get("/replay/suivi.json", live)[0] == content
    assert report.read_bytes() == content


@pytest.mark.parametrize(
    "path",
    [
        "/replay/suivi/../essais.json",
        "/replay/essais.json",
        "/replay/suivi.json/anything",
        "/replay/suivi/other.json",
    ],
)
def test_tracker_does_not_expose_other_reports(path):
    with pytest.raises(ValueError):
        replays.get(path, False)
