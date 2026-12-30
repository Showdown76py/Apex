"""Camera-only, no vehicle control or state queries."""

import json

import numpy as np
import pytest

from apex.types import Pose
from apex.vision import VisualSignals, classify
from scripts.survey_lamps import triangulate


def test_recover_housing_from_multiple_camera_positions():
    lamp = np.array([43.0, -2.0, 6.4])
    observations = []
    for pos in (np.array([0.0, 0.0, 1.3]), np.array([7.0, 1.0, 1.3]), np.array([19.0, 0.0, 1.5])):
        delta = lamp - pos
        u, v = [256.0, 151.8] - 455.0 * delta[1:] / delta[0]
        observations.append((pos, np.eye(3), u, v))
    recovered, residuals = triangulate(observations)
    assert recovered == pytest.approx(lamp)
    assert max(residuals) < 1.0e-6
    with pytest.raises(ValueError):
        triangulate(observations[:2])
    with pytest.raises(ValueError):
        triangulate([observations[0]] * 3)


def test_wrong_camera_slot_and_ambiguous_light_are_not_green():
    rgb = np.zeros((256, 512, 3), np.uint8)
    rgb[:] = 45
    local = [24.0, 0.0, 0.0]
    rgb[156:161, 253:260] = [190, 222, 247]
    assert classify(rgb, local)[0] == "unknown"
    rgb[156:161, 253:260] = [46, 170, 151]
    assert classify(rgb, local)[0] == "go"
    rgb[156:161, 253:260] = 45
    rgb[144:149, 253:260] = [186, 97, 96]
    assert classify(rgb, local)[0] == "stop"
    assert classify(rgb, [70.0, 0.0, 0.0])[0] == "unknown"


def test_missing_survey_gives_no_annotations(tmp_path, monkeypatch):
    monkeypatch.setattr("apex.vision.SIGNAL_MAP_DIR", tmp_path)
    signals = VisualSignals({"beam": {"level": "sample"}, "signal_map": True})
    pose = Pose(0.0, np.zeros(3), np.eye(3), 0.0)
    assert signals.observe(pose) == {}


def test_light_without_a_surveyed_lamp_stays_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr("apex.vision.SIGNAL_MAP_DIR", tmp_path)
    light = {"id": "A", "kind": "light", "pos": [5.0, 0.0, 0.0], "dir": [1.0, 0.0]}
    survey = {"level": "sample", "features": [light]}
    (tmp_path / "sample.json").write_text(json.dumps(survey), encoding="utf-8")
    signals = VisualSignals({"beam": {"level": "sample"}, "signal_map": True})
    pose = Pose(0.0, np.zeros(3), np.eye(3), 0.0)
    assert signals.observe(pose, np.zeros((256, 512, 3), np.uint8)) == {
        "id": "A",
        "pos": light["pos"],
        "action": "unknown",
        "source": "camera",
    }


@pytest.mark.parametrize("content", ["{", '{"level": "other", "features": []}'])
def test_invalid_local_survey_is_rejected(tmp_path, monkeypatch, content):
    monkeypatch.setattr("apex.vision.SIGNAL_MAP_DIR", tmp_path)
    (tmp_path / "sample.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        VisualSignals({"beam": {"level": "sample"}, "signal_map": True})


def test_reprojected_annotations_have_geometry_only(local_signal_map):
    data = json.loads(local_signal_map.read_text(encoding="utf-8"))
    fitted = [x for x in data["features"] if "lamp" in x]
    assert len(fitted) >= 5
    for f in fitted:
        assert f["kind"] == "light" and set(f) == {"id", "kind", "pos", "dir", "lamp"}
        assert np.isfinite(f["lamp"]).all() and len(f["lamp"]) == 3
