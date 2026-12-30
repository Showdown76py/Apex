import pytest

from scripts import setup_springbok as setup


@pytest.fixture
def source_requests(monkeypatch, tmp_path):
    requests = []
    monkeypatch.setattr(setup, "sources", requests.append)
    monkeypatch.setattr(setup, "MODEL_DIR", tmp_path / "weights")
    monkeypatch.setattr(setup, "SOURCE", setup.MODEL_DIR / "source.onnx")
    monkeypatch.setattr(setup, "download", lambda: pytest.fail("Unexpected model download"))
    return requests


@pytest.mark.parametrize("offline", [False, True])
def test_sources_only_verifies_checkout_without_model_files(offline, source_requests, capsys):
    args = ["--sources-only"]
    if offline:
        args.append("--offline")
    setup.main(args)
    assert source_requests == [offline]
    assert setup.COMMIT in capsys.readouterr().out
    assert not setup.MODEL_DIR.exists()


@pytest.mark.parametrize("graph", ["--compact", "--pooled"])
def test_conflicting_options_fail_before_checkout(graph, source_requests):
    with pytest.raises(SystemExit) as exc:
        setup.main(["--sources-only", graph])
    assert exc.value.code == 2
    assert not source_requests
