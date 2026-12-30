import pytest


@pytest.fixture
def openpilot_checkout():
    """A missing checkout is optional. A broken checkout should fail its tests."""
    from apex.spring import OPENPILOT

    if not OPENPILOT.exists():
        pytest.skip("Local openpilot v1.0 checkout required (see docs/testing.md)")
    return OPENPILOT


@pytest.fixture
def local_signal_map():
    from apex.vision import SIGNAL_MAP_DIR

    path = SIGNAL_MAP_DIR / "west_coast_usa.json"
    if not path.exists():
        pytest.skip("Local West Coast signal survey required (see docs/testing.md)")
    return path
