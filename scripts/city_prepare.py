"""Open the isolated West Coast scenario once, verify sensors and keep it paused."""

import json
from pathlib import Path

from apex.navigation import GRAPH, query
from apex.realtime_beam import RealTimeBeam
from apex.wheel import Wheel

if __name__ == "__main__":
    cfg = json.loads(Path("configs/city.json").read_text())
    with RealTimeBeam(cfg["beam"], wheel_cfg=cfg["wheel"]) as beam:
        print("BeamNG", beam.bng.process.pid, beam.read())
        Path(".artifacts/city-graph.json").write_text(json.dumps(query(beam.bng, GRAPH)))
        current = beam.bng.scenario.get_current(connect=False)
        print(
            "Scenario",
            current.name,
            current.level,
            getattr(current.level, "name", None),
            current.path,
        )
        print("Camera", list(beam.bng.camera.get_player_modes(beam.vehicle)))
        with Wheel(cfg["wheel"]) as wheel:
            print(wheel.snapshot())
