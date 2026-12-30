"""Strict JSONL reader for offline audits that must surface malformed records."""

import json


def drive_events(path, *, complete_only=False):
    """Some recordings end mid-write. Only skip unfinished objects when requested."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if complete_only and not line.endswith("}\n"):
                continue
            yield json.loads(line)
