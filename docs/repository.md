# What belongs in Git

Commit source, scripts, documentation, shared profiles and small test fixtures.
The [G29 fixture](../tests/fixtures/g29_runout.json) keeps numeric samples for
regression tests. Full wheel logs and driving sessions stay local.

| Local files | What they contain |
| --- | --- |
| `.artifacts/` | BeamNG.tech, its user profile, model downloads, upstream checkouts and the G29 build |
| `configs/maps/*.json` | Signal annotations extracted from simulator levels |
| `apex/sounds/` | Optional `ap-engage.wav` and `ap-disengage.wav` supplied by the user |
| `runs/`, `outputs/`, `reports/` | Telemetry, camera frames, exports, benchmarks and replay notes |

Despite its name, [configs/local.json](../configs/local.json) is a shared
default. Copy it to `configs/private.json` for machine-specific paths and pass
`--config configs/private.json` when launching Apex. Keep keys and credentials
out of shared profiles.

Before publishing, review `git status --short` and `git diff --cached`.
Ignore rules only cover untracked files. Check the contents of any release
archive separately and keep the [third-party notices](../THIRD_PARTY_NOTICES.md)
with the source.
