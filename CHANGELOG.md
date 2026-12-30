# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- View in Slicer works when the results or studies folder is a relative path; Slicer now gets
  absolute paths.
- Start server with an empty MONAI Label python, App folder or Studies folder names the field
  to fill in instead of showing a Python error.
- `unet-client-cli batch` checks the server and model once before the first case, so a wrong
  model name is one message and not one failure per case.

## [0.2.1] - 2026-12-25

### Added

- Text size setting (Normal, Large, Larger) on the Settings tab; the whole window, tables and
  log included, rescales when the settings are saved.
- Theme setting (Dark, Light) on the Settings tab. The light palette keeps the same accent hues
  with darker shades that read on a white surface. Tables alternate row shading in both.
- Empty tabs say what to do next: the Results, Compare and Models tables and the Batch case
  list show a hint until there is something to list.

## [0.2.0] - 2026-12-14

### Added

- Batch Resume button that continues a cancelled batch from the first case it never reached.
- Models tab: Dice per case for two models side by side, with the delta, a mean and a CSV export.
- Per-class Dice and volume for multi-class label maps, shown as a table in the Compare tab
  and saved into each result's metrics.json.
- `--models` flag on the mock server for trying the Models tab without MONAI.
- ruff, mypy and pre-commit configuration; CI runs lint and type checks before the tests.
- Coverage measured in CI with a 75% floor and a Codecov badge.
- Dockerfile and compose service for the mock server.
- Export report buttons in the Compare and Models tabs: a Markdown or HTML report with server,
  model, per-case table, per-class table when present and summary Dice statistics.
- Import DICOM folder button on the Run tab: converts a DICOM series to NRRD in the studies
  folder on a worker thread, named after the patient ID.
- Rotating log file under the config folder (logs/unet-client.log) with every log-pane line and
  batch failure traceback; Open log folder button in the Setup tab.
- Dependabot for pip and GitHub Actions, and a weekly CodeQL scan.
- Hypothesis property tests for Dice: in [0, 1], symmetric, 1.0 for identical masks, 0.0 for
  disjoint masks, and per-class Dice equal to the binary Dice of each label.
- `docs/architecture.md` with a Mermaid diagram of the client, server, Slicer and worker threads.
- PyInstaller spec and a release workflow that builds a Windows folder on every `v*` tag,
  smoke-tests the exe and attaches a zip to the GitHub Release.
- `unet-client-cli` command: `status`, `batch`, `compare` and `report` subcommands that reuse the
  backend without Qt, for scripted runs on the lab workstation.
- `docs/make_screenshots.py` regenerates every tab's screenshot against the mock server; README
  shows the Compare and Models tabs too.
- Export and Import buttons on the Settings tab, so one JSON settings file can be shared across
  the lab's machines.
- The Run tab lists the last ten cases run at the top of the case picker.
- Keyboard shortcuts: Ctrl+R run, Ctrl+B batch, Ctrl+. cancel, F5 refresh, Ctrl+1 to Ctrl+8 tabs.
- Export metrics in the Compare tab writes JSON when the file name ends in .json, with the same
  rows as the CSV.
- `unet-client-cli models` lists the served models with type, labels and device; `status` and
  `models` take `--json`; `--version` prints the installed version.
- Keyboard shortcuts dialog on F1 or the Shortcuts button, built from the same table as the README.
- README Troubleshooting section with the exact message for each common failure and its fix.
- README Installing section: Windows zip from GitHub Releases, pip from the repo elsewhere.

### Changed

- Result folders are named after the model as well as the checkpoint, so two models with the
  same epoch and Dice no longer share a folder.
- "Skip cases that already have a result" now checks the results folder for any stored result
  from the current model and server, rather than only the current checkpoint's folder.
- The batch worker, planning and summary live in `batch.py`; `app.py` only wires signals.
- Importing a DICOM folder that holds several series says which one was converted.

### Fixed

- The coverage database is no longer tracked in git.

## [0.1.0] - 2026-11-23

### Added

- PySide6 desktop client for a MONAI Label U-Net segmentation server: Setup, Run, Batch,
  Results, Compare, Server and Settings tabs.
- Single and batch inference on a worker thread, with per-case and total timers and cancel.
- Dice, volume, volume difference and HD95 metrics against ground truth, with CSV export.
- Result manifests recording model, checkpoint epoch, validation Dice, weights hash and time.
- 3D Slicer viewing of any prediction over its source scan, downloading the scan on demand
  from a remote server.
- Local MONAI Label server start and stop from the app, on Windows and Linux.
- Setup tab that checks the install and says how to fix each problem.
- Mock MONAI Label server for tests and for trying the app without MONAI.
- GitHub Actions running pytest on Windows and Ubuntu.

[Unreleased]: https://github.com/21Kart28/unet-inference-client/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/21Kart28/unet-inference-client/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/21Kart28/unet-inference-client/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/21Kart28/unet-inference-client/releases/tag/v0.1.0
