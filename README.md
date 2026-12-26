# U-Net Inference Client

[![tests](https://github.com/21Kart28/unet-inference-client/actions/workflows/tests.yml/badge.svg)](https://github.com/21Kart28/unet-inference-client/actions/workflows/tests.yml)
[![coverage](https://codecov.io/gh/21Kart28/unet-inference-client/graph/badge.svg)](https://codecov.io/gh/21Kart28/unet-inference-client)
[![ruff](https://img.shields.io/badge/lint-ruff-261230)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/types-mypy-blue)](https://mypy-lang.org/)

A desktop tool for running 3D deep learning segmentation on CT scans, batching it across a
dataset, scoring the results against ground truth, and reviewing them in 3D Slicer.

![Results tab: two models run over four cases, one row per prediction with checkpoint epoch, validation Dice and Dice against ground truth](docs/results.png)

Built during an ML research internship at Baylor College of Medicine / Texas Children's
Hospital. Running inference there meant activating a virtual environment, starting a
server from the terminal, and chaining shell scripts by hand for every scan. This replaces
that with a GUI that talks to a [MONAI Label](https://github.com/Project-MONAI/MONAILabel)
server, on the same machine or on a GPU workstation across the lab.

**Stack:** Python, PySide6/Qt, MONAI Label, REST, SimpleITK, 3D Slicer

## Installing

On Windows, download `unet-client-windows-<version>.zip` from the
[Releases page](https://github.com/21Kart28/unet-inference-client/releases), unzip it anywhere
and run `unet-client.exe` inside. No Python needed.

Everywhere else, install from the repository with pip into a Python 3.10 or newer environment:

    pip install git+https://github.com/21Kart28/unet-inference-client.git

Either way the app still needs a MONAI Label server, local or remote, and 3D Slicer for viewing.
The Quickstart below installs from a clone instead, for working on the code.

## Quickstart

1. Install. Python 3.10 or newer.

       git clone https://github.com/21Kart28/unet-inference-client.git
       cd unet-inference-client
       python -m venv .venv
       .venv\Scripts\activate        # Windows
       source .venv/bin/activate     # macOS / Linux
       pip install -e .

2. Start it.

       unet-client

3. The first launch opens on the **Setup** tab. Fix anything red: it tells you what is wrong
   and which setting to change. Amber items are optional.

4. Point **Settings** at your MONAI Label server URL and model name, then pick a case on the
   **Run** tab and press Run inference, or tick several on **Batch**.

5. Select a result and press **View in Slicer**, or open **Compare** to score it against the
   ground-truth label.

To try it without a MONAI Label server, run the fake one that ships with the tests in a
second terminal. The app then works end to end with a 4x4x4 toy prediction:

    python tests/mock_server.py --port 8000

With Docker instead, `docker compose up mock-server` builds a small image from
`tests/mock_server.Dockerfile` and serves the same endpoints on port 8000.

![Setup tab: five checks, each green, amber or red with a fix hint](docs/setup.png)

## What it does

- **Setup check.** Server reachable, model loaded, 3D Slicer found, results folder writable,
  studies folder present. Each with a one-line fix. Runs again whenever settings change.
- **Single and batch inference.** Pick one case or any subset of the dataset. Live per-case
  and total timers, progress, cancel with resume, and skip-if-already-done. Jobs run on a worker thread
  so the window never freezes.
- **Metrics.** Dice, volume in mm³, volume difference, and 95th-percentile Hausdorff distance
  between a prediction and its ground-truth label, per case or for every result at once.
  Multi-class label maps get a per-label Dice and volume table too.
  Exported to CSV or JSON alongside the run history.

  ![Compare tab: Dice, volumes, volume difference and HD95 for every result against its ground truth](docs/compare.png)
- **Model comparison.** The Models tab lines up two models that were run on the same cases
  and shows the Dice delta per case, with a mean and a better/worse count. Try it with
  `python tests/mock_server.py --models deepedit_seg,unet_v2`.

  ![Models tab: Dice per case for two models side by side, with the delta coloured by sign](docs/models.png)
- **Result provenance.** Every prediction is saved with a manifest recording the model,
  checkpoint epoch and validation Dice (read from the server's training stats), SHA-256 of
  the weights, and timestamp. The output folder name carries the epoch and Dice too.
- **Remote servers.** The server check runs off the main thread, and when the scans live on
  the workstation the client downloads a case's source image on demand for Slicer review.
- **3D Slicer viewing.** Opens any prediction over its source scan with surface smoothing
  disabled, so you see the model's actual voxel output rather than a cosmetically smoothed
  surface. Finds the newest Slicer install on its own.
- **Server control.** Start and stop a local MONAI Label server from the app, on Windows or
  Linux, and switch which dataset it serves.

## Keyboard shortcuts

| Keys | Action |
| --- | --- |
| Ctrl+R | Run inference on the selected case |
| Ctrl+B | Run the batch |
| Ctrl+. | Cancel the running batch |
| F5 | Refresh the server status and case list |
| F1 | Show this list of shortcuts |
| Ctrl+1 to Ctrl+8 | Switch tab, in the order shown |

The same table opens in the app with F1 or the Shortcuts button next to Refresh.

## Requirements

- Python 3.10 or newer
- A MONAI Label server with a trained segmentation model, local or remote
- 3D Slicer for viewing, optional: https://www.slicer.org/

## Development

    pip install -e ".[dev]"
    pytest --cov
    ruff check .
    mypy

`pre-commit install` runs ruff and mypy on each commit, and refuses files over 500 KB so a
scan or label map cannot slip in.

The suite runs against the mock server, so it needs no GPU, model weights or scan data.
It covers the REST client, metrics, Windows and Linux process control, the Slicer launcher,
and the Qt window itself (offscreen).

`python docs/make_screenshots.py` regenerates the screenshots above against the mock server, so
they always match the current UI.

[docs/architecture.md](docs/architecture.md) has a diagram of the client, the MONAI Label
server, Slicer and the worker threads, and describes what each module owns.

## Sharing one GPU

[`service/`](service/README.md) holds an optional job queue for labs where several people use the
same GPU server. Scans are submitted with a token, run one at a time in turn, are tried again after a
temporary failure, and survive a worker crash. `gpu-queue fetch` saves a finished scan where this
app's Results and Compare tabs find it. It has been tested against the mock server, not yet on a
real GPU.

## Scripting

`unet-client-cli` runs the same backend without the window, for cron jobs and lab scripts.
Settings come from the saved config; `--server`, `--model`, `--results` and `--studies`
override them for one run.

    unet-client-cli status
    unet-client-cli status --json
    unet-client-cli models --json
    unet-client-cli batch --all --skip-existing
    unet-client-cli batch --cases CASE_001,CASE_002 --model deepedit_seg
    unet-client-cli compare --studies D:\studies
    unet-client-cli report --format html -o batch_report.html

Progress goes to stdout, errors to stderr as plain sentences, and the exit code is nonzero when
any case fails. `status` and `models` take `--json` and then print one JSON object, so a script
can read the case list or the labels a model serves without parsing text.

## Windows build

Every `v*` tag builds a Windows folder with PyInstaller and attaches it to a GitHub Release.
To build locally:

    pip install pyinstaller
    pyinstaller unet-client.spec

The app is then `dist/unet-client/unet-client.exe`. It still needs a MONAI Label server and,
for viewing, 3D Slicer; those are not bundled.

## Dataset layout

The MONAI Label datastore expects one volume file per case at the top level of the
studies folder, with ground-truth labels under `labels/final`:

    studies/
      case_001.nrrd
      case_002.nrrd
      labels/
        final/
          case_001.nrrd
          case_002.nrrd

The Import DICOM folder button on the Run tab converts one DICOM series to NRRD in the studies
folder, named after the patient ID.

Settings persist to `~/.config/unet-inference-client/settings.json`.

## Notes

Built and tested against a DynUNet segmentation model served by MONAI Label 0.8.5.
Nothing in the code is specific to one organ or dataset. The model name, server URL,
and all paths are configurable.

## Troubleshooting

Every message below appears in the log pane at the bottom of the window, in the Setup tab, or
on the command line. The Setup tab re-runs its checks on every Refresh (F5).

**Server unreachable or wrong URL.** The header says `Server: unreachable (ConnectionError)`, the
Setup tab says `http://host:8000 did not answer (ConnectionError).`, and the Run button's tooltip
reads `Server unreachable. Check the Server URL in Settings, or start the server on the Server
tab.` Open the URL from Settings with `/info/` appended in a browser on this machine. If it loads,
fix the URL in Settings, port included. If it does not, the server is down or blocked (see the
firewall item below).

**Model name not served.** The header says `Server: running, but 'spleen' not loaded (available:
deepedit_seg)` and the Setup tab says `'spleen' is not loaded (available: deepedit_seg).` with
the hint `Set Inference model in Settings to one of the available names.` The command line says
`'spleen' is not served. Pass --model with one of the names above.` Copy one of the listed names
into Inference model in Settings, or start the server with `--conf models <name>` so it loads the
one you want.

**3D Slicer not found or wrong path.** View in Slicer logs `Couldn't find 3D Slicer. Set the
Slicer executable in Settings.` when nothing is set and no install was detected, or `Slicer not
found at C:\...\Slicer.exe. Fix the Slicer executable in Settings, or clear it to detect Slicer
automatically.` when the path in Settings is stale. The Setup tab shows the same path with `does
not exist.` Browse to the real `Slicer.exe` (or `Slicer` on Linux) in Settings, or clear the
field after installing Slicer from slicer.org. Inference does not need Slicer.

**DICOM folder with no images or more than one series.** Import logs `No DICOM series found in
<folder>. Pick the folder that holds the .dcm slices of one scan.` when the folder has no DICOM
files, and `Could not read the DICOM slices: ...` when they are corrupt or mixed. A folder with
several series is imported anyway, with a note like `The folder holds 2 series; the largest,
Axial CT (210 slices), was converted. Put each scan in its own folder to import the others.`
Pick the folder that directly holds the slices of one scan, not the patient folder above it.

**Results folder not writable.** The Setup tab says `Can't write to D:\results (Permission
denied).` with the hint `Pick a folder you can write to under Results folder in Settings.`, and
a batch logs `FAILED: CASE_001 — [Errno 13] Permission denied: ...` for every case. Exports log
`Could not write <file>: Permission denied.` Point Results folder at a folder under your own
profile or a share you can write to, and press Refresh so the Setup tab turns green.

**Firewall or VPN blocking the lab server.** The symptoms are the unreachable messages above, often
with `ConnectTimeout` instead of `ConnectionError`, while the same URL works on the workstation
itself. Connect to the lab VPN first if the workstation is only reachable through it. If the
URL still times out, the workstation's firewall is dropping the port: ask whoever runs it to
allow inbound TCP on the server port (8000 by default) for the client machines.

## License

MIT
