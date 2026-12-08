# Adaptive Resonance Theory (ART) explorer

An interactive desktop application for learning how **Adaptive Resonance Theory** clustering works. It runs an ART
network on a 2-D dataset one phase at a time and shows each step, so you can see *why* every point ends up in its
category.

![Fuzzy ART part-way through a run, with category regions and the point inspector](docs/screenshots/fuzzy-art-step.png)

## What it does

ART networks learn categories incrementally. Each input is compared with the existing categories, the best candidate
is tested against a **vigilance** threshold, and the input either *resonates* (it joins the category, which then learns
from it) or is *reset* (the network tries the next candidate or creates a new category). The explorer turns this loop
into something you can watch and step through.

**Algorithms**

| Algorithm | Category shape | Reference |
|---|---|---|
| Fuzzy ART | axis-aligned box | Carpenter, Grossberg & Rosen, 1991 |
| Dual Vigilance Fuzzy ART | boxes chained into clusters of any shape | Brito da Silva, Elnabarawy & Wunsch, 2019 |
| Hypersphere ART | circle (centre + radius) | Anagnostopoulos & Georgiopoulos, 2000 |
| Dual Vigilance Hypersphere ART | circles chained into clusters of any shape | dual vigilance applied to Hypersphere ART |
| Gaussian ART | ellipse (mean + per-dimension spread) | Williamson, 1996 |
| Dual Vigilance Gaussian ART | ellipses chained into clusters of any shape | dual vigilance applied to Gaussian ART |

**Features**

- **Step-by-step execution**: play (speed ×1 to ×16), pause, step forward, step back, or jump to any point in the
  history. Going back does not discard anything, and stepping forward replays the recorded steps.
- **Algorithm tabs**: Fuzzy, Hypersphere and Gaussian ART, each with a *Dual vigilance* switch. Parameter
  explanations are in tooltips.
- **Phase strip and network view**: the current phase (compare → pick best → match test → reject / resonate → learn)
  is highlighted, and the F1/F2 layer diagram shows the input values, the choice values and the match values.
- **Plain-language explanations**: every step is described in everyday words ("Match test: 0.003 < ρ 0.010, so C0 is
  not similar enough"), and the event log groups the steps by input point.
- **Interactive dataset**: generate random clusters, load your own data (CSV, whitespace-separated text or `.npy`),
  or add and remove points with the mouse in the middle of a run.
- **Live parameters**: change the vigilance, learning rate or any other parameter and the run is recomputed up to the
  same point.
- **Inspector**: click a point to see its category, match value and the step that decided it; *Decide now* presents a
  waiting point next. Click a category to see its size, shape parameters and the step that created it.
- **Category regions**: colour the plane by the category each location would be assigned to. With dual vigilance a
  fainter shade marks where a point would only start a new category in the cluster, and dotted outlines show the
  lower vigilance of circles and ellipses.
- **Probe**: right-drag from a category to see its choice and match value wherever the cursor points.
- **Unbounded mode**: work with raw coordinates outside the unit square (Fuzzy ART can squash its inputs with a
  sigmoid).

## Installation

Requirements: Linux with Python 3.10 or newer. Tested on Ubuntu 26.10 (Python 3.14). No administrator rights are
needed.

```bash
./install.sh
```

The script creates a virtualenv in `env/` and installs the dependencies (`numpy`, `PyQt6`, `pyqtgraph`, `pytest`).
It works on a stock Ubuntu where `python3-venv` and `pip` are not installed: the virtualenv is created without pip
and pip is bootstrapped.

- **Online** (default): pip and the packages are downloaded from PyPI.
- **Offline**: if a `wheels/` directory exists next to the script, everything is installed from it and no network
  is used. To prepare it, run this on a machine with internet access:

  ```bash
  ./download-wheels.sh          # for Python 3.14 on Linux x86-64; other version: ./download-wheels.sh 3.12
  ```

Manual installation on any platform: `python -m venv env`, activate it, then `pip install -e '.[dev]'`.

## Running

```bash
./run.sh
```

`run.sh` starts the application (`python -m gui.main` inside `env/`). On a Wayland desktop it asks Qt to use Wayland
first, because Ubuntu does not ship the extra X11 libraries (`libxcb-cursor0`, ...) that Qt's X11 backend needs.

The application starts with a generated dataset of three clusters and Fuzzy ART selected. Press **Space** to start the
animation or **→** to go forward one step, and use **Help → How does it work?** (F1) for a short guide inside the app.

| Key | Action | Key | Action |
|---|---|---|---|
| Space | play / pause | 1 / 2 / 3 | inspect / add / remove points |
| → / ← | step forward / back | R | show category regions |
| Home / End | back to start / run to the end | U | unbounded coordinates |
| Ctrl+O | load dataset | F | enlarge the plot |
| Ctrl+G | generate dataset | F1 | help |
| T | light / dark theme | | |

The app starts in the dark theme. The ☀ / ☾ button in the top-right corner or **View → Light theme** (T) switches
live; to start in the light theme, run
`./run.sh --light` or set `ART_THEME=light`.

To load your own data, use a text file with one point per row and one column per dimension, separated by commas,
semicolons, tabs or spaces. A header row and lines starting with `#` are skipped. Values must lie in [0, 1] unless
unbounded mode is on.

### Tests

```bash
./test.sh            # extra arguments are passed to pytest, e.g. ./test.sh -q
```

The tests run headless (`QT_QPA_PLATFORM=offscreen`), so no display is needed.

## Screenshots

**Main window** with the five main parts: algorithm and parameters, network, controls, dataset plot and event log.

![Main parts of the application window](docs/screenshots/overview-annotated.png)

**Inspector card** for a selected point (left) and a selected category (right). Its icon buttons replay the decision
(back to just before the point was presented), *Decide now* (presents a waiting point next), and *Show decision* /
*Show creation* (jump to the step that decided the point or created the category).

<p>
  <img src="docs/screenshots/inspect-point.png" alt="Inspecting a point" width="49%">
  <img src="docs/screenshots/inspect-category.png" alt="Inspecting a category" width="49%">
</p>

**Fuzzy ART**, paused part-way through a run. The left side shows the parameters and the network. The plot shows
the category boxes with their regions, and the event log lists what happened to each point.

![Fuzzy ART](docs/screenshots/fuzzy-art-step.png)

**Dual Vigilance Fuzzy ART** after a full run. Small boxes are joined into two clusters (blue and orange), and the
log explains why the last point started a new box in cluster A.

![Dual Vigilance Fuzzy ART](docs/screenshots/dual-vigilance-regions.png)

**Gaussian ART** with category C0 selected. The inspector shows its mean and spread, and the network view shows
only that category's connections.

![Gaussian ART](docs/screenshots/gaussian-art-category.png)

## Project structure

```
src/
├── art/   # algorithms and execution engine (pure Python + numpy, no Qt)
└── gui/   # PyQt6 + pyqtgraph user interface
tests/     # pytest test suite
docs/      # architecture notes, diagram, sources and screenshots
```
