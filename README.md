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
| Gaussian ART | ellipse (mean + per-dimension spread) | Williamson, 1996 |

**Features**

- **Step-by-step execution**: play, pause, step forward, step back, or jump to any point in the history. Going back
  does not discard anything, and stepping forward replays the recorded steps.
- **Phase strip and network view**: the current phase (compare → pick best → match test → reject / resonate → learn)
  is highlighted, and the F1/F2 layer diagram shows the input values, the choice values and the match values.
- **Plain-language explanations**: every step is described in everyday words ("Match test: 0.003 < ρ 0.010, so C0 is
  not similar enough"), and the event log groups the steps by input point.
- **Interactive dataset**: generate random clusters, load your own data (CSV, whitespace-separated text or `.npy`),
  or add and remove points with the mouse in the middle of a run.
- **Live parameters**: change the vigilance, learning rate or any other parameter and the run is recomputed up to the
  same point.
- **Inspector**: click a point to see its category, match value and the step that decided it. Click a category to see
  its size, shape parameters and the step that created it.
- **Category regions**: colour the plane by the category each location would be assigned to.
- **Unbounded mode**: work with raw coordinates outside the unit square (Fuzzy ART can squash its inputs with a
  sigmoid).

## Installation

Requirements: Python 3.10 or newer. The dependencies (`numpy`, `PyQt6`, `pyqtgraph`) are installed automatically.

```bash
git clone <repository-url> art-explorer
cd art-explorer

python -m venv env
source env/bin/activate          # Windows: env\Scripts\activate

pip install -e .                 # or: pip install -e '.[dev]' to also install pytest
```

## Running

```bash
python -m gui.main
```

The application starts with a generated dataset of three clusters and Fuzzy ART selected. Press **Space** to start the
animation or **→** to go forward one step, and use **Help → How does it work?** (F1) for a short guide inside the app.

| Key | Action | Key | Action |
|---|---|---|---|
| Space | play / pause | 1 / 2 / 3 | inspect / add / remove points |
| → / ← | step forward / back | R | show category regions |
| Home / End | back to start / run to the end | U | unbounded coordinates |
| Ctrl+O | load dataset | F | enlarge the plot |
| Ctrl+G | generate dataset | F1 | help |

To load your own data, use a text file with one point per row and one column per dimension, separated by commas,
semicolons, tabs or spaces. A header row and lines starting with `#` are skipped. Values must lie in [0, 1] unless
unbounded mode is on.

### Tests

```bash
pip install -e '.[dev]'
pytest
```

The GUI tests run headless (`QT_QPA_PLATFORM=offscreen`), so no display is needed.

## Screenshots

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
