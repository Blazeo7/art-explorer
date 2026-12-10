# Adaptive Resonance Theory (ART) explorer

An interactive desktop application for learning how **Adaptive Resonance Theory** works, both unsupervised
clustering and supervised **ARTMAP** classification. It runs an ART network on a 2-D dataset one phase at a time and
shows each step, so you can see *why* every point ends up in its category.

![Dual Vigilance Hypersphere ART mid-run: a point has just joined cluster A, and the probe arrow shows C0's choice and match at the cursor](docs/screenshots/main-window.png)

## What it does

ART networks learn categories incrementally. Each input is compared with the existing categories, the best candidate
is tested against a **vigilance** threshold, and the input either *resonates* (it joins the category, which then learns
from it) or is *reset* (the network tries the next candidate or creates a new category). The explorer turns this loop
into something you can watch, step through and probe.

**Algorithms.** Three ART families, each in three modes:

- **ART**: plain unsupervised clustering.
- **Dual vigilance** (Brito da Silva, Elnabarawy & Wunsch, 2019) adds a lower vigilance ρ<sub>lb</sub>. A point that
  is too far for a category (match < ρ<sub>ub</sub>) but still close to it (match ≥ ρ<sub>lb</sub>) starts a new
  category in the same *cluster*, so clusters (A, B, …) can take any shape.
- **ARTMAP** (Carpenter, Grossberg & Reynolds, 1991; simplified, with a map field) is supervised. Every category is
  linked to the class of the point that created it. When the best category has the wrong class, *match tracking*
  raises the vigilance just above its match (ρ = M + ε) and the search goes on, so a closer category, or a new one,
  takes the point. Points without a class are only classified.

| Family | Category shape | Reference |
|---|---|---|
| Fuzzy ART | axis-aligned box | Carpenter, Grossberg & Rosen, 1991 |
| Hypersphere ART | circle (centre + radius) | Anagnostopoulos & Georgiopoulos, 2000 |
| Gaussian ART | ellipse (mean + per-dimension spread) | Williamson, 1996 |

## Features

- **Step-by-step execution**: play at ×1 to ×16, pause, step forward or back, or drag the history slider to any
  recorded step. Going back discards nothing; stepping forward replays the recorded steps.
- **Algorithm tabs**: Fuzzy, Hypersphere and Gaussian ART, each in ART, Dual or ARTMAP mode. Parameters change
  live and the run is recomputed up to the same point. Hover over a parameter to see what it does.
- **Phase strip and network view**: the current phase (compare → pick best → match test → reject / resonate → learn)
  is highlighted, and the F1/F2 layer diagram shows the inputs, the choice values T and the match values M. In ARTMAP
  mode the strip gains a *class check* and the network a **map field**: one node per class, with every category's
  link to its class. The link turns green or red at the class check, and the raised vigilance is shown during
  match tracking.
- **Classes everywhere (ARTMAP)**: categories, points and regions are coloured by class. Points not presented yet
  are hollow rings in the colour of their true class, test points are diamonds, and the inspector shows a point's
  true and predicted class.
- **Plain-language explanations**: every step is described in everyday words ("Match test: 0.743 < ρ 0.750, so C2 is
  not similar enough"), and the event log groups the steps by input point.
- **Inspector**: click a point to see its category, match value and status. Its buttons replay the decision, show
  the step that decided it, or **decide now**: present a waiting point next, ahead of the others. Click a category to
  see its size and shape.
- **Probe**: right-drag from a category. An arrow follows the cursor and shows that category's choice and match there,
  and whether it would learn the point, add a new category to its cluster, or reject it.
- **Category regions**: colour the plane by the category a new point would join. With dual vigilance the fainter
  shade marks where a point would only start a new category in that cluster. Without regions, dotted outlines show
  the lower vigilance of circles and ellipses.
- **Interactive dataset**: generate blobs, two moons, rings or a checkerboard (every point gets a class), load your
  own data (CSV, whitespace-separated text or `.npy`), or add and remove points with the mouse in the middle of a
  run. In ARTMAP mode the add tool has class chips: an existing class, a new one, or **?** for a test point.
- **Unbounded mode**: work with raw coordinates outside the unit square (Fuzzy ART squashes its inputs with a
  sigmoid).
- **Light and dark themes**, switched live with the ☀ / ☾ button in the top-right corner.

## Installation

Requirements: Linux with Python 3.10 or newer. Tested on Ubuntu 26.10 (Python 3.14). No administrator rights are
needed.

```bash
./install.sh
```

The script creates a virtualenv in `env/` and installs the dependencies (`numpy`, `PyQt6`, `pyqtgraph`, `PyYAML`,
`pytest`).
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
./run.sh              # ./run.sh --light starts in the light theme (or set ART_THEME=light)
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
| T | light / dark theme | right-drag | probe a category |

To load your own data, use a text file with one point per row and one column per dimension, separated by commas,
semicolons, tabs or spaces. A header row and lines starting with `#` are skipped. Values must lie in [0, 1] unless
unbounded mode is on. The class of each point (for ARTMAP) is read from a column headed `label`, `class` or
`target`, or from a last column that is not numeric (e.g. `setosa`). An empty value, `?` or `-1` means no class.

### Tests

```bash
./test.sh            # extra arguments are passed to pytest, e.g. ./test.sh -q
```

The tests run headless (`QT_QPA_PLATFORM=offscreen`), so no display is needed.

## Screenshots

**Fuzzy ART** in the middle of a search. C2 and C0 failed the match test and were rejected (red); the network view
shows their match values, and the event log explains each step.

![Fuzzy ART mid-search](docs/screenshots/fuzzy-art-step.png)

**Dual Vigilance Gaussian ART** in the light theme with regions on. Many small ellipses chain into two clusters
(blue and orange). The strong shade is where a category would learn a new point; the faint shade around it is where
the point would only start a new ellipse in that cluster.

![Dual Vigilance Gaussian ART with regions](docs/screenshots/regions-light.png)

**Fuzzy ARTMAP** on two moons, right after match tracking. The point (ringed) is class 1 (orange), but the best
box C1 is class 0. Its red dashed map-field link shows the failed class check, and the vigilance has been raised
to 0.528, just above C1's match, so C1 is rejected and the search continues.

![Fuzzy ARTMAP during match tracking](docs/screenshots/artmap-match-tracking.png)

**Inspector card** for a waiting point (left) and a category (right). The point's buttons replay its decision,
*decide now* (⚡) and run until it is decided; the category's button jumps to the step that created it.

<p>
  <img src="docs/screenshots/inspect-point.png" alt="Inspecting a point" width="40%">
  <img src="docs/screenshots/inspect-category.png" alt="Inspecting a category" width="40%">
</p>

## Architecture

![Architecture](docs/architecture.png)

The code has two packages. `art` holds the algorithms and the execution engine (pure Python + numpy, no Qt). `gui`
is the PyQt6 interface and depends on `art`, never the reverse.

- **One step = one phase.** Every algorithm implements `BaseART`. Each `step()` performs exactly one phase transition
  and returns an `Event`. `ExecutionEngine` drives any `BaseART` over the dataset and snapshots the state after every
  step, which is how the history slider and step back work.
- **One search loop.** `SearchART` owns the choice → vigilance → reset / resonance cycle, the state and the snapshots.
  Fuzzy, Hypersphere and Gaussian ART (one module each) supply only their math through hooks (`_choices`,
  `_matches`, `_learn`, `_new_category`, …). Stepping, `predict` and the probe use the same vectorized functions, so
  they always agree.
- **Modes as mixins, variants as one-liners.** `DualVigilanceMixin` (ρ<sub>lb</sub>, the extension phase, clusters)
  and `ARTMAPMixin` (class check, match tracking, prediction) work on any `SearchART` family. `variants.py` builds
  every combination in one line, e.g. `FuzzyARTMAP = artmap(FuzzyART, rho=0.0)`. The factory derives the parameter
  and state dataclasses from the family's, so a variant needs no module of its own.
- **Labels through the engine.** `ExecutionEngine` keeps a class label per sample (or none) and passes it to
  `start_input`; unsupervised algorithms ignore it.
- **Adapters from a catalog.** The GUI never interprets algorithm internals itself. An `AlgorithmAdapter` describes
  parameters, phases, event wording and geometry. `src/gui/algorithms/catalog.yaml` holds every text, parameter
  editor and default, per family and per mode. `load_catalog()` composes each adapter from the mode's mixin
  (`DualVigilanceAdapterMixin`, `ARTMAPAdapterMixin`), the family's adapter (formulas and geometry, on
  `SearchARTAdapter`) and those texts.
- **One controller.** `ApplicationController` is the only component that talks to the engine. Panels emit intents
  (Qt signals) and render an immutable `ExecutionView`.

To add a family: implement it in `src/art/algorithms/` (usually on `SearchART`) and add its variants to
`variants.py`. Then write its adapter (geometry and formulas), register it in `catalog.FAMILY_ADAPTERS`, and
describe it in `catalog.yaml`.

## Project structure

```
src/
├── art/       # algorithms and execution engine (pure Python + numpy, no Qt)
└── gui/       # PyQt6 + pyqtgraph user interface
tests/         # pytest test suite
docs/          # architecture diagram and README screenshots
scripts/       # regenerate the screenshots and the diagram
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). The GPL is required because the GUI uses PyQt6, which is licensed under GPL-3.0.
