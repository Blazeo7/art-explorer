# CLAUDE.md

Teaching tool: a PyQt6 app that runs ART algorithms step by step on 2-D data. UI text is written for a layperson, and every feature should help explain *why* a point ends up in its category.

## Commands

- The virtualenv is `env/` (not committed). Outside the main checkout (e.g. a worktree) use `PYTHONPATH=src <repo>/env/bin/python`, because `env` has the main checkout installed in editable mode.
- `python -m gui.main [--light]` launches the GUI. `pytest` runs headless (`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`).
- To check the GUI visually without a display: build `MainWindow` offscreen, drive the controller, save `widget.grab()` to a PNG (see `scripts/make_screenshots.py`).
- `docs/` holds only the README images. Regenerate the screenshots with `PYTHONPATH=src env/bin/python scripts/make_screenshots.py` and the architecture diagram with `dot -Tpng -Gdpi=150 scripts/architecture.dot -o docs/architecture.png`; keep the diagram in step with the algorithm and adapter hierarchy.

## Invariants and gotchas

- `art` never imports Qt; `gui` depends on `art`, never the reverse.
- Algorithms are single-transition state machines: one `step()` = one phase transition returning an `Event`. Families that use the choice/vigilance/reset search subclass `SearchART` (one module each in `art/algorithms/`) and supply only math through its hooks. Don't copy the search loop. Stepping and `predict` share the vectorized `_choices`/`_matches`, so they agree by construction.
- Tests rely on per-input event counts (new category = 2 events, direct resonance = 5, each reset +3; ARTMAP: resonance = 6, each match-tracked candidate +4, unlabeled input = 2). Event type names and `data` keys are interpreted only inside GUI adapters; renaming them breaks adapter tests.
- History is non-destructive and snapshots are deep copies, so all algorithm state must be fully deep-copyable. Events are for display only; restoring uses `algorithm_state`.
- `ApplicationController` is the only component that talks to the engine. Panels render an immutable `ExecutionView` and emit intents. Call `_sync_new()` after operations that only append history and `_resync()` after anything that truncates it.
- Panels colour categories via `view.color_index(id)` and name them via `view.category_name(id)` (clusters, lettered A, B, …; classes for ARTMAP). Every colour must come from the active `Theme` (`palette.theme()`); never hard-code colours.
- `Dataset` is immutable and carries `labels` (-1 = no class); every edit keeps the labels in step, and `with_point`/`without_point` keep the `uid` so views can tell an edit (keep zoom and log) from a new dataset. The engine gets the labels too.
- `AlgorithmAdapter.decision_story` is not shown in the UI but is kept as API and covered by tests; don't remove it.
- Modes are mixins, not packages: `DualVigilanceMixin` / `ARTMAPMixin` (art) are combined with a family by `dual_vigilance()` / `artmap()` (built on `search.extend`) in `art/algorithms/variants.py`; mixins declare `parameter_fields`, `state_fields` and `check_parameters`. Category records need `cluster` and `label` fields (the search sets them).
- GUI adapters are built by `gui/algorithms/catalog.py` from `catalog.yaml` (all texts, parameter editors and defaults): mode mixin (`modes.py`) + family adapter (`fuzzy.py`, … geometry and formulas). Put UI text in the YAML, not in Python. Adapters have `mode` (art | dual_vigilance | artmap) and `supervised`; the controller switches with `set_mode()`.
- To add a family: implement it in `art/algorithms/`, add its variants to `variants.py`, write its adapter, register it in `catalog.FAMILY_ADAPTERS` and describe it in `catalog.yaml`.

## Commits and branches

- Never commit to `main`. Work on a feature branch and merge it into the integration branch `dev`.
- Keep commits focused and atomic; split bigger changes into small, logical commits.
- Use conventional commits (`feat:`, `build:`, `docs:` …) with an imperative, capitalized subject, no trailing period. Keep messages brief; add a body only when the why is not obvious.
- Inspect staged changes before committing.
- Do not add AI co-author or attribution lines.
- Prefer follow-up commits over amending while addressing review feedback.
