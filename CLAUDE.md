# CLAUDE.md

Teaching tool: a PyQt6 app that runs ART algorithms step by step on 2-D data. UI text is written for a layperson, and every feature should help explain *why* a point ends up in its category.

## Commands

- The virtualenv is `env/` (not committed). Outside the main checkout (e.g. a worktree) use `PYTHONPATH=src <repo>/env/bin/python`, because `env` has the main checkout installed in editable mode.
- `python -m gui.main [--light]` launches the GUI. `pytest` runs headless (`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`).
- To check the GUI visually without a display: build `MainWindow` offscreen, drive the controller, save `widget.grab()` to a PNG (see `scripts/make_screenshots.py`).
- `docs/` holds only the README images. Regenerate the screenshots with `PYTHONPATH=src env/bin/python scripts/make_screenshots.py` and the architecture diagram with `dot -Tpng -Gdpi=150 scripts/architecture.dot -o docs/architecture.png`; keep the diagram in step with the algorithm and adapter hierarchy.

## Invariants and gotchas

- `art` never imports Qt; `gui` depends on `art`, never the reverse.
- Algorithms are single-transition state machines: one `step()` = one phase transition returning an `Event`. Variants that use the choice/vigilance/reset search subclass `SearchART` and supply only math through its hooks. Don't copy the search loop. Stepping and `predict` share the vectorized `_choices`/`_matches`, so they agree by construction.
- Tests rely on per-input event counts (new category = 2 events, direct resonance = 5, each reset +3). Event type names and `data` keys are interpreted only inside GUI adapters; renaming them breaks adapter tests.
- History is non-destructive and snapshots are deep copies, so all algorithm state must be fully deep-copyable. Events are for display only; restoring uses `algorithm_state`.
- `ApplicationController` is the only component that talks to the engine. Panels render an immutable `ExecutionView` and emit intents. Call `_sync_new()` after operations that only append history and `_resync()` after anything that truncates it.
- Panels colour categories via `view.color_index(id)` and name them via `view.category_name(id)` (clusters, lettered A, B, …). Every colour must come from the active `Theme` (`palette.theme()`); never hard-code colours.
- `Dataset` is immutable; `with_point`/`without_point` keep the `uid` so views can tell an edit (keep zoom and log) from a new dataset.
- `AlgorithmAdapter.decision_story` is not shown in the UI but is kept as API and covered by tests; don't remove it.
- To add an algorithm: implement it (usually on `SearchART`), write an adapter in `gui/algorithms/`, register it in `ALGORITHMS`.
- Dual vigilance variants are the plain variant plus `DualVigilanceMixin` (art) and `DualVigilanceAdapterMixin` (gui), each listed first in the bases. The variant's category records need a `cluster` field.

## Commits and branches

- Never commit to `main`. Work on a feature branch and merge it into the integration branch `dev`.
- Keep commits focused and atomic; split bigger changes into small, logical commits.
- Use conventional commits (`feat:`, `build:`, `docs:` …) with an imperative, capitalized subject, no trailing period. Keep messages brief; add a body only when the why is not obvious.
- Inspect staged changes before committing.
- Do not add AI co-author or attribution lines.
- Prefer follow-up commits over amending while addressing review feedback.
