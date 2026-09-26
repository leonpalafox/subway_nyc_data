# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## What this project is

A **teaching demo** of Hopfield networks. The number-one goal is that someone new to
the topic can read the code top to bottom and understand it. Clarity beats cleverness,
speed and generality every time.

## Setup & commands

This project uses [uv](https://docs.astral.sh/uv/). Never use `pip` directly and never
commit `.venv/`.

```bash
uv sync                          # install dependencies
uv run pytest                    # tests (fast, < 1 s) — run before every commit
uv run visualize.py              # regenerate ALL figures in images/ (~1 min)
uv run visualize.py basins recall_gif  # regenerate only the named figures (function names)
uv run demo.py                   # interactive demo (needs a display)
uv add <pkg> / uv add --dev <pkg># add a dependency (updates pyproject.toml + uv.lock)
```

## Layout

| File | Role |
|---|---|
| `hopfield.py` | The model. `HopfieldNetwork` (`train`, `energy`, `step`, `recall`) and the helpers `add_noise` / `mask`. |
| `patterns.py` | The stored memories as 12x12 ASCII art (`#` = +1, `.` = -1). Exports `NAMES`, `PATTERNS`, `SIDE`. |
| `visualize.py` | One function per figure; each writes one file to `images/`. |
| `demo.py` | Interactive matplotlib app (`Demo` class; keyboard and button actions). |
| `style.py` | The shared palette, colormaps and `rcParams`, plus `show_pixels()`. |
| `tests/` | pytest suite covering the model's core guarantees. |
| `images/` | Generated output, committed so the README renders on GitHub. |

## Code style

- Plain NumPy + matplotlib only. No PyTorch, no classes beyond `HopfieldNetwork` and `Demo`.
- Keep `hopfield.py` short (≈ 75 lines including comments) and heavily commented in plain English. Every
  formula in a docstring should match the code line beneath it.
- Neuron states are always `float` arrays of `+1.0` / `-1.0`, shape `(N,)`. Images are
  flattened row-major; reshape with `(SIDE, SIDE)`.
- Update neurons **asynchronously** (one at a time, random order). That is what
  guarantees the energy never goes up; don't switch to synchronous updates.
- Pass an explicit `np.random.default_rng(seed)` in figures and tests so the output is
  reproducible.

## Visualization rules

- Use the colors in `style.py` and never hard-code hex values elsewhere. Pixels use
  `style.PIXELS`, weights use the diverging `style.DIVERGING` (orange < 0 < blue,
  symmetric `vmin/vmax`), and memories take `style.SERIES` in `NAMES` order.
  A memory keeps the same color in every chart.
- One y-axis per chart. Titles state the takeaway ("Energy only ever goes down"), not
  just the variable name.
- After changing a figure, regenerate it and **look at the PNG** for overlaps and clipping
  before committing.
- Keep GIFs under ~1 MB (sub-sample frames and use `dpi=90`).

## Adding a memory

Add a 12x12 entry to `ART` in `patterns.py`, then run `uv run pytest`. Highly
correlated drawings interfere, so check `PATTERNS @ PATTERNS.T / 144` and keep the
off-diagonal overlaps below about 0.35. `style.SERIES` has five colors; add a sixth
from the same palette family if you go past five memories.

## Before committing

1. `uv run pytest` passes.
2. If model, pattern or style code changed, run `uv run visualize.py` and commit the
   updated `images/`.
3. Keep the README's visual tour in sync with the figures.
