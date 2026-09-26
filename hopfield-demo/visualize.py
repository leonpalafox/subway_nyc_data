"""Generate every figure in images/.  Run:  uv run visualize.py"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import style
from hopfield import HopfieldNetwork, add_noise, mask
from patterns import NAMES, PATTERNS, SIDE

OUT = Path("images")
OUT.mkdir(exist_ok=True)
N = SIDE * SIDE
style.apply()

net = HopfieldNetwork(N)
net.train(PATTERNS)


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. The memories we store -------------------------------------------------
def memories():
    fig, axes = plt.subplots(1, len(NAMES), figsize=(2 * len(NAMES), 2.4))
    for ax, name, p in zip(axes, NAMES, PATTERNS):
        style.show_pixels(ax, p, name)
    fig.suptitle("The 5 memories stored in a 144-neuron network", fontweight="bold")
    save(fig, "memories.png")


# 2. Hebbian weights -------------------------------------------------------
def weights():
    fig = plt.figure(figsize=(12, 4.6))
    grid = fig.add_gridspec(2, 7, width_ratios=[4.2, 0.2, 1.1, 1, 1, 1, 1], wspace=0.35)

    ax = fig.add_subplot(grid[:, 0])
    lim = np.abs(net.weights).max()
    im = ax.imshow(net.weights, cmap=style.DIVERGING, vmin=-lim, vmax=lim)
    ax.grid(False)
    ax.set_title("Weight matrix W  (144 x 144)")
    ax.set_xlabel("neuron j"); ax.set_ylabel("neuron i")
    fig.colorbar(im, cax=fig.add_subplot(grid[:, 1]), label="weight  (blue = agree, orange = disagree)")
    fig.add_subplot(grid[:, 2]).axis("off")  # breathing room

    # Each row of W, reshaped to 12x12, shows what one neuron "wants" the image to look like.
    for k, neuron in enumerate([3 * SIDE + 3, 5 * SIDE + 6, 9 * SIDE + 5, 1 * SIDE + 10,
                                7 * SIDE + 1, 10 * SIDE + 8, 0 * SIDE + 6, 4 * SIDE + 9]):
        a = fig.add_subplot(grid[k // 4, 3 + k % 4])
        a.imshow(net.weights[neuron].reshape(SIDE, SIDE), cmap=style.DIVERGING, vmin=-lim, vmax=lim)
        r, c = divmod(neuron, SIDE)
        a.scatter([c], [r], s=40, facecolor="none", edgecolor=style.INK, linewidth=1.5)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(f"neuron ({r},{c})", fontsize=9)
    fig.text(0.75, 0.98, "One row of W = who each neuron listens to (circled = itself)",
             ha="center", fontsize=11, fontweight="bold")
    save(fig, "weights.png")


# 3. The hero animation: noisy input -> memory, energy rolling downhill -----
def recall_gif(scenes=(("smiley", 0.35), ("note", 0.35), ("tree", 0.35)), seed=3):
    rng = np.random.default_rng(seed)
    runs = []
    for name, noise in scenes:
        _, history = net.recall(add_noise(PATTERNS[NAMES.index(name)], noise, rng), rng=rng)
        states = np.array([s for s, _ in history])
        last_change = np.flatnonzero(np.any(states[1:] != states[:-1], axis=1)).max() + 2
        runs.append((states[:last_change], np.array([e for _, e in history])[:last_change]))

    # (run, update) pairs to draw: every 3rd update, then hold on the answer.
    frames = [(r, t) for r, (states, _) in enumerate(runs)
              for t in list(range(0, len(states), 3)) + [len(states) - 1] * 20]

    fig = plt.figure(figsize=(11, 3.8))
    g = fig.add_gridspec(1, 3, width_ratios=[1, 1.4, 1.2], wspace=0.35)
    ax_img, ax_e, ax_o = (fig.add_subplot(g[i]) for i in range(3))

    img = ax_img.imshow(np.zeros((SIDE, SIDE)), cmap=style.PIXELS, vmin=-1, vmax=1)
    ax_img.set_xticks([]); ax_img.set_yticks([]); ax_img.grid(False)
    title = ax_img.set_title("")

    (ghost,) = ax_e.plot([], [], color=style.GRID)
    (line,) = ax_e.plot([], [], color=style.BLUE)
    (dot,) = ax_e.plot([], [], "o", color=style.BLUE, markersize=8, markeredgecolor=style.SURFACE)
    ax_e.set_title("Energy only ever goes down")
    ax_e.set_xlabel("single-neuron updates"); ax_e.set_ylabel("energy E")

    ax_o.grid(axis="y", visible=False)
    bars = ax_o.barh(NAMES, np.zeros(len(NAMES)), color=style.SERIES, height=0.6, zorder=3)
    ax_o.set_xlim(-1, 1); ax_o.axvline(0, color=style.INK_2, lw=0.8)
    ax_o.invert_yaxis()
    ax_o.set_title("Similarity to each memory")
    ax_o.set_xlabel("overlap  (1 = identical)")

    def draw(frame):
        r, t = frame
        states, energies = runs[r]
        img.set_data(states[t].reshape(SIDE, SIDE))
        title.set_text(f"update {t:>3}" + ("   ✓ recalled" if t == len(states) - 1 else ""))
        ghost.set_data(np.arange(len(energies)), energies)
        line.set_data(np.arange(t + 1), energies[: t + 1])
        dot.set_data([t], [energies[t]])
        ax_e.set_xlim(-5, len(energies) + 5)
        ax_e.set_ylim(energies.min() - 5, energies.max() + 5)
        for b, v in zip(bars, states[t] @ PATTERNS.T / N):
            b.set_width(v)
        return [img, line, dot, *bars]

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(OUT / "recall.gif", writer=PillowWriter(fps=20), dpi=90)
    plt.close(fig)
    print("wrote", OUT / "recall.gif")


def _strip(rows, labels, title, name, last="stored memory"):
    snaps = [0, 30, 60, 100]
    cols = ["input"] + [f"t = {t}" for t in snaps[1:]] + ["final", last]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.6 * len(cols), 1.8 * len(rows)))
    for r, (history, memory) in enumerate(rows):
        states = [history[min(t, len(history) - 1)][0] for t in snaps] + [history[-1][0], memory]
        for c, state in enumerate(states):
            style.show_pixels(axes[r, c], state, cols[c] if r == 0 else None)
        axes[r, 0].set_ylabel(labels[r], fontsize=9, color=style.INK_2)
    fig.suptitle(title, fontweight="bold")
    save(fig, name)


# 4. Recall filmstrips ------------------------------------------------------
def filmstrip():
    rng = np.random.default_rng(11)
    cases = [("heart", "30% flipped"), ("smiley", "bottom erased"), ("tree", "30% flipped"),
             ("house", "40% flipped"), ("note", "30% flipped")]
    rows, labels = [], []
    for name, how in cases:
        p = PATTERNS[NAMES.index(name)]
        while True:  # show a successful run; failures() shows the other kind
            if how == "bottom erased":
                corrupted = mask(p, 0.45)
            else:
                corrupted = add_noise(p, float(how[:2]) / 100, rng)
            final, history = net.recall(corrupted, rng=rng)
            if np.array_equal(final, p):
                break
        rows.append((history, p))
        labels.append(how)
    _strip(rows, labels, "Recall: damaged inputs flow back to the stored memory", "filmstrip.png")


# 4b. ...and when it goes wrong --------------------------------------------
def failures():
    rng = np.random.default_rng(0)
    house, note = PATTERNS[NAMES.index("house")], PATTERNS[NAMES.index("note")]
    mix = np.sign(PATTERNS[1] + PATTERNS[2] + PATTERNS[3])  # majority vote of smiley, tree, house
    rows = [
        (net.recall(mask(house, 0.45), rng=rng)[1], house),  # too little info: wrong valley
        (net.recall(add_noise(-note, 0.2, rng), rng=rng)[1], -note),              # the inverted memory is stable too!
        (net.recall(add_noise(mix, 0.1, rng), rng=rng)[1], mix),  # a stable blend nobody stored
    ]
    labels = ["house, bottom erased", "noisy inverted note", "smiley+tree+house\nmajority blend"]
    _strip(rows, labels, "When recall fails: wrong valleys, inverted memories and spurious mixtures",
           "failures.png", last="compare with")


# 5. Energy landscape: walk pixel-by-pixel from one memory to another -------
def landscape():
    fig, ax = plt.subplots(figsize=(10, 4))
    rng = np.random.default_rng(0)
    for (a, b), color in [((0, 1), style.BLUE), ((2, 3), style.ORANGE), ((1, 4), style.AQUA)]:
        state = PATTERNS[a].copy()
        diff = rng.permutation(np.flatnonzero(PATTERNS[a] != PATTERNS[b]))
        energies = [net.energy(state)]
        for i in diff:
            state[i] *= -1
            energies.append(net.energy(state))
        t = np.linspace(0, 1, len(energies))
        ax.plot(t, energies, color=color, label=f"{NAMES[a]} → {NAMES[b]}")
        ax.plot([0, 1], [energies[0], energies[-1]], "o", color=color, markersize=9,
                markeredgecolor=style.SURFACE, markeredgewidth=2)
    ax.set_xlabel("fraction of the way from memory A to memory B (flipping differing pixels)")
    ax.set_ylabel("energy E")
    ax.set_title("Memories are valleys: moving between them means climbing a hill")
    ax.legend(loc="lower center", ncol=3)
    save(fig, "energy_landscape.png")


# 6. Basins of attraction: how much noise can each memory survive? ---------
def basins(trials=60):
    rng = np.random.default_rng(1)
    levels = np.linspace(0, 0.5, 21)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (name, p) in enumerate(zip(NAMES, PATTERNS)):
        success = []
        for f in levels:
            hits = sum(np.array_equal(net.recall(add_noise(p, f, rng), rng=rng)[0], p) for _ in range(trials))
            success.append(hits / trials)
        ax.plot(levels * 100, np.array(success) * 100, color=style.SERIES[k], label=name)
    ax.set_xlabel("% of pixels flipped in the input")
    ax.set_ylabel("% of perfect recalls")
    ax.set_title("Basins of attraction: how much damage each memory survives")
    ax.legend(loc="lower left")
    save(fig, "basins.png")


# 7. Capacity: how many random memories fit in N neurons? -----------------
def capacity(n=100, trials=6):
    rng = np.random.default_rng(2)
    ratios = np.linspace(0.02, 0.3, 15)
    recalled = []
    for alpha in ratios:
        p = max(1, round(alpha * n))
        hits = []
        for _ in range(trials):
            pats = rng.choice([-1.0, 1.0], size=(p, n))
            h = HopfieldNetwork(n); h.train(pats)
            for x in pats:  # start AT a memory with 5% noise: does it stay there?
                final, _ = h.recall(add_noise(x, 0.05, rng), rng=rng, record=False)
                hits.append(final @ x / n > 0.95)
        recalled.append(np.mean(hits) * 100)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ratios, recalled, "o-", color=style.BLUE, markersize=7, markeredgecolor=style.SURFACE)
    ax.axvline(0.138, color=style.INK_2, lw=1, ls="--")
    ax.text(0.145, 85, "theory: ~0.138 N memories\nbefore recall collapses", color=style.INK_2, fontsize=9)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("memories stored / neurons   (P / N)")
    ax.set_ylabel("% of memories recalled (>95% correct)")
    ax.set_title(f"Capacity: cram in too many memories and they blur together (N = {n})")
    save(fig, "capacity.png")


if __name__ == "__main__":
    only = sys.argv[1:]  # e.g. `uv run visualize.py failures filmstrip`
    for make in [memories, weights, recall_gif, filmstrip, failures, landscape, basins, capacity]:
        if not only or make.__name__ in only:
            make()
