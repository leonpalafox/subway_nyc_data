"""Interactive Hopfield network: draw something, then watch the network remember.

    uv run demo.py

Mouse   click / drag on the grid to paint pixels
1-5     load a stored memory      n   add 20% noise      e   erase the bottom half
i       invert the image          r   random pixels      c   clear
space   RECALL (animated)         q   quit
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

import style
from hopfield import HopfieldNetwork, add_noise, mask
from patterns import NAMES, PATTERNS, SIDE

N = SIDE * SIDE
NEURONS_PER_FRAME = 4  # animation speed


class Demo:
    def __init__(self):
        self.net = HopfieldNetwork(N)
        self.net.train(PATTERNS)
        self.rng = np.random.default_rng()
        self.state = add_noise(PATTERNS[1], 0.3, self.rng)
        self.queue = []  # neurons still to update during an animated recall
        self.paint_value = None
        self.energies = [self.net.energy(self.state)]

        style.apply()
        self.fig = plt.figure(figsize=(12, 5.6))
        self.fig.canvas.manager.set_window_title("Hopfield network demo")
        g = self.fig.add_gridspec(2, 3, width_ratios=[1.3, 1.3, 1], height_ratios=[1, 0.12],
                                  wspace=0.3, hspace=0.25)

        self.ax_img = self.fig.add_subplot(g[0, 0])
        self.img = self.ax_img.imshow(self.grid(), cmap=style.PIXELS, vmin=-1, vmax=1)
        self.ax_img.set_xticks([]); self.ax_img.set_yticks([]); self.ax_img.grid(False)
        self.title = self.ax_img.set_title("")

        self.ax_e = self.fig.add_subplot(g[0, 1])
        (self.e_line,) = self.ax_e.plot([], [], color=style.BLUE)
        self.ax_e.set_title("Energy")
        self.ax_e.set_xlabel("single-neuron updates")

        self.ax_o = self.fig.add_subplot(g[0, 2])
        self.ax_o.grid(axis="y", visible=False)
        self.bars = self.ax_o.barh(NAMES, np.zeros(len(NAMES)), color=style.SERIES, height=0.6, zorder=3)
        self.ax_o.set_xlim(-1, 1); self.ax_o.axvline(0, color=style.INK_2, lw=0.8)
        self.ax_o.invert_yaxis()
        self.ax_o.set_title("Similarity to each memory")

        # A row of buttons for mouse-only users.
        self.buttons = []
        actions = [("Recall ▶", self.start_recall), ("+ Noise", self.noise), ("Erase half", self.erase),
                   ("Invert", self.invert), ("Random", self.random), ("Clear", self.clear)]
        for k, (label, fn) in enumerate(actions):
            ax = self.fig.add_axes([0.08 + k * 0.145, 0.04, 0.13, 0.07])
            b = Button(ax, label, color=style.OFF_PIXEL, hovercolor="#d9e6f7")
            b.on_clicked(lambda _event, fn=fn: fn())
            self.buttons.append(b)

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_drag)
        self.fig.canvas.mpl_connect("button_release_event", lambda e: setattr(self, "paint_value", None))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self.tick)
        self.redraw()

    # ---- helpers ---------------------------------------------------------
    def grid(self):
        return self.state.reshape(SIDE, SIDE)

    def set_state(self, state):
        self.queue = []
        self.state = np.array(state, dtype=float)
        self.energies = [self.net.energy(self.state)]
        self.redraw()

    def redraw(self):
        self.img.set_data(self.grid())
        self.e_line.set_data(np.arange(len(self.energies)), self.energies)
        e = self.energies
        self.ax_e.set_xlim(0, max(len(e), 150))
        self.ax_e.set_ylim(min(e) - 5, max(e) + 5)
        overlaps = self.state @ PATTERNS.T / N
        for b, v in zip(self.bars, overlaps):
            b.set_width(v)
        best = int(np.argmax(np.abs(overlaps)))
        if self.queue:
            status = "recalling…"
        elif abs(overlaps[best]) == 1:
            status = f"memory: {NAMES[best]}" + (" (inverted!)" if overlaps[best] < 0 else "")
        else:
            status = "draw, then press space"
        self.title.set_text(f"E = {self.energies[-1]:.1f}    {status}")
        self.fig.canvas.draw_idle()

    # ---- actions ---------------------------------------------------------
    def start_recall(self):
        self.energies = [self.net.energy(self.state)]
        self.sweep_start = self.state.copy()
        self.queue = list(self.rng.permutation(N))
        self.timer.start()

    def tick(self):
        for _ in range(NEURONS_PER_FRAME):
            if not self.queue:
                break
            self.net.step(self.state, self.queue.pop())
            self.energies.append(self.net.energy(self.state))
        if not self.queue:
            if np.array_equal(self.state, self.sweep_start):  # a full sweep changed nothing: stable
                self.timer.stop()
            else:  # keep going with another sweep
                self.sweep_start = self.state.copy()
                self.queue = list(self.rng.permutation(N))
        self.redraw()

    def noise(self):
        self.set_state(add_noise(self.state, 0.2, self.rng))

    def erase(self):
        self.set_state(mask(self.state, 0.5))

    def invert(self):
        self.set_state(-self.state)

    def random(self):
        self.set_state(self.rng.choice([-1.0, 1.0], N))

    def clear(self):
        self.set_state(-np.ones(N))

    # ---- events ----------------------------------------------------------
    def pixel_at(self, event):
        if event.inaxes is not self.ax_img or event.xdata is None:
            return None
        r, c = int(round(event.ydata)), int(round(event.xdata))
        return r * SIDE + c if 0 <= r < SIDE and 0 <= c < SIDE else None

    def on_press(self, event):
        i = self.pixel_at(event)
        if i is not None:
            self.paint_value = -self.state[i]  # clicking a dark pixel erases, a light one paints
            self.on_drag(event)

    def on_drag(self, event):
        i = self.pixel_at(event)
        if i is not None and self.paint_value is not None and self.state[i] != self.paint_value:
            self.state[i] = self.paint_value
            self.set_state(self.state)

    def on_key(self, event):
        keys = {" ": self.start_recall, "n": self.noise, "e": self.erase,
                "i": self.invert, "r": self.random, "c": self.clear}
        if event.key in keys:
            keys[event.key]()
        elif event.key and event.key.isdigit() and 1 <= int(event.key) <= len(NAMES):
            self.set_state(PATTERNS[int(event.key) - 1])


if __name__ == "__main__":
    print(__doc__)
    Demo()
    plt.show()
