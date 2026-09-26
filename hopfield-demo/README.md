# Hopfield networks, in 60 lines of NumPy

A tiny, readable demo of a **Hopfield network**: a brain-inspired memory that can
recover a whole picture from a damaged or half-erased copy.

![recall animation](images/recall.gif)

*Left: a noisy picture being repaired one neuron at a time. Middle: the network's
energy, which can only go down. Right: how similar the current state is to each stored memory.*

## Quick start

```bash
uv sync                  # install numpy + matplotlib into .venv
uv run demo.py           # 🎨 interactive demo: draw, add noise, hit space
uv run visualize.py      # regenerate every figure in images/
uv run pytest            # run the tests
```

![interactive demo](images/demo.png)

| Key | Action | Key | Action |
|---|---|---|---|
| mouse | paint / erase pixels | `space` | **recall** (animated) |
| `1`–`5` | load a stored memory | `n` | add 20% noise |
| `e` | erase the bottom half | `i` | invert |
| `r` | random pixels | `c` | clear |

## How it works (the whole idea)

1. **Neurons.** Each of the 144 pixels of a 12x12 image is a neuron that is either
   `+1` (on) or `-1` (off).
2. **Storing memories (Hebb's rule).** For every pair of pixels, look at all the stored
   pictures. If the two pixels usually agree, connect them with a positive weight; if
   they usually disagree, use a negative weight:
   `W = (1/N) Σ x xᵀ`, with no self-connections.
3. **Recall.** Pick a neuron and let it take a vote: `s_i = sign(Σ_j W_ij s_j)`.
   Repeat for every neuron, in random order, until nobody wants to change.
4. **Why it works.** Each flip can only lower the energy `E = -½ sᵀWs`, so the state
   rolls downhill, and the stored pictures sit at the bottoms of the valleys.

The whole network is in [`hopfield.py`](hopfield.py).

## Visual tour

**The memories.** Five hand-drawn 12x12 pictures ([`patterns.py`](patterns.py)).

![memories](images/memories.png)

**The weights.** Hebb's rule turns the memories into a 144x144 matrix. Reshape one row
and you can see what a single neuron "listens to": ghostly overlays of all five pictures.

![weights](images/weights.png)

**Recall in action.** Flipped pixels or a missing half both flow back to the right memory.

![filmstrip](images/filmstrip.png)

**Memories are valleys.** Walk pixel by pixel from one memory to another and the energy
climbs over a hill and drops into the next valley.

![energy landscape](images/energy_landscape.png)

**Basins of attraction.** Recall is perfect up to roughly 20–30% damage, then collapses
as the input gets closer to a *different* valley.

![basins](images/basins.png)

**When it goes wrong.** Given too little information, the network lands in the wrong
valley. Every inverted memory is also stable, and blends of memories create
*spurious* valleys nobody stored.

![failures](images/failures.png)

**Capacity.** A Hopfield network with `N` neurons holds about `0.138 N` random memories.
Past that, the memories interfere and recall breaks down.

![capacity](images/capacity.png)

## Files

| File | What's inside |
|---|---|
| `hopfield.py` | The network: `train`, `energy`, `step`, `recall`, plus `add_noise` / `mask` |
| `patterns.py` | The five pixel-art memories, drawn as ASCII |
| `visualize.py` | Builds every figure and the GIF in `images/` |
| `demo.py` | Interactive matplotlib app |
| `style.py` | Shared colors and plot styling |
| `tests/` | Small pytest suite (memories are stable, energy never rises, …) |
