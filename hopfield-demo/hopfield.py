"""A tiny, readable Hopfield network.

A Hopfield network is a single layer of binary neurons (+1 / -1) that are all
connected to each other. You "store" memories by setting the connection
weights with Hebb's rule ("neurons that fire together, wire together").
Later, if you give the network a noisy or partial memory, it flips neurons one
at a time until it settles into the closest stored memory.

Every flip can only lower (or keep) a quantity called the *energy*, so the
network always rolls downhill into a valley. Each stored memory is a valley.
"""

import numpy as np


class HopfieldNetwork:
    def __init__(self, n_neurons: int):
        self.n = n_neurons
        self.weights = np.zeros((n_neurons, n_neurons))

    def train(self, patterns: np.ndarray) -> None:
        """Store patterns (shape: [n_patterns, n_neurons], values +1/-1) with Hebb's rule.

        W = (1/N) * sum_p  x_p x_p^T      and no self-connections (diagonal = 0).
        """
        patterns = np.asarray(patterns, dtype=float)
        self.weights = patterns.T @ patterns / self.n
        np.fill_diagonal(self.weights, 0)

    def energy(self, state: np.ndarray) -> float:
        """E = -1/2 * s^T W s.  Stored memories sit at the bottom of energy valleys."""
        return -0.5 * state @ self.weights @ state

    def step(self, state: np.ndarray, i: int) -> np.ndarray:
        """Update one neuron: it takes the sign of the weighted vote of all other neurons."""
        vote = self.weights[i] @ state
        state[i] = 1 if vote >= 0 else -1
        return state

    def recall(self, state: np.ndarray, max_sweeps: int = 10, rng=None, record: bool = True):
        """Run asynchronous updates until nothing changes.

        Returns the final state and a history of (state, energy) snapshots,
        one per single-neuron update, which is handy for animations.
        Pass record=False to skip the history when you only need the answer.
        """
        rng = rng or np.random.default_rng()
        state = np.array(state, dtype=float)
        history = [(state.copy(), self.energy(state))]
        for _ in range(max_sweeps):
            previous = state.copy()
            for i in rng.permutation(self.n):  # visit neurons in random order
                self.step(state, i)
                if record:
                    history.append((state.copy(), self.energy(state)))
            if np.array_equal(state, previous):  # converged: a stable memory
                break
        return state, history


def add_noise(pattern: np.ndarray, fraction: float, rng=None) -> np.ndarray:
    """Flip a random `fraction` of the pixels."""
    rng = rng or np.random.default_rng()
    noisy = pattern.copy()
    flip = rng.choice(len(pattern), size=int(fraction * len(pattern)), replace=False)
    noisy[flip] *= -1
    return noisy


def mask(pattern: np.ndarray, keep_top: float) -> np.ndarray:
    """Keep only the top `keep_top` fraction of rows of a square image; blank the rest."""
    side = int(np.sqrt(len(pattern)))
    img = pattern.reshape(side, side).copy()
    img[int(keep_top * side):] = -1
    return img.ravel()
