import numpy as np

from hopfield import HopfieldNetwork, add_noise, mask
from patterns import PATTERNS, SIDE

N = SIDE * SIDE


def trained():
    net = HopfieldNetwork(N)
    net.train(PATTERNS)
    return net


def test_weights_are_symmetric_with_zero_diagonal():
    w = trained().weights
    assert np.allclose(w, w.T)
    assert np.all(np.diag(w) == 0)


def test_every_memory_is_a_fixed_point():
    net = trained()
    for p in PATTERNS:
        final, _ = net.recall(p, rng=np.random.default_rng(0))
        assert np.array_equal(final, p)


def test_inverted_memories_are_fixed_points_too():
    net = trained()
    final, _ = net.recall(-PATTERNS[0], rng=np.random.default_rng(0))
    assert np.array_equal(final, -PATTERNS[0])


def test_recall_from_noise():
    net, rng = trained(), np.random.default_rng(42)
    for p in PATTERNS:
        final, _ = net.recall(add_noise(p, 0.1, rng), rng=rng)
        assert np.array_equal(final, p)


def test_recall_from_half_an_image():
    final, _ = trained().recall(mask(PATTERNS[1], 0.45), rng=np.random.default_rng(0))
    assert np.array_equal(final, PATTERNS[1])


def test_energy_never_increases():
    net, rng = trained(), np.random.default_rng(1)
    _, history = net.recall(add_noise(PATTERNS[2], 0.4, rng), rng=rng)
    energies = np.array([e for _, e in history])
    assert np.all(np.diff(energies) <= 1e-9)
