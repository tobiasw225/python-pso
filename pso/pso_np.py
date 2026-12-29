"""NumPy implementation of the particle swarm optimizer in pso.ipynb."""

from collections.abc import Callable
from functools import partial

import numpy as np

from pso.eval_funcs import eval_rastrigin


def run_pso(
    num_particles: int,
    dims: int,
    iterations: int,
    *,
    objective: Callable[[np.ndarray], np.ndarray] = partial(eval_rastrigin, axis=1),
    bound: float = 5.2,
    seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """Minimize an objective in [-bound, bound] and return (best point, score).

    Each iteration evaluates the entire swarm once, including the initial
    positions. The objective receives a (num_particles, dims) array and must
    return one finite score per particle.
    """
    if num_particles < 1 or dims < 1 or iterations < 1:
        raise ValueError("num_particles, dims and iterations must be positive")
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive")

    def evaluate(points):
        scores = np.asarray(objective(points), dtype=float)
        if scores.shape != (num_particles,) or not np.isfinite(scores).all():
            raise ValueError("objective must return one finite score per particle")
        return scores

    rng = np.random.default_rng(seed)
    shape = (num_particles, dims)
    positions = rng.uniform(-bound, bound, size=shape)
    velocities = rng.uniform(-bound, bound, size=shape)
    best_positions = positions.copy()
    best_scores = evaluate(positions).copy()

    for inertia in np.linspace(0.9, 0.4, iterations - 1):
        global_best = best_positions[best_scores.argmin()]
        personal, social = rng.random((2, num_particles, dims))
        velocities = (
            inertia * velocities
            + 1.494 * personal * (best_positions - positions)
            + 1.494 * social * (global_best - positions)
        )
        positions = np.clip(positions + velocities, -bound, bound)
        scores = evaluate(positions)
        improved = scores < best_scores
        best_positions[improved] = positions[improved]
        best_scores[improved] = scores[improved]

    index = best_scores.argmin()
    return best_positions[index].copy(), float(best_scores[index])
