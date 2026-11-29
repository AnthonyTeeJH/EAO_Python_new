"""Numerically safe minimization weights for fitness-proportionate selection."""

import math


def fitness_proportionate_weights(pool):
    """Build current-pool weights, excluding invalid fitness values.

    Positive fitness uses reciprocal proportions. Zero is optimal when all
    fitness values are nonnegative, so only zero-valued individuals compete.
    Signed objectives are scaled into [-1, 1], then translated to positive
    values before taking reciprocals. Every valid pool has a weight of 1.
    """
    if not pool:
        raise ValueError("FPS requires a nonempty population")

    finite = []
    for index, individual in enumerate(pool):
        try:
            fitness = float(individual.fitness)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(fitness):
            finite.append((index, fitness))

    if not finite:
        raise ValueError("FPS requires at least one finite fitness value")

    weights = [0.0] * len(pool)
    minimum = min(fitness for _, fitness in finite)
    if minimum > 0.0:
        # Scaling reciprocals by the minimum avoids overflow, including for
        # subnormal fitness. At least one individual retains weight 1.
        for index, fitness in finite:
            weights[index] = minimum / fitness
    elif minimum == 0.0:
        for index, fitness in finite:
            weights[index] = 1.0 if fitness == 0.0 else 0.0
    else:
        # Subtract after scaling: max_float - (-max_float) would overflow.
        scale = max(abs(fitness) for _, fitness in finite)
        scaled_minimum = minimum / scale
        for index, fitness in finite:
            shifted = 1.0 + (fitness / scale - scaled_minimum)
            weights[index] = 1.0 / shifted

    return weights
