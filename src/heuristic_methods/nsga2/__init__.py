"""NSGA-II real para minimização vetorial na caixa unitária."""

from bisect import bisect_right
from dataclasses import dataclass
from time import perf_counter

import numpy as np


def fronts(values):
    """Ordenação por contagem de dominadores, com rank inicial zero."""
    dominates = ((values[:, None] <= values).all(axis=2)
                 & (values[:, None] < values).any(axis=2))
    count = dominates.sum(axis=0)
    front = np.flatnonzero(count == 0)
    while front.size:
        yield front
        count[front] = -1
        count -= dominates[front].sum(axis=0)
        front = np.flatnonzero(count == 0)


def crowding(values, rng):
    distance = np.zeros(len(values))
    for column in values.T:
        span = np.ptp(column)
        if span > 0:
            order = np.lexsort((rng.random(len(values)), column))
            distance[order[[0, -1]]] = np.inf
            distance[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / span
    return distance


def skyline_insert(ys, zs, y, z):
    """Atualiza a fronteira 2D ordenada por y e com z decrescente."""
    end = bisect_right(ys, y)
    if end and zs[end - 1] <= z:
        return False
    start = end
    if end and ys[end - 1] == y:
        start -= 1
    while end < len(ys) and zs[end] >= z:
        end += 1
    ys[start:end] = [y]
    zs[start:end] = [z]
    return True


def nondominated_indices(values):
    """Primeira frente, com um representante por vetor objetivo idêntico."""
    if values.shape[1] in (2, 3):
        # Em 3D, ao varrer x, apenas pontos anteriores podem dominar o atual.
        order = np.lexsort(values.T[::-1])
        ys, zs, kept = [], [], []
        for index in order:
            if skyline_insert(ys, zs, *values[index, -2:]):
                kept.append(index)
        # Em 2D a primeira coordenada da varredura já é y.
        return np.asarray(kept, dtype=int)
    unique, indices = np.unique(values, axis=0, return_index=True)
    return indices[next(fronts(unique))] if len(unique) else indices


def sbx(first, second, rng, probability, eta):
    lower, upper = np.minimum(first, second), np.maximum(first, second)
    width = upper - lower
    crossed = ((rng.random((len(first), 1)) < probability)
               & (rng.random(first.shape) < .5) & (width > 1e-14))
    lo, hi, delta = lower[crossed], upper[crossed], width[crossed]
    random = rng.random(len(lo))
    power = 1 / (eta + 1)

    def spread(bound_distance):
        beta = 1 + 2 * bound_distance / delta
        alpha = 2 - beta ** (-(eta + 1))
        return np.where(random <= 1 / alpha, (random * alpha) ** power,
                        (1 / (2 - random * alpha)) ** power)

    child_low = .5 * (lo + hi - spread(lo) * delta)
    child_high = .5 * (lo + hi + spread(1 - hi) * delta)
    swap = rng.random(len(lo)) < .5
    a, b = first.copy(), second.copy()
    a[crossed] = np.where(swap, child_high, child_low)
    b[crossed] = np.where(swap, child_low, child_high)
    return np.clip(np.stack((a, b), axis=1).reshape(-1, first.shape[1]), 0, 1)


def polynomial_mutation(points, rng, probability, eta):
    mutated = points.copy()
    mask = rng.random(points.shape) < probability
    x = points[mask]
    u = rng.random(len(x))
    power = 1 / (eta + 1)
    delta = np.where(u < .5,
                     (2 * u + (1 - 2 * u) * (1 - x) ** (eta + 1)) ** power - 1,
                     1 - (2 * (1 - u) + (2 * u - 1) * x ** (eta + 1)) ** power)
    mutated[mask] = np.clip(x + delta, 0, 1)
    return mutated


@dataclass
class Snapshot:
    evaluations: int
    elapsed_s: float
    front: np.ndarray
    front_values: np.ndarray
    archive: np.ndarray
    archive_values: np.ndarray
    working_bytes: int


def nsga2(objective, dimension, seed, population, checkpoints, crossover=.9,
          eta_c=20, mutation=None, eta_m=20):
    """Gera estados observacionais nos checkpoints, incluindo o orçamento final."""
    checkpoints = tuple(checkpoints)
    if (population < 2 or dimension < 1 or not checkpoints or checkpoints[0] < population
            or tuple(sorted(set(checkpoints))) != checkpoints):
        raise ValueError("População, dimensão ou checkpoints inválidos.")
    mutation = 1 / dimension if mutation is None else mutation
    if not (0 <= crossover <= 1 and 0 <= mutation <= 1 and eta_c >= 0 and eta_m >= 0):
        raise ValueError("Parâmetros de variação inválidos.")
    rng = np.random.default_rng(seed)
    elapsed = 0.
    started = perf_counter()

    def evaluate(points):
        values = np.asarray(objective(points), dtype=float)
        if values.ndim != 2 or len(values) != len(points) or not np.isfinite(values).all():
            raise ValueError("A avaliação vetorial precisa devolver objetivos finitos por indivíduo.")
        return values

    def ranks_and_distances():
        rank = np.empty(population, dtype=int)
        distance = np.empty(population)
        for level, front in enumerate(fronts(values)):
            rank[front] = level
            distance[front] = crowding(values[front], rng)
        return rank, distance

    points = rng.random((population, dimension))
    values = evaluate(points)
    rank, distance = ranks_and_distances()
    index = nondominated_indices(values)
    archive, archive_values = points[index], values[index]
    evaluations = population
    peak_bytes = 0
    for checkpoint in checkpoints:
        while evaluations < checkpoint:
            size = min(population, checkpoint - evaluations)
            a, b = rng.integers(population, size=(2, 2 * ((size + 1) // 2)))
            take_a = ((rank[a] < rank[b]) | ((rank[a] == rank[b]) & (
                (distance[a] > distance[b]) | ((distance[a] == distance[b]) & (rng.random(len(a)) < .5)))))
            parents = points[np.where(take_a, a, b)]
            children = sbx(parents[::2], parents[1::2], rng, crossover, eta_c)[:size]
            children = polynomial_mutation(children, rng, mutation, eta_m)
            child_values = evaluate(children)
            combined = np.concatenate((points, children))
            combined_values = np.concatenate((values, child_values))
            selected = []
            remaining = population
            for front in fronts(combined_values):
                if len(front) > remaining:
                    spread = crowding(combined_values[front], rng)
                    front = front[np.lexsort((rng.random(len(front)), -spread))[:remaining]]
                selected.extend(front)
                remaining -= len(front)
                if remaining == 0:
                    break
            points, values = combined[selected], combined_values[selected]
            rank, distance = ranks_and_distances()
            candidates = np.concatenate((archive, children))
            candidate_values = np.concatenate((archive_values, child_values))
            index = nondominated_indices(candidate_values)
            archive, archive_values = candidates[index], candidate_values[index]
            peak_bytes = max(peak_bytes, sum(array.nbytes for array in (
                candidates, candidate_values, archive, archive_values, combined, combined_values, points, values
            )) + len(combined)**2 * (combined_values.shape[1] + 2))
            evaluations += size
        elapsed += perf_counter() - started
        yield Snapshot(evaluations, elapsed, points[rank == 0], values[rank == 0],
                       archive, archive_values, peak_bytes)
        started = perf_counter()
