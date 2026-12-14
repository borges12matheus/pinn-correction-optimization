"""Indicadores geométricos para minimização, na escala ideal–nadir."""

import numpy as np
from scipy.spatial import cKDTree

from src.heuristic_methods.nsga2 import skyline_insert


def distinct_indices(values, tolerance):
    """Retém o primeiro de cada vizinhança de raio L-infinito."""
    if tolerance == 0:
        return np.sort(np.unique(values, axis=0, return_index=True)[1])
    tree = cKDTree(values)
    keep = np.ones(len(values), dtype=bool)
    for index, point in enumerate(values):
        if keep[index]:
            neighbors = np.asarray(tree.query_ball_point(point, tolerance, p=np.inf), dtype=int)
            keep[neighbors[neighbors > index]] = False
    return np.flatnonzero(keep)


def farthest_indices(values, size):
    extremes = list(dict.fromkeys(np.r_[np.argmin(values, axis=0), np.argmax(values, axis=0)]))
    if size >= len(values):
        return np.arange(len(values))
    selected = extremes[:size]
    nearest = np.min(np.sum((values[:, None] - values[selected])**2, axis=2), axis=1)
    while len(selected) < size:
        nearest[selected] = -1
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, np.sum((values - values[index])**2, axis=1))
    return np.asarray(selected)


def hypervolume(values, reference):
    values, reference = np.asarray(values), np.asarray(reference)
    if values.ndim != 2 or values.shape[1] != 3 or reference.shape != (3,):
        raise ValueError("O hypervolume usa três objetivos.")
    if not (np.isfinite(values).all() and np.isfinite(reference).all() and (values <= reference).all()):
        raise ValueError("O ponto de hypervolume precisa dominar todos os candidatos.")
    order = np.lexsort(values.T[::-1])
    ys, zs = [], []
    volume, area = 0., 0.
    last = values[order[0], 0] if len(values) else reference[0]
    for x, y, z in values[order]:
        volume += (x - last) * area
        if skyline_insert(ys, zs, y, z):
            width = np.diff(np.r_[ys, reference[1]])
            area = width @ (reference[2] - np.asarray(zs))
        last = x
    return float(volume + (reference[0] - last) * area)


def comparisons(values, reference):
    """IGD+, epsilon aditivo e coberturas fracas nos dois sentidos."""
    length = len(reference)
    if not length or not len(values):
        raise ValueError("Os indicadores precisam de conjuntos não vazios.")
    squared_sum = 0.
    epsilon = -np.inf
    covered = 0
    reverse = np.zeros(len(values), dtype=bool)
    size = max(1, min(256, 250000 // len(values)))
    for start in range(0, length, size):
        goal = reference[start:start + size]
        x, y, z = [actual[None, :] - target[:, None]
                   for actual, target in zip(values.T, goal.T)]
        worst = np.maximum(np.maximum(x, y), z).min(axis=1)
        epsilon = max(epsilon, worst.max())
        covered += (worst <= 0).sum()
        reverse |= ((x >= 0) & (y >= 0) & (z >= 0)).any(axis=0)
        for delta in (x, y, z):
            np.maximum(delta, 0, out=delta)
            np.square(delta, out=delta)
        squared_sum += np.sqrt((x + y + z).min(axis=1)).sum()
    return dict(igd_plus=squared_sum / length, epsilon=epsilon,
                coverage_to_ref=covered / length, coverage_from_ref=reverse.mean())


def weak_coverage(source, target):
    dominated = 0
    size = max(1, min(256, 250000 // len(source)))
    for start in range(0, len(target), size):
        block = target[start:start + size]
        x, y, z = [actual[None, :] <= point[:, None] for actual, point in zip(source.T, block.T)]
        dominated += (x & y & z).any(axis=1).sum()
    return dominated / len(target)


def quality(values, reference, sampled, hv_point):
    nearest = cKDTree(values).query(values, k=2, p=1)[0][:, 1] if len(values) > 1 else []
    return dict(hv=hypervolume(values, hv_point), **comparisons(values, reference),
                igd_plus_sampled=comparisons(values, sampled)["igd_plus"],
                spacing=float(np.std(nearest, ddof=1)) if len(nearest) > 1 else 0.,
                cardinality=len(values), **{f"span_{i}": span for i, span in enumerate(np.ptp(values, axis=0))})
