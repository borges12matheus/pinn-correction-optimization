"""Certificado de otimalidade para a quadrática na caixa unitária."""

from itertools import product

import numpy as np
import pandas as pd

from .global_uniform import minimize_quadratic


def active_set_reference(problem, tol=1e-9):
    hessian = problem.hessian()
    best = None
    for status in product((-1, 0, 1), repeat=problem.dimension):
        status = np.array(status)
        free = status == -1
        active = ~free
        point = np.maximum(status, 0).astype(float)
        if free.any():
            matrix = hessian[np.ix_(free, free)]
            rhs = -problem.b[free] - hessian[np.ix_(free, active)] @ point[active]
            solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
            if np.linalg.norm(matrix @ solution - rhs, ord=np.inf) > tol:
                continue
            if np.any((solution < -tol) | (solution > 1 + tol)):
                # Uma face menor ainda pode conter um ótimo na direção do núcleo.
                continue
            point[free] = np.clip(solution, 0, 1)

        gradient = problem.gradient(point)
        if (np.any(np.abs(gradient[free]) > tol) or np.any(gradient[status == 0] < -tol)
                or np.any(gradient[status == 1] > tol)):
            continue
        value = problem.objective(point)
        kkt = problem.kkt(point)
        if kkt <= tol and (best is None or value < best[1]):
            best = point, value, kkt

    if best is None:
        raise RuntimeError("Nenhum conjunto ativo certificou o ótimo da quadrática.")
    return best


def uniform_reference(problem):
    ones = np.ones(problem.dimension)
    return minimize_quadratic(pd.Series({
        "c": problem.c, "b": problem.b @ ones, "a": ones @ problem.q @ ones,
    }))
