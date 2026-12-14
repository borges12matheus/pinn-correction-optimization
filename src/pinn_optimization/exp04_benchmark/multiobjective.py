"""Objetivos congelados e métodos de soma ponderada do EXP-04."""

from itertools import product
from time import perf_counter

import numpy as np

from src.classical_methods.metrica_variavel import metrica_variavel
from src.heuristic_methods.nsga2 import nondominated_indices

from ..benchmark_solvers import BudgetReached
from ..exp03_data import KNOTS


THETA = [f"theta_{i}" for i in range(1, 6)]
WEIGHTS = ["w_fine", "w_cont", "w_dns"]


def errors(points, blocks):
    points = np.asarray(points)
    residuals = points @ blocks[:, :, :-1].transpose(0, 2, 1) + blocks[:, None, :, -1]
    return (residuals**2).sum(axis=-1).T


def validate_reduction(data, blocks, tolerance):
    points = np.vstack([np.repeat([[0], [.25], [.5], [.75], [1]], len(KNOTS), axis=1),
                        np.random.default_rng(0).random((20, len(KNOTS)))])
    field = data.coarse[:, :, None] + data.delta[:, :, None] * (data.basis @ points.T)[:, None, :]
    direct = direct_field_errors(data, field)
    reduced = errors(points, blocks)
    expected = direct / data.scales
    np.testing.assert_allclose(reduced, expected, **tolerance)
    return float(np.max(np.abs(reduced - expected)))


def direct_field_errors(data, field):
    from scipy.interpolate import LinearNDInterpolator

    fine = ((field[data.fine_mask] - data.fine[data.fine_mask, :, None])**2).sum(axis=1).mean(axis=0)
    continuity = (data.divergence(field)[data.cont_mask]**2).mean(axis=0)
    interpolate = LinearNDInterpolator(data.triangulation, field)
    dns = station_errors(interpolate, data.calibration)
    # Média por estação em cada componente, seguida de soma das componentes.
    calibration = sum(np.mean([value for (_, c), value in dns.items() if c == component], axis=0)
                      for component in (0, 1))
    return np.column_stack((fine, continuity, calibration))


def station_errors(interpolate, lines):
    return {(line.station, line.component): line.weights @ (
        interpolate(line.query)[line.endpoints, line.component] - line.observed[:, None]
    )**2 for line in lines}


def simplex(steps):
    return np.array([(i, j, steps - i - j) for i in range(steps + 1)
                     for j in range(steps - i + 1)]) / steps


def spread_weights(steps):
    """Vértices, baricentro e sequência maximin com desempate pela ordem da grade."""
    initial = np.vstack((np.eye(3), np.full(3, 1 / 3)))
    candidates = simplex(steps)
    nearest = np.min(np.sum((candidates[:, None] - initial)**2, axis=2), axis=1)
    yield from initial
    for _ in candidates:
        index = np.argmax(nearest)
        if nearest[index] <= 1e-30:
            return
        weight = candidates[index]
        yield weight
        nearest = np.minimum(nearest, np.sum((candidates - weight)**2, axis=1))


def coefficients(blocks):
    matrix = blocks[:, :, :-1]
    return matrix.transpose(0, 2, 1) @ matrix, 2 * np.einsum("ijk,ij->ik", matrix, blocks[:, :, -1])


def certified_weights(weights, blocks, tol):
    """Enumera as mesmas faces do EXP-03, em lotes de pesos.

    A pseudoinversa produz um candidato por face. Em faces singulares,
    interseções viáveis com faces próprias são também examinadas, preservando
    os candidatos KKT distintos encontrados sem supor unicidade.
    """
    started = perf_counter()
    q, linear = coefficients(blocks)
    hessian = 2 * np.einsum("wi,ijk->wjk", weights, q)
    linear = weights @ linear
    dimension = blocks.shape[-1] - 1
    weight_ids, points, certificates = [], [], []
    systems = faces = main_bytes = 0
    for status in product((-1, 0, 1), repeat=dimension):
        status = np.array(status)
        free = status == -1
        point = np.tile(np.maximum(status, 0).astype(float), (len(weights), 1))
        feasible = np.ones(len(weights), dtype=bool)
        faces += len(weights)
        matrix_bytes = 0
        if free.any():
            matrix = hessian[:, free][:, :, free]
            rhs = -linear[:, free] - np.einsum("wij,wj->wi", hessian[:, free], point)
            u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
            cutoff = np.finfo(float).eps * free.sum() * singular[:, :1]
            projected = np.einsum("wji,wj->wi", u, rhs)
            scaled = np.divide(projected, singular, out=np.zeros_like(projected), where=singular > cutoff)
            solution = np.einsum("wji,wj->wi", vh, scaled)
            feasible = ((solution >= -tol) & (solution <= 1 + tol)).all(axis=1)
            point[:, free] = np.clip(solution, 0, 1)
            systems += len(weights)
            matrix_bytes = sum(array.nbytes for array in (matrix, rhs, u, singular, vh, projected, scaled, solution))
        gradient = np.einsum("wij,wj->wi", hessian, point) + linear
        kkt = np.abs(point - np.clip(point - gradient, 0, 1)).max(axis=1)
        signed = ((np.abs(gradient[:, free]) <= tol).all(axis=1)
                  & (gradient[:, status == 0] >= -tol).all(axis=1)
                  & (gradient[:, status == 1] <= tol).all(axis=1))
        ok = feasible & signed & (kkt <= tol)
        weight_ids.append(np.flatnonzero(ok))
        points.append(point[ok])
        certificates.append(kkt[ok])
        main_bytes = max(main_bytes, matrix_bytes + hessian.nbytes + linear.nbytes + 3 * point.nbytes)
    ids = np.concatenate(weight_ids)
    points = np.concatenate(points)
    kkt = np.concatenate(certificates)
    ids_points = np.column_stack((ids, points))
    _, keep = np.unique(ids_points, axis=0, return_index=True)
    ids, points, kkt = ids[keep], points[keep], kkt[keep]
    if np.unique(ids).size != len(weights):
        raise ArithmeticError("Há pesos sem certificado KKT.")
    values = errors(points, blocks)
    cost = dict(elapsed_s=perf_counter() - started, weights=len(weights), faces=faces,
                linear_systems=systems, evaluations=len(points), gradients=0,
                face_gradient_checks=faces, scalar_only_calls=0,
                working_bytes=main_bytes)
    return ids, points, values, kkt, cost


def bfgs_snapshots(blocks, config):
    """Mesmo BFGS restrito do EXP-03, avaliando os três resíduos em cada chamada."""
    checkpoints = config["checkpoints"]
    schedule = spread_weights(config["ws_steps"]["bfgs"])
    q, b = coefficients(blocks)
    budget = checkpoints[-1]
    points = np.empty((budget, blocks.shape[-1] - 1))
    values, weights = np.empty((budget, 3)), np.empty((budget, 3))
    done_points, done_values, done_weights = [], [], []
    snapshots = []
    evaluations = gradients = weight_count = 0
    failures = 0
    started = perf_counter()

    def snapshot():
        current_points = np.asarray(done_points).reshape(-1, points.shape[1])
        current_values = np.asarray(done_values).reshape(-1, 3)
        current_weights = np.asarray(done_weights).reshape(-1, 3)
        front = nondominated_indices(current_values)
        archive = nondominated_indices(values[:evaluations])
        snapshots.append((
            dict(evaluations=evaluations, gradients=gradients, weights=weight_count,
                 completed_weights=len(done_weights), line_search_failures=failures,
                 elapsed_s=perf_counter() - started,
                 working_bytes=points.nbytes + values.nbytes + weights.nbytes),
            (current_points[front], current_values[front], current_weights[front]),
            (points[archive], values[archive], weights[archive]),
        ))

    for weight in schedule:
        weight_count += 1
        best_value = np.inf
        best_index = None
        weighted_q = np.tensordot(weight, q, axes=1)
        weighted_b = weight @ b

        def objective(*coordinates):
            nonlocal evaluations, best_value, best_index
            if evaluations == budget:
                raise BudgetReached
            if evaluations in checkpoints:
                snapshot()
            point = np.asarray(coordinates)
            vector = errors(point[None], blocks)[0]
            value = float(vector @ weight)
            points[evaluations], values[evaluations], weights[evaluations] = point, vector, weight
            if value < best_value:
                best_value, best_index = value, evaluations
            evaluations += 1
            return value

        def gradient(*coordinates):
            nonlocal gradients
            gradients += 1
            return 2 * (weighted_q @ coordinates) + weighted_b

        try:
            metrica_variavel(objective, gradient, np.full(points.shape[1], config["bfgs_initial_theta"]),
                             limites=(0., 1.), verbose=False, **config["bfgs"])
        except BudgetReached:
            break
        except ArithmeticError:
            failures += 1
        done_points.append(points[best_index])
        done_values.append(values[best_index])
        done_weights.append(weight)
        if evaluations == budget:
            break
    if evaluations != budget:
        raise RuntimeError("A grade candidata não cobriu o orçamento do BFGS.")
    snapshot()
    return snapshots
