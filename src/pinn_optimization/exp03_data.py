"""Operadores congelados no EXP-02 para os campos BFS e a quadratura DNS."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

from .global_uniform import DNS_CALIBRATION_X, evaluate_objectives, minimize_quadratic, quadratic_objective_coefficients
from .quadratic_problem import ATOL, OBJECTIVES, RTOL, QuadraticProblem

FIELDS_PATH = Path("data/exp00/bfs_fields.parquet")
DNS_PATH = Path("data/dns/profiles_comparative.csv")
H = U0 = 1.0
KNOTS = np.array([-3., 0., 4., 10., 19.])
DNS_TEST_X = (4., 10., 19.)
COMPONENTS = ("ux", "uy")


@dataclass
class DNSLine:
    station: float
    component: int
    endpoints: np.ndarray
    weights: np.ndarray
    coarse: np.ndarray
    observed: np.ndarray
    change: np.ndarray
    query: np.ndarray

    def residual_block(self):
        scale = np.sqrt(self.weights)
        return (self.coarse - self.observed) * scale, self.change * scale[:, None]

    def mse(self, theta):
        error = self.coarse - self.observed + self.change @ theta
        return float(self.weights @ error**2)


class SpatialData:
    def __init__(self, root):
        fields = pd.read_parquet(root / FIELDS_PATH)
        self.dns = pd.read_csv(root / DNS_PATH)
        self.xy = fields[["x", "y"]].to_numpy(dtype=float) / H
        self.coarse, self.pinn, self.fine = (
            fields[[f"{component}_{model}" for component in COMPONENTS]].to_numpy(dtype=float) / U0
            for model in ("coarse", "pinn", "fine")
        )
        self.delta = self.pinn - self.coarse
        if (fields.duplicated(["x", "y"]).any() or not np.isfinite(self.xy).all()
                or np.any((self.xy[:, 0] < KNOTS[0]) | (self.xy[:, 0] > KNOTS[-1]))):
            raise ValueError("Malha incompatível com a parametrização axial congelada.")
        self.basis = np.column_stack([
            np.interp(self.xy[:, 0], KNOTS, values) for values in np.eye(len(KNOTS))
        ])
        increments = self.delta[:, :, None] * self.basis[:, None, :]
        self.xs, self.ys = (np.unique(axis) for axis in self.xy.T)
        self.ix = np.searchsorted(self.xs, self.xy[:, 0])
        self.iy = np.searchsorted(self.ys, self.xy[:, 1])
        self.div_coarse = self.divergence(self.coarse)
        self.div_pinn = self.divergence(self.pinn)
        self.div_increments = self.divergence(increments)
        self.cont_mask = (np.isfinite(self.div_coarse) & np.isfinite(self.div_pinn)
                          & np.isfinite(self.div_increments).all(axis=1))
        np.testing.assert_array_equal(self.cont_mask, np.isfinite(fields["div_pinn"]))
        for name, values in (("coarse", self.div_coarse), ("pinn", self.div_pinn)):
            np.testing.assert_allclose(
                values[self.cont_mask], fields.loc[self.cont_mask, f"div_{name}"] * H / U0, atol=1e-11,
            )
        self.fine_mask = (np.isfinite(self.coarse) & np.isfinite(self.pinn) & np.isfinite(self.fine)).all(axis=1)
        if not self.cont_mask.any() or not self.fine_mask.any():
            raise ValueError("Suporte comum vazio.")
        self.triangulation = Delaunay(self.xy)
        self.interpolate = LinearNDInterpolator(self.triangulation, increments)
        self.calibration = self.dns_lines(DNS_CALIBRATION_X)
        self.residuals = self.residual_blocks(increments)
        self.scales = np.array([residual @ residual for residual, _ in self.residuals])
        if not (np.isfinite(self.scales) & (self.scales > 0)).all():
            raise ValueError("As escalas Coarse devem ser positivas e finitas.")
        self.blocks = np.stack([
            np.linalg.qr(np.column_stack((matrix, residual)) / np.sqrt(scale), mode="r")
            for (residual, matrix), scale in zip(self.residuals, self.scales)
        ])

        uniform = evaluate_objectives(fields, self.dns, (0., .5, 1.), u_ref=U0)
        self.exp01_scales = uniform.iloc[0].to_numpy()
        coeffs = quadratic_objective_coefficients(uniform / uniform.iloc[0])
        self.historical_uniform = minimize_quadratic((coeffs["E_cont"] + coeffs["E_DNS"]) / 2)
        self.exp01_uniform = uniform.to_numpy()

    def divergence(self, field):
        grid = np.full((len(self.ys), len(self.xs), *field.shape[1:]), np.nan)
        grid[self.iy, self.ix] = field
        dx = np.gradient(grid[:, :, 0], self.xs, axis=1, edge_order=2)
        dy = np.gradient(grid[:, :, 1], self.ys, axis=0, edge_order=2)
        return (dx + dy)[self.iy, self.ix]

    def dns_lines(self, stations):
        profiles = self.dns[self.dns["x"].isin(stations)]
        if set(profiles["x"]) != set(stations):
            raise ValueError("Estações DNS incompletas.")
        lines = []
        for station, profile in profiles.groupby("x"):
            profile = profile.sort_values("y")
            query = profile[["x", "y"]].to_numpy()
            spacing = np.diff(query[:, 1])
            if not (np.isfinite(spacing) & (spacing > 0)).all():
                raise ValueError(f"Coordenadas DNS inválidas na estação {station:g}.")
            corrections = self.interpolate(query)
            for index, component in enumerate(COMPONENTS):
                coarse = profile[f"{component}_coarse"].to_numpy() / U0
                pinn = profile[f"{component}_pinn"].to_numpy() / U0
                dns = profile[f"{component}_dns"].to_numpy()
                change = corrections[:, index, :]
                np.testing.assert_allclose(change.sum(axis=1), pinn - coarse, atol=1e-11)
                valid = np.isfinite(coarse) & np.isfinite(pinn) & np.isfinite(dns)
                intervals = np.flatnonzero(valid[:-1] & valid[1:])
                if intervals.size == 0:
                    continue
                endpoints = np.r_[intervals, intervals + 1]
                distances = spacing[intervals]
                weights = np.tile(distances / (2 * distances.sum()), 2)
                lines.append(DNSLine(
                    station, index, endpoints, weights, coarse[endpoints], dns[endpoints],
                    change[endpoints], query,
                ))
        return lines

    def residual_blocks(self, increments):
        fine_scale = np.sqrt(self.fine_mask.sum())
        cont_scale = np.sqrt(self.cont_mask.sum())
        dns_blocks = []
        for index in range(len(COMPONENTS)):
            blocks = [line.residual_block() for line in self.calibration if line.component == index]
            if not blocks:
                raise ValueError("Suporte DNS insuficiente em uma componente.")
            scale = np.sqrt(len(blocks))
            dns_blocks.extend((residual / scale, matrix / scale) for residual, matrix in blocks)
        return [
            ((self.coarse - self.fine)[self.fine_mask].ravel() / fine_scale,
             increments[self.fine_mask].reshape(-1, len(KNOTS)) / fine_scale),
            (self.div_coarse[self.cont_mask] / cont_scale, self.div_increments[self.cont_mask] / cont_scale),
            (np.concatenate([r for r, _ in dns_blocks]), np.vstack([a for _, a in dns_blocks])),
        ]

    def problem(self, weights):
        return QuadraticProblem(self.blocks, self.scales, weights)

    def validate(self, scenarios):
        points = np.vstack([
            np.full((3, len(KNOTS)), [[0.], [.5], [1.]]),
            np.random.default_rng(0).random((20, len(KNOTS))),
        ])
        velocity = self.coarse[:, :, None] + self.delta[:, :, None] * (self.basis @ points.T)[:, None, :]
        fine_error = ((velocity[self.fine_mask] - self.fine[self.fine_mask, :, None])**2).sum(axis=1).mean(axis=0)
        cont_error = (self.divergence(velocity)[self.cont_mask]**2).mean(axis=0)
        observed_velocity = LinearNDInterpolator(self.triangulation, velocity)
        dns_errors = {}
        for line in self.calibration:
            predicted = observed_velocity(line.query)[line.endpoints, line.component, :]
            mse = line.weights @ (predicted - line.observed[:, None])**2
            dns_errors.setdefault(line.component, []).append(mse)
        dns_error = sum(np.mean(values, axis=0) for values in dns_errors.values())
        direct = np.column_stack((fine_error, cont_error, dns_error))
        np.testing.assert_allclose(direct[:3], self.exp01_uniform, atol=ATOL, rtol=RTOL)
        raw = np.column_stack([
            np.sum((points @ matrix.T + residual) ** 2, axis=1)
            for residual, matrix in self.residuals
        ])
        np.testing.assert_allclose(raw / self.scales, direct / self.scales, atol=ATOL, rtol=RTOL)

        for weights in scenarios.values():
            problem = self.problem(weights)
            np.testing.assert_allclose(problem.q, problem.q.T, atol=ATOL, rtol=RTOL)
            if np.linalg.eigvalsh(problem.q)[0] < -ATOL:
                raise AssertionError("Q não é semidefinida positiva.")
            np.testing.assert_allclose(problem.objective(points[0]), 1, atol=ATOL, rtol=RTOL)
            qr = np.stack([problem.individual_errors(point) for point in points])
            np.testing.assert_allclose(qr, direct / self.scales, atol=ATOL, rtol=RTOL)
            values = [problem.objective(point) for point in points]
            np.testing.assert_allclose(values, qr @ weights, atol=ATOL, rtol=RTOL)
            increments = 1e-5 * np.eye(problem.dimension)
            for point in points[3:]:
                numerical = np.array([
                    (problem.objective(point + step) - problem.objective(point - step)) / 2e-5
                    for step in increments
                ])
                np.testing.assert_allclose(problem.gradient(point), numerical, atol=ATOL, rtol=RTOL)
