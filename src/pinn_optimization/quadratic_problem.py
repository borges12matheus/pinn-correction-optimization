"""Forma quadrática do EXP-03, com blocos QR normalizados do EXP-02."""

from dataclasses import dataclass

import numpy as np

OBJECTIVES = ("E_fine", "E_cont", "E_DNS")
ATOL, RTOL = 1e-10, 1e-8


@dataclass
class QuadraticProblem:
    blocks: np.ndarray
    scales: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        self.blocks = np.asarray(self.blocks, dtype=np.float64)
        self.scales = np.asarray(self.scales, dtype=np.float64)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        if (self.weights.shape != self.scales.shape or len(self.blocks) != len(self.weights)
                or not np.isfinite(self.weights).all() or (self.weights < 0).any()
                or not np.isclose(self.weights.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("Os pesos dos objetivos devem ser não negativos e somar 1.")
        self.dimension = self.blocks.shape[-1] - 1
        system = (np.sqrt(self.weights)[:, None, None] * self.blocks).reshape(-1, self.dimension + 1)
        matrix, residual = system[:, :-1], system[:, -1]
        self.q = matrix.T @ matrix
        self.b = 2 * (matrix.T @ residual)
        self.c = float(residual @ residual)

    def objective(self, point):
        return float(point @ self.q @ point + self.b @ point + self.c)

    def gradient(self, point):
        return 2 * (self.q @ point) + self.b

    def hessian(self):
        return 2 * self.q

    def individual_errors(self, point):
        return np.sum((self.blocks[:, :, :-1] @ point + self.blocks[:, :, -1]) ** 2, axis=1)

    def kkt(self, point):
        return float(np.linalg.norm(point - np.clip(point - self.gradient(point), 0, 1), ord=np.inf))

    def diagnostics(self):
        eigenvalues = np.linalg.eigvalsh(self.q)
        rank = int(np.linalg.matrix_rank(self.q, hermitian=True))
        return {
            "rank": rank,
            "condition": float(eigenvalues[-1] / eigenvalues[0]) if rank == self.dimension else None,
            "eigenvalues": eigenvalues.tolist(),
        }
