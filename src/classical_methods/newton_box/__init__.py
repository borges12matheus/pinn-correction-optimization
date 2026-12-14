"""Newton com conjunto ativo para quadráticas definidas positivas na caixa."""

from dataclasses import dataclass

import numpy as np


@dataclass
class NewtonResult:
    iterations: int
    evaluations: int
    systems: int
    solve_failures: int
    stop_reason: str


class NewtonBox:
    """Valida uma Hessiana constante e a reutiliza em vários pontos iniciais."""

    def __init__(self, hessian, epsilon=1e-8, iter_max=500, step_tol=1e-12):
        hessian = np.array(hessian, dtype=float, copy=True)
        if (hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or not hessian.size
                or not np.isfinite(hessian).all() or not np.array_equal(hessian, hessian.T)):
            raise ValueError("A Hessiana deve ser quadrada, finita e simétrica.")
        try:
            np.linalg.cholesky(hessian)
        except np.linalg.LinAlgError as error:
            raise ValueError("A Hessiana deve ser definida positiva.") from error
        if epsilon <= 0 or step_tol <= 0 or iter_max < 1:
            raise ValueError("Tolerâncias e limite de iterações devem ser positivos.")
        self.hessian = hessian
        self.epsilon = epsilon
        self.iter_max = iter_max
        self.step_tol = step_tol

    def solve(self, f, gradf, x0, budget, *, registrar=None, trace=None):
        """Recebe as mesmas funções monitoradas do benchmark escalar."""
        x = np.array(x0, dtype=float, copy=True)
        if x.shape != (len(self.hessian),) or not ((0 <= x) & (x <= 1)).all() or budget < 1:
            raise ValueError("Ponto inicial inviável ou orçamento insuficiente.")
        value = f(*x)
        evaluations = 1
        cycles = systems = failures = 0
        if registrar is not None:
            registrar(cycles, value)
        gradient = gradf(*x)
        active = (x == 0) | (x == 1)
        visited_faces = set()
        while True:
            residual = np.max(np.abs(x - np.clip(x - gradient, 0, 1)))
            if residual <= self.epsilon:
                reason = "tolerancia"
                break
            if evaluations == budget:
                reason = "orcamento"
                break
            face = tuple(active)
            if face in visited_faces:
                reason = "ciclo_sem_deslocamento"
                break
            if cycles == self.iter_max:
                reason = "iteracoes"
                break
            visited_faces.add(face)
            cycles += 1

            free = ~active
            direction = np.zeros_like(x)
            if free.any():
                try:
                    direction[free] = np.linalg.solve(self.hessian[np.ix_(free, free)], -gradient[free])
                except np.linalg.LinAlgError:
                    failures += 1
                    reason = "falha_sistema_linear"
                    break
                systems += 1

            if np.max(np.abs(direction)) <= self.step_tol:
                violations = np.where(active, np.where(x == 0, -gradient, gradient), 0)
                index = int(np.argmax(violations))
                if violations[index] <= 0:
                    reason = "estagnacao"
                    break
                active[index] = False
                if trace is not None:
                    trace(cycles, "liberacao", None, [index], evaluations, x)
                continue

            positive, negative = direction > 0, direction < 0
            hit = np.full_like(x, np.inf)
            hit[positive] = (1 - x[positive]) / direction[positive]
            hit[negative] = -x[negative] / direction[negative]
            alpha = min(1., hit.min())
            trial = x + alpha * direction
            if ((trial < -self.step_tol) | (trial > 1 + self.step_tol)).any():
                reason = "passo_inviavel"
                break
            near_hit = np.abs(hit - alpha) <= self.step_tol
            blocked = near_hit & ((positive & (trial >= 1 - self.step_tol))
                                  | (negative & (trial <= self.step_tol)))
            trial[blocked] = positive[blocked]
            trial = np.clip(trial, 0, 1)
            active |= blocked
            moved = not np.array_equal(trial, x)
            if moved:
                x = trial
                value = f(*x)
                evaluations += 1
                gradient = gradf(*x)
                visited_faces.clear()
                if registrar is not None:
                    registrar(cycles, value)
            if trace is not None:
                trace(cycles, "passo" if moved else "bloqueio", alpha,
                      np.flatnonzero(blocked).tolist(), evaluations, x)

        return NewtonResult(cycles, evaluations, systems, failures, reason)
