"""Instrumentação comum e chamada dos métodos de src/."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.classical_methods.metrica_variavel import metrica_variavel
from src.classical_methods.powell import powell
from src.heuristic_methods.colonia_vagalumes import colonia_vagalumes
from src.heuristic_methods.geneticos import genetico_min
from src.heuristic_methods.recozimento_simulado import recozimento_simulado

CLASSICAL = ("Powell", "BFGS")


class BudgetReached(Exception):
    pass


@dataclass
class OptimizationResult:
    theta: np.ndarray
    f_best: float
    n_iter: int
    n_eval_f: int
    n_eval_grad: int
    elapsed_s: float
    history: list
    improvements: list
    stop_reason: str


class Monitor:
    def __init__(self, problem, budget):
        self.problem = problem
        self.budget = budget
        self.evaluations = self.gradients = 0
        self.best = np.inf
        self.point = None
        self.history = []
        self.improvements = []

    def objective(self, *coordinates):
        if self.evaluations >= self.budget:
            raise BudgetReached
        point = np.asarray(coordinates, dtype=float)
        if not (np.isfinite(point) & (0 <= point) & (point <= 1)).all():
            raise ValueError("Avaliação fora da caixa unitária.")
        value = self.problem.objective(point)
        self.evaluations += 1
        if not np.isfinite(value):
            raise ArithmeticError("Objetivo não finito.")
        if value < self.best:
            self.point, self.best = point, value
            self.improvements.append((self.evaluations, value))
        return value

    def gradient(self, *coordinates):
        self.gradients += 1
        return self.problem.gradient(np.asarray(coordinates, dtype=float))

    def iteration(self, iteration, current):
        self.history.append((
            iteration, self.evaluations, self.best, current, perf_counter() - self.started, True, True,
        ))


def optimize(problem, method, config, budget, x0=None, seed=None):
    monitor = Monitor(problem, budget)
    params = dict(config)
    if budget < params.get("N", 1):
        raise ValueError("O orçamento precisa cobrir a inicialização.")
    if method in (*CLASSICAL, "SA"):
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (problem.dimension,) or not ((0 <= x0) & (x0 <= 1)).all():
            raise ValueError("O ponto inicial deve pertencer à caixa unitária.")
    if method == "Powell":
        search = {"n": params.pop("line_iterations"), "tol": params.pop("line_tol")}

    bounds = (0., 1.)
    monitor.started = perf_counter()
    try:
        if method == "Powell":
            result = powell(monitor.objective, x0, limites=bounds, parametros_busca=search,
                            registrar=monitor.iteration, verbose=False, **params)
        elif method == "BFGS":
            result = metrica_variavel(monitor.objective, monitor.gradient, x0, limites=bounds,
                                      registrar=monitor.iteration, verbose=False, **params)
        elif method == "AG":
            result = genetico_min(monitor.objective, L=None, Gmax=budget, Lm=bounds,
                                  seed=seed, dim_real=problem.dimension,
                                  registrar=monitor.iteration, verbose=False, **params)
        elif method == "SA":
            result = recozimento_simulado(monitor.objective, Gmax=budget, Lm=bounds, x0=x0,
                                          seed=seed, dim=problem.dimension,
                                          registrar=monitor.iteration, verbose=False, **params)
        elif method == "FA":
            result = colonia_vagalumes(monitor.objective, Gmax=budget, Lm=bounds,
                                       seed=seed, dim=problem.dimension, registrar=monitor.iteration, **params)
        else:
            raise ValueError(f"Método desconhecido: {method}")
        if result[2] != monitor.evaluations:
            raise AssertionError(f"Contador interno divergente em {method}.")
        if method in CLASSICAL:
            reason = "iteracoes" if monitor.history[-1][0] == params["iter_max"] else "tolerancia"
        elif method == "SA":
            reason = "temperatura_minima"
        else:
            reason = "geracoes"
    except BudgetReached:
        reason = "orcamento"
    except ArithmeticError as error:
        if monitor.point is None:
            raise
        reason = f"falha_numerica: {error}"
    elapsed = perf_counter() - monitor.started
    iteration, evaluations, _, current, *_ = monitor.history[-1] if monitor.history else (0, 0, 0, None)
    if evaluations != monitor.evaluations:
        monitor.history.append((iteration + 1, monitor.evaluations, monitor.best, None, elapsed, True, False))
    return OptimizationResult(
        monitor.point, monitor.best, iteration, monitor.evaluations, monitor.gradients,
        elapsed, monitor.history, monitor.improvements, reason,
    )
