"""Extensão do EXP-03 com Newton. Execute o módulo na raiz do projeto."""

import argparse
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.classical_methods.newton_box import NewtonBox

from ..benchmark import THETA_COLUMNS, cpu_model, file_hash, git_info, source_hashes, start_points, write_json
from ..benchmark_report import summary
from ..benchmark_solvers import Monitor, optimize
from ..exp03_data import DNS_PATH, FIELDS_PATH
from ..quadratic_problem import QuadraticProblem
from ..reference_active_set import active_set_reference, uniform_reference
from .physical import audit_physical, export_tables


def experiment(root, out, options):
    original = root / options["original_results"]
    config = json.loads((root / options["original_config"]).read_text())
    frozen = json.loads((original / "metadata.json").read_text())
    if config != frozen["config"]:
        raise ValueError("Configuração original difere da execução registrada.")
    for source in (FIELDS_PATH, DNS_PATH):
        if file_hash(root / source) != frozen["sha256"][str(source)]:
            raise ValueError(f"Entrada difere do EXP-03 original: {source}")
    out.mkdir(parents=True, exist_ok=True)
    historical = pd.read_csv(original / "runs.csv")
    historical_ref = pd.read_csv(original / "reference.csv", float_precision="round_trip").set_index("scenario")
    start_table = pd.read_csv(original / "initial_points.csv", float_precision="round_trip").set_index("seed")
    starts = start_points(config)
    np.testing.assert_array_equal(start_table[THETA_COLUMNS], np.array(list(starts.values())))

    problems, models = {}, {}
    diagnostic = []
    with np.load(original / "baseline.npz") as baseline:
        for scenario, weights in config["scenarios"].items():
            problem = problems[scenario] = QuadraticProblem(baseline["blocks"], baseline["scales"], weights)
            reference_point, value, kkt = active_set_reference(problem, config["kkt_tol"])
            uniform, uniform_f = uniform_reference(problem)
            ref = historical_ref.loc[scenario]
            np.testing.assert_allclose([value, uniform, uniform_f], ref[["F_ref", "lambda_uniform", "F_uniform"]].to_numpy(float),
                                       atol=1e-12, rtol=1e-10)
            started = perf_counter()
            hessian = problem.hessian()
            model = NewtonBox(hessian, **options["newton"])
            prep_s = perf_counter() - started
            eig = np.linalg.eigvalsh(problem.q)
            condition = np.linalg.cond(hessian, p=2)
            np.testing.assert_allclose([eig[0], eig[-1], condition],
                                       ref[["eig_0", "eig_4", "condition"]].to_numpy(float), rtol=1e-12)
            models[scenario] = model, value
            diagnostic.append(dict(scenario=scenario, rank=np.linalg.matrix_rank(problem.q), eig_min_Q=eig[0],
                                   eig_max_Q=eig[-1], condition_Q=eig[-1]/eig[0], condition_H=condition,
                                   hessian_builds=1, preparation_s=prep_s, reference_kkt=kkt,
                                   f_uniform=uniform_f, lambda_uniform=uniform,
                                   **dict(zip(THETA_COLUMNS, reference_point))))
    pd.DataFrame(diagnostic).to_csv(out / "curvature.csv", index=False)

    traces, histories, improvements = [], [], []
    budget, target = config["budget"], config["success_gap"]
    pilot, results, repeated = [], [], []
    for stage, seeds, rows in (("pilot", [options["pilot_seed"]], pilot),
                               ("main", range(config["runs"]), results)):
        for scenario, problem in problems.items():
            solver, reference = models[scenario]
            for seed in seeds:
                start = starts[seed]
                run_id = f"{stage}-{scenario}-Newton-base-{seed:02d}"

                def trace(cycle, action, alpha, indices, evaluations, point):
                    traces.append(dict(run_id=run_id, cycle=cycle, action=action, alpha=alpha,
                                       indices=";".join(str(index) for index in indices),
                                       evaluations=evaluations, **dict(zip(THETA_COLUMNS, point))))

                def run_newton():
                    monitor = Monitor(problem, budget)
                    monitor.started = perf_counter()
                    state = solver.solve(monitor.objective, monitor.gradient, start, budget,
                                         registrar=monitor.iteration, trace=trace)
                    return monitor, state, perf_counter() - monitor.started

                if stage == "main" and seed % 2:
                    repeated.append(repeat_bfgs(problem, scenario, seed, start, reference, config))
                monitor, state, elapsed = run_newton()
                if stage == "main" and not seed % 2:
                    repeated.append(repeat_bfgs(problem, scenario, seed, start, reference, config))

                row = result_row(run_id, scenario, seed, start, monitor.point, monitor.best, reference,
                                 problem, successes_at(monitor.improvements, reference, target),
                                 n_iter=state.iterations, n_eval_f=monitor.evaluations,
                                 n_eval_grad=monitor.gradients, elapsed_s=elapsed, stop_reason=state.stop_reason)
                rows.append(dict(**row, n_systems=state.systems, solve_failures=state.solve_failures,
                                 hessian_builds=0))
                histories.extend((run_id, *entry) for entry in monitor.history)
                improvements.extend((run_id, *entry) for entry in monitor.improvements)
                steps = sum(event["action"] == "passo" for event in traces if event["run_id"] == run_id)
                if not (state.evaluations == monitor.evaluations == steps + 1 == monitor.gradients):
                    raise AssertionError(f"Contadores inconsistentes: {run_id}")
        pd.DataFrame(rows).to_csv(out / f"{stage}.csv", index=False)
        audit_rows(pd.DataFrame(rows), options, config, stage)

    pd.DataFrame(traces).to_csv(out / "newton_steps.csv", index=False)
    pd.DataFrame(histories, columns=("run_id", "iteration", "n_eval_f", "best_f", "current_f", "elapsed_s",
                                     "feasible", "complete_iteration")).to_csv(out / "histories.csv", index=False)
    pd.DataFrame(improvements, columns=("run_id", "n_eval_f", "best_f")).to_csv(out / "improvements.csv", index=False)
    bfgs = pd.DataFrame(repeated)
    original_bfgs = historical.query("method == 'BFGS'").merge(bfgs, on=["scenario", "seed"], suffixes=("_original", "_repeat"))
    if len(original_bfgs) != 90 or len(bfgs) != 90:
        raise AssertionError("Pareamento do BFGS incompleto.")
    for column in ("n_eval_f", "n_eval_grad", "evals_to_target", "success"):
        bfgs[column + "_matches_original"] = (bfgs.set_index(["scenario", "seed"])[column]
            == original_bfgs.set_index(["scenario", "seed"])[column + "_original"]).to_numpy()
    bfgs.to_csv(out / "bfgs_timing.csv", index=False)
    # Ler os resultados como o relatório original para conservar a regra de seleção.
    new = pd.read_csv(out / "main.csv")
    combined = pd.concat([historical, new], ignore_index=True)
    if len(combined) != 540 or combined.duplicated(["scenario", "method", "seed"]).any():
        raise AssertionError("As 540 execuções principais devem ser distintas.")
    combined.to_csv(out / "runs_combined.csv", index=False)
    stats = summary(combined, ["scenario", "method"]).reset_index()
    timing = bfgs.groupby("scenario").elapsed_s.median()
    stats["time_source"] = np.where(stats.method.eq("Newton"), "paired", "original")
    selected = stats.method.eq("BFGS")
    stats.loc[selected, "time_source"] = "paired"
    stats.loc[selected, "time_s_median"] = stats.loc[selected, "scenario"].map(timing)
    stats["systems_median"] = stats["scenario"].map(new.groupby("scenario").n_systems.median()).where(stats.method.eq("Newton"))
    stats.to_csv(out / "summary.csv", index=False)
    physical = audit_physical(root, out, original, historical, combined, problems)
    export_tables(out, stats, physical)

    additions = [*root.glob("src/pinn_optimization/exp03_newton/*.py"),
                 *root.glob("src/classical_methods/newton_box/*.py"), root / "tests/test_newton_box.py",
                 root / options["original_config"], *original.glob("*.npz"),
                 *(original / name for name in ("metadata.json", "initial_points.csv", "runs.csv",
                                                 "reference.csv", "physical_validation.csv", "representatives.csv")),
                 root / "results/exp04/physical_validation.csv", root / "results/exp04/weighted_sum_front.csv",
                 root / "src/pinn_optimization/exp04_benchmark/multiobjective.py"]
    write_json(out / "metadata.json", {
        "created_at": datetime.now().astimezone().isoformat(),
        "git_commit": git_info(root, "rev-parse", "HEAD"),
        "git_worktree": git_info(root, "status", "--short", "--", "src", "configs", "tests"),
        "sha256": {**source_hashes(root), **{str(path.relative_to(root)): file_hash(path) for path in sorted(additions)}},
        "environment": {"python": platform.python_version(), "os": platform.platform(), "cpu": cpu_model(),
                        "threads": {name: os.getenv(name) for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
                        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow", "matplotlib")}},
        "config": options, "original_resolved_config": config,
        "dns_calibration": frozen["dns_calibration"], "dns_reserved": frozen["dns_reserved"],
        "timing": "Newton e BFGS pareados com ordem alternada; montagem e teste da Hessiana fora do cronômetro por execução.",
    })
    print("3 pilotos, 90 execuções de Newton e 90 medições pareadas de BFGS. Total principal: 540.", flush=True)


def successes_at(improvements, reference, target):
    return next((number for number, value in improvements if value - reference <= target), None)


def repeat_bfgs(problem, scenario, seed, start, reference, config):
    result = optimize(problem, "BFGS", config["methods"]["BFGS"], config["budget"], start, seed)
    row = result_row(f"timing-{scenario}-BFGS-{seed:02d}", scenario, seed, start, result.theta,
                     result.f_best, reference, problem,
                     successes_at(result.improvements, reference, config["success_gap"]), n_iter=result.n_iter,
                     n_eval_f=result.n_eval_f, n_eval_grad=result.n_eval_grad, elapsed_s=result.elapsed_s,
                     stop_reason=result.stop_reason)
    return dict(row, method="BFGS")


def result_row(run_id, scenario, seed, start, point, value, reference, problem, first_target, **cost):
    return dict(run_id=run_id, method="Newton", scenario=scenario, seed=seed, config_id="base",
                **{f"initial_{key}": number for key, number in zip(THETA_COLUMNS, start)},
                **dict(zip(THETA_COLUMNS, point)), F_best=value, F_ref=reference, gap=value-reference,
                KKT=problem.kkt(point), success=first_target is not None, evals_to_target=first_target, **cost)


def audit_rows(rows, options, config, stage):
    tolerances = options["audit"]
    expected = 3 if stage == "pilot" else 3 * config["runs"]
    points = rows[THETA_COLUMNS].to_numpy()
    valid = ((points >= -tolerances["box_tol"]) & (points <= 1 + tolerances["box_tol"])).all()
    valid &= rows.KKT.le(options["newton"]["epsilon"]).all()
    valid &= rows.gap.abs().le(tolerances["reference_gap_tol"]).all()
    valid &= rows.gap.ge(-tolerances["negative_gap_tol"]).all()
    valid &= rows.stop_reason.eq("tolerancia").all() and rows.solve_failures.eq(0).all()
    valid &= rows.n_eval_f.le(config["budget"]).all() and rows.success.all()
    if len(rows) != expected or rows.duplicated(["scenario", "seed"]).any() or not valid:
        raise AssertionError(f"Auditoria de Newton incompleta: {stage}. Os resultados foram preservados para revisão.")
    print(f"{stage}: {expected} execuções de Newton auditadas.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/exp03_newton.json"))
    parser.add_argument("--out", type=Path, default=Path("results/exp03_newton"))
    args = parser.parse_args()
    experiment(Path.cwd(), args.out, json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
