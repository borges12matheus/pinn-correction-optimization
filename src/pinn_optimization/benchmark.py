"""EXP-03. Execute da raiz com python -m pinn_optimization.benchmark."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .benchmark_solvers import CLASSICAL, optimize
from .exp03_data import DNS_CALIBRATION_X, DNS_PATH, DNS_TEST_X, FIELDS_PATH, H, KNOTS, U0, SpatialData
from .quadratic_problem import ATOL, OBJECTIVES, RTOL
from .reference_active_set import active_set_reference, uniform_reference

THETA_COLUMNS = [f"theta_{i}" for i in range(len(KNOTS))]
HIST_COLUMNS = ["run_id", "iteration", "n_eval_f", "best_f", "current_f",
                "elapsed_s", "feasible", "complete_iteration"]
IMPROVEMENT_COLUMNS = ["run_id", "n_eval_f", "best_f"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if sys.version_info >= (3, 11) else hash_stream(source)


def hash_stream(source):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def source_hashes(root):
    sources = [FIELDS_PATH, DNS_PATH, *(Path(f"notebooks/exp0{i}_{name}.ipynb") for i, name in enumerate(
        ("discovery", "global_uniform", "spatial_correction")
    ))]
    sources.extend(path.relative_to(root) for path in sorted((root / "src").glob("*/*.py")))
    sources.extend([Path("pyproject.toml"), Path("uv.lock")])
    return {str(path): file_hash(root / path) for path in sources}


def git_info(root, *args):
    process = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=False)
    return process.stdout.strip() if process.returncode == 0 else None


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def weight_grid():
    return [(i / 20, j / 20, (20 - i - j) / 20) for i in range(21) for j in range(21 - i)]


def reference_row(data, config, scenario, weights):
    problem = data.problem(weights)
    point, optimum, kkt = active_set_reference(problem, config["kkt_tol"])
    intensity, f_uniform = uniform_reference(problem)
    if optimum > f_uniform + ATOL:
        raise AssertionError("Ótimo espacial acima do uniforme.")
    diagnostics = problem.diagnostics()
    return {
        "scenario": scenario,
        **dict(zip(("w_fine", "w_cont", "w_dns"), weights)),
        **dict(zip(THETA_COLUMNS, point)),
        "F_ref": optimum, "KKT": kkt, "lambda_uniform": intensity, "F_uniform": f_uniform,
        "rank": diagnostics["rank"], "condition": diagnostics["condition"],
        **{f"eig_{i}": val for i, val in enumerate(diagnostics["eigenvalues"])},
    }


def freeze(root, out, config):
    started = perf_counter()
    data = SpatialData(root)
    data.validate(config["scenarios"])
    rows = [reference_row(data, config, name, weights) for name, weights in config["scenarios"].items()]
    historical = np.array([(0.366505, 0.358609), (0.544795, 0.529307)])
    np.testing.assert_allclose(
        [[row["F_uniform"], row["F_ref"]] for row in rows if row["scenario"] in ("S1", "S2")],
        historical, atol=1e-6, rtol=0,
    )
    rows += [reference_row(data, config, f"W{i:03d}", weights) for i, weights in enumerate(weight_grid())]
    pd.DataFrame(rows).to_csv(out / "reference.csv", index=False)
    np.savez_compressed(out / "baseline.npz", blocks=data.blocks, scales=data.scales, knots=KNOTS,
                        calibration=DNS_CALIBRATION_X, reserved=DNS_TEST_X)
    current_lambda, current_f = data.historical_uniform
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "git_commit": git_info(root, "rev-parse", "HEAD"),
        "git_worktree": git_info(root, "status", "--short", "--untracked-files=normal", "--", "src", "notebooks", "data", "configs"),
        "sha256": source_hashes(root),
        "case": {"name": "BFS", "Re_H": 5100, "H": H, "U0": U0,
                 "pinn": "pinn_cont_base_20261113_213258", "seed": 42,
                 "provenance": "EXP-00 e protocolo EXP-01; entradas de referência são os campos exportados."},
        "scales": dict(zip(OBJECTIVES, data.scales.tolist())),
        "mask_size": {"fine": int(data.fine_mask.sum()), "continuity": int(data.cont_mask.sum())},
        "dns_calibration": DNS_CALIBRATION_X, "dns_reserved": DNS_TEST_X,
        "equivalence_tolerance": {"atol": ATOL, "rtol": RTOL},
        "historical_exp01": {
            "reported_lambda": .92241034, "reported_F": .544848,
            "current_lambda": current_lambda, "current_F": current_f,
            "scales_current": dict(zip(OBJECTIVES, data.exp01_scales.tolist())),
        },
        "environment": {
            "python": platform.python_version(), "os": platform.platform(),
            "cpu": cpu_model(), "logical_cpus": os.cpu_count(),
            "thread_env": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "packages": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "pyarrow", "matplotlib")},
        },
        "config": config,
        "preparation_elapsed_s": perf_counter() - started,
    }
    write_json(out / "metadata.json", metadata)
    print("Base validada e 234 referências certificadas.")


def load_frozen(root, out, config):
    metadata = json.loads((out / "metadata.json").read_text())
    if metadata["config"] != config or metadata["sha256"] != source_hashes(root):
        raise ValueError("A configuração ou as fontes mudaram. Reexecute a etapa baseline.")
    from .quadratic_problem import QuadraticProblem

    with np.load(out / "baseline.npz") as baseline:
        problems = {
            name: QuadraticProblem(baseline["blocks"], baseline["scales"], weights)
            for name, weights in config["scenarios"].items()
        }
    refs = pd.read_csv(out / "reference.csv").set_index("scenario")
    return problems, refs


def start_points(config):
    return {seed: np.random.default_rng(seed).random(len(KNOTS)) for seed in range(
        max(config["runs"], config["sensitivity_runs"], max(config["pilot_seeds"]) + 1)
    )}


def execution_plan(config, stage, starts):
    if stage == "sensitivity":
        for method, parameters in config["sensitivity"].items():
            base = config["methods"][method]
            variants = {"base": base}
            for param, values in parameters.items():
                variants.update({f"{param}={value:g}": dict(base, **{param: value})
                                 for value in values if value != base[param]})
            for label, options in variants.items():
                for seed in range(config["sensitivity_runs"]):
                    yield "S1", method, seed, label, options, starts[seed]
        for method in CLASSICAL:
            for label, value in (("zero", 0.), ("centro", .5), ("um", 1.)):
                yield "S1", method, 0, label, config["methods"][method], np.full(len(KNOTS), value)
    else:
        seeds = config["pilot_seeds"] if stage == "pilot" else range(config["runs"])
        for scenario in config["scenarios"]:
            for method, options in config["methods"].items():
                for seed in seeds:
                    yield scenario, method, seed, "base", options, starts[seed]


def execute(out, config, stage, problems, refs):
    stem = {"pilot": "pilot", "main": "runs", "sensitivity": "sensitivity"}[stage]
    prefix = "" if stage == "main" else f"{stage}_"
    starts = start_points(config)
    if stage == "pilot":
        pd.DataFrame.from_dict(starts, orient="index", columns=THETA_COLUMNS).rename_axis("seed").to_csv(
            out / "initial_points.csv",
        )
    rows = []
    with ExitStack() as resources:
        writers = []
        for suffix, columns in (("histories", HIST_COLUMNS), ("improvements", IMPROVEMENT_COLUMNS)):
            stream = resources.enter_context(gzip.open(out / f"{prefix}{suffix}.csv.gz", "wt", newline=""))
            writer = csv.writer(stream)
            writer.writerow(columns)
            writers.append(writer)
        for scenario, method, seed, label, options, start in execution_plan(config, stage, starts):
            run_id = f"{stage}-{scenario}-{method}-{label}-{seed:02d}"
            problem, ref = problems[scenario], refs.loc[scenario]
            result = optimize(problem, method, options, config["budget"], start, seed)
            gap = result.f_best - ref["F_ref"]
            if gap < -ATOL or result.n_eval_f > config["budget"]:
                raise AssertionError(f"Resultado incompatível com a referência ou orçamento: {run_id}.")
            target_evals = next((count for count, best in result.improvements
                                 if best - ref["F_ref"] <= config["success_gap"]), None)
            distance = (np.linalg.norm(result.theta - ref[THETA_COLUMNS].to_numpy(dtype=float))
                        if ref["rank"] == problem.dimension else None)
            rows.append({
                "run_id": run_id, "scenario": scenario, "method": method, "seed": seed, "config_id": label,
                **dict(zip(THETA_COLUMNS, result.theta)),
                "F_best": result.f_best, "F_ref": ref["F_ref"], "gap": gap, "KKT": problem.kkt(result.theta),
                "theta_distance": distance, "n_iter": result.n_iter, "n_eval_f": result.n_eval_f,
                "n_eval_grad": result.n_eval_grad, "elapsed_s": result.elapsed_s, "stop_reason": result.stop_reason,
                "success": bool(gap <= config["success_gap"]), "evals_to_target": target_evals,
            })
            for writer, records in zip(writers, (result.history, result.improvements)):
                writer.writerows((run_id, *record) for record in records)
    pd.DataFrame(rows).to_csv(out / f"{stem}.csv", index=False)
    print(f"{stage}: {len(rows)} execuções.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/exp03.json"))
    parser.add_argument("--out", type=Path, default=Path("results/exp03"))
    parser.add_argument("--stage", choices=("baseline", "pilot", "main", "sensitivity", "report", "all"),
                        default="all")
    args = parser.parse_args()
    root = Path.cwd()
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("baseline", "all"):
        freeze(root, args.out, config)
    if args.stage == "baseline":
        return
    problems, refs = load_frozen(root, args.out, config)
    for stage in ("pilot", "main", "sensitivity"):
        if args.stage in (stage, "all"):
            execute(args.out, config, stage, problems, refs)
    if args.stage in ("report", "all"):
        from .benchmark_report import report

        report(root, args.out, config, problems, refs)


if __name__ == "__main__":
    main()
