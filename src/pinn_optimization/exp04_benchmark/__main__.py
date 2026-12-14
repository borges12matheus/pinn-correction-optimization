"""CLI do EXP-04, execute da raiz do projeto."""

import argparse
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.heuristic_methods.nsga2 import nondominated_indices, nsga2

from ..benchmark import cpu_model, file_hash, git_info, source_hashes, write_json
from ..exp03_data import DNS_CALIBRATION_X, DNS_TEST_X, KNOTS, SpatialData
from ..quadratic_problem import OBJECTIVES
from .multiobjective import (THETA, WEIGHTS, bfgs_snapshots, certified_weights, errors, simplex,
                             validate_reduction)
from .pareto_metrics import comparisons, distinct_indices, farthest_indices, hypervolume, quality

NORMALIZED = [name + "_norm" for name in OBJECTIVES]
FIXED_SEED = -1


def provenance(root):
    files = [*root.glob("src/pinn_optimization/exp04_benchmark/*.py"),
             *root.glob("src/heuristic_methods/nsga2/*.py"),
             *root.glob("results/exp03/*.npz"), root / "results/exp03/reference.csv",
             root / "results/exp03/pareto_comparison.csv", root / "results/exp03/metadata.json"]
    return {**source_hashes(root), **{str(path.relative_to(root)): file_hash(path) for path in sorted(files)}}


def frame(method, seed, evaluations, origin, points, values, scales, weights=None):
    count = len(points)
    if weights is None:
        weights = np.full((count, 3), np.nan)
    return pd.DataFrame({
        "method": method, "seed": seed, "evaluations": evaluations, "origin": origin, "rank": 0,
        **dict(zip(THETA, points.T)), **dict(zip(NORMALIZED, values.T)),
        **dict(zip(OBJECTIVES, (values * scales).T)), **dict(zip(WEIGHTS, weights.T)),
    })


def certified(method, weights, blocks, scales, config):
    parts, costs = [], []
    for start in range(0, len(weights), 5151):
        segment = weights[start:start + 5151]
        ids, points, values, kkt, cost = certified_weights(segment, blocks, config["kkt_tol"])
        part = frame(method, FIXED_SEED, 0, "certified", points, values, scales, segment[ids])
        parts.append(part.assign(weight_id=ids + start, kkt=kkt, positive=(segment[ids] > 0).all(axis=1),
                                 anchor=(segment[ids] == 1).any(axis=1)))
        costs.append(cost)
    result = pd.concat(parts, ignore_index=True)
    result["evaluations"] = len(result)
    cost = {key: sum(part[key] for part in costs) for key in costs[0]}
    cost["working_bytes"] = max(part["working_bytes"] for part in costs)
    return result, {"method": method, "seed": FIXED_SEED, **cost}


def verified_history(root, baseline, scenarios, blocks):
    history = pd.read_csv(root / "results/exp03/reference.csv")
    scenarios = scenarios.set_index("weight_id")
    np.testing.assert_allclose(scenarios.groupby(level=0)["scalar"].min().to_numpy(),
                               history.loc[:2, "F_ref"], atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose(history.loc[:1, "F_ref"], [.358609, .529307], atol=5e-7, rtol=0)
    ws_history = history[history["scenario"].str.startswith("W")]
    ws_values = errors(ws_history[[f"theta_{i}" for i in range(len(KNOTS))]].to_numpy(), blocks)
    np.testing.assert_allclose(ws_values, pd.read_csv(root / "results/exp03/pareto_comparison.csv")
                               .query("family == 'espacial'")[list(OBJECTIVES)], atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose(baseline.groupby("weight_id")["scalar"].min(), ws_history["F_ref"],
                               atol=1e-11, rtol=1e-9)


def prepare(root, out, config):
    started = perf_counter()
    data = SpatialData(root)
    with np.load(root / "results/exp03/baseline.npz") as frozen:
        blocks, scales = frozen["blocks"], frozen["scales"]
        np.testing.assert_allclose(blocks, data.blocks, atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(scales, data.scales, atol=1e-14, rtol=1e-12)
        for key, expected in (("knots", KNOTS), ("calibration", DNS_CALIBRATION_X), ("reserved", DNS_TEST_X)):
            np.testing.assert_array_equal(frozen[key], expected)
    discrepancy = validate_reduction(data, blocks, config["equivalence"])
    if (data.fine_mask.sum(), data.cont_mask.sum()) != (49941, 49869):
        raise AssertionError("Os suportes Fine/continuidade divergiram do protocolo.")
    steps = config["ws_steps"]
    scenario_weights = np.array(list(config["scenarios"].values()))
    scenarios, _ = certified("scenarios", scenario_weights, blocks, scales, config)
    scenarios["scenario"] = np.array(list(config["scenarios"]))[scenarios["weight_id"]]
    scenarios["scalar"] = (scenarios[NORMALIZED].to_numpy() * scenarios[WEIGHTS].to_numpy()).sum(axis=1)
    baseline, historical_cost = certified("WS-231", simplex(steps["historical"]), blocks, scales, config)
    baseline["scalar"] = (baseline[NORMALIZED].to_numpy() * baseline[WEIGHTS].to_numpy()).sum(axis=1)
    verified_history(root, baseline, scenarios, blocks)
    print("Base física, S1–S3 e WS-231 reproduzidos.", flush=True)
    dense, reference_cost = certified("WS-REF", simplex(steps["reference"]), blocks, scales, config)
    refined, refined_cost = certified("WS-refinada", simplex(steps["refinement"]), blocks, scales, config)

    def front(rows):
        return rows.iloc[nondominated_indices(rows[NORMALIZED].to_numpy())].copy()

    filters_started = perf_counter()
    weighted_front = front(baseline)
    historical_cost["elapsed_s"] += perf_counter() - filters_started
    filters_started = perf_counter()
    reference = front(dense)
    values = reference[NORMALIZED].to_numpy()
    ideal, nadir = values.min(axis=0), values.max(axis=0)
    span = nadir - ideal
    if not (span > 0).all():
        raise ValueError("A referência precisa ter amplitude positiva nos três objetivos.")
    z = (values - ideal) / span
    distinct = distinct_indices(z, config["dedup_tol"])
    reference = reference.iloc[distinct].copy()
    z = z[distinct]
    reference_cost["elapsed_s"] += perf_counter() - filters_started
    sampled = farthest_indices(z, config["reference_sample_size"])
    reference["sampled"] = False
    reference.iloc[sampled, reference.columns.get_loc("sampled")] = True
    vertex_values = errors(np.array(list(product((0., 1.), repeat=len(KNOTS)))), blocks)
    hv_point = (vertex_values.max(axis=0) - ideal) / span + config["hv_margin"]
    reference_hv = hypervolume(z, hv_point)
    filters_started = perf_counter()
    refined_front = front(refined)
    refined_z = (refined_front[NORMALIZED].to_numpy() - ideal) / span
    refined_z = refined_z[distinct_indices(refined_z, config["dedup_tol"])]
    refined_cost["elapsed_s"] += perf_counter() - filters_started
    stability = dict(points=len(refined_z), hv=hypervolume(refined_z, hv_point),
                     hv_reference=reference_hv, refined_vs_reference=comparisons(refined_z, z),
                     reference_vs_refined=comparisons(z, refined_z))
    for name, rows in (("weighted_sum_candidates", baseline), ("reference_candidates", dense),
                       ("weighted_sum_front", weighted_front), ("reference_front", reference),
                       ("scenario_certificates", scenarios)):
        rows.to_csv(out / f"{name}.csv", index=False)
    pd.DataFrame((historical_cost, reference_cost, refined_cost)).to_csv(out / "reference_cost.csv", index=False)
    np.savez_compressed(out / "baseline.npz", blocks=blocks, scales=scales, ideal=ideal, nadir=nadir,
                        hv_point=hv_point, reference=z, sampled=z[sampled])
    old = json.loads((root / "results/exp03/metadata.json").read_text())
    intensity, scalar = data.historical_uniform
    write_json(out / "metadata.json", dict(
        created_at=datetime.now().astimezone().isoformat(), git_commit=git_info(root, "rev-parse", "HEAD"),
        git_worktree=git_info(root, "status", "--short", "--", "src", "configs", "data", "notebooks"),
        sha256=provenance(root), blocks_sha256=file_hash(out / "baseline.npz"), config=config,
        case=old["case"], mask_size=old["mask_size"], dns_calibration=DNS_CALIBRATION_X,
        dns_reserved=DNS_TEST_X, scales=dict(zip(OBJECTIVES, scales.tolist())),
        reference=dict(ideal=ideal.tolist(), nadir=nadir.tolist(), hv_point=hv_point.tolist(),
                       cardinality=len(z), stability=stability),
        equivalence=dict(max_abs_normalized=discrepancy, **config["equivalence"]),
        historical_exp01=dict(reported_lambda=.92241034, reported_F=.544848,
                              reproduced_lambda=intensity, reproduced_F=scalar),
        environment=dict(python=platform.python_version(), cpu=cpu_model(), logical_cpus=os.cpu_count(),
                         os=platform.platform(),
                         packages={name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow", "matplotlib")},
                         thread_env={key: os.getenv(key) for key in (
                             "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")}),
        preparation_elapsed_s=perf_counter() - started,
    ))
    print("WS-REF e refinamento certificados; escala geométrica congelada.", flush=True)


def run_nsga(out, frozen, config, pilot=False):
    blocks, scales = frozen["blocks"], frozen["scales"]
    seeds = config["pilot_seeds"] if pilot else range(config["runs"])
    checkpoints = [config["pilot_budget"]] if pilot else config["checkpoints"]
    label = "pilot" if pilot else "nsga2"
    all_frames, costs, pilot_quality = [], [], []
    for seed in seeds:
        for state in nsga2(lambda theta: errors(theta, blocks), blocks.shape[-1] - 1,
                           seed, checkpoints=checkpoints, **config["nsga2"]):
            for origin, points, values in (("population", state.front, state.front_values),
                                           ("archive", state.archive, state.archive_values)):
                all_frames.append(frame("NSGA-II", seed, state.evaluations, origin, points, values, scales))
                if pilot:
                    z = (values - frozen["ideal"]) / (frozen["nadir"] - frozen["ideal"])
                    kept = distinct_indices(z, config["dedup_tol"])
                    pilot_quality.append(dict(seed=seed, origin=origin, evaluations=state.evaluations,
                                              **quality(z[kept], frozen["reference"], frozen["sampled"],
                                                        frozen["hv_point"])))
            costs.append(dict(method="NSGA-II", seed=seed, evaluations=state.evaluations, weights=0,
                              gradients=0, elapsed_s=state.elapsed_s, working_bytes=state.working_bytes,
                              faces=0, linear_systems=0, scalar_only_calls=0))
        print(f"{label} · seed {seed}: {state.evaluations} avaliações em {state.elapsed_s:.2f} s.", flush=True)
    pd.concat(all_frames, ignore_index=True).to_parquet(out / f"{label}_fronts.parquet", index=False)
    pd.DataFrame(costs).to_csv(out / f"{label}_cost.csv", index=False)
    if pilot:
        pd.DataFrame(pilot_quality).to_csv(out / "pilot_quality.csv", index=False)
        write_json(out / "pilot_protocol.json", {"config": config, "baseline": file_hash(out / "baseline.npz")})


def run_bfgs(out, frozen, config):
    blocks, scales = frozen["blocks"], frozen["scales"]
    all_costs = []
    for repetition in range(config["bfgs_timing_repetitions"]):
        snapshots = bfgs_snapshots(blocks, config)
        if repetition == 0:
            expected = snapshots
            frames = [frame("WS-BFGS", FIXED_SEED, cost["evaluations"], origin, points, values, scales, weights)
                      for cost, front, archive in snapshots
                      for origin, (points, values, weights) in (("solutions", front), ("archive", archive))]
            pd.concat(frames, ignore_index=True).to_parquet(out / "bfgs_fronts.parquet", index=False)
        else:
            for snapshot, original in zip(snapshots, expected):
                for origin, previous_origin in zip(snapshot[1:], original[1:]):
                    for current, previous in zip(origin, previous_origin):
                        np.testing.assert_array_equal(current, previous)
        all_costs.extend(dict(method="WS-BFGS", seed=FIXED_SEED, repetition=repetition, faces=0,
                              linear_systems=0, scalar_only_calls=0, **cost) for cost, _, _ in snapshots)
    pd.DataFrame(all_costs).to_csv(out / "bfgs_cost.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "pilot", "main", "report", "all"), default="all")
    parser.add_argument("--config", type=Path, default=Path("configs/exp04.json"))
    parser.add_argument("--out", type=Path, default=Path("results/exp04"))
    args = parser.parse_args()
    root, out, stage = Path.cwd(), args.out, args.stage
    config = json.loads(args.config.read_text())
    out.mkdir(parents=True, exist_ok=True)
    if stage in ("baseline", "all"):
        prepare(root, out, config)
    if stage == "baseline":
        return
    metadata = json.loads((out / "metadata.json").read_text())
    if (metadata["config"] != config or metadata["sha256"] != provenance(root)
            or metadata["blocks_sha256"] != file_hash(out / "baseline.npz")):
        raise ValueError("Configuração, fontes ou blocos alterados. Reexecute baseline.")
    with np.load(out / "baseline.npz") as loaded:
        frozen = dict(loaded)
    if stage in ("pilot", "all"):
        run_nsga(out, frozen, config, pilot=True)
    if stage in ("main", "all"):
        pilot = json.loads((out / "pilot_protocol.json").read_text())
        if pilot != {"config": config, "baseline": metadata["blocks_sha256"]}:
            raise ValueError("Reexecute o piloto com a configuração congelada.")
        run_bfgs(out, frozen, config)
        run_nsga(out, frozen, config)
    if stage in ("report", "all"):
        from .report import report
        report(root, out, frozen, config)


if __name__ == "__main__":
    main()
