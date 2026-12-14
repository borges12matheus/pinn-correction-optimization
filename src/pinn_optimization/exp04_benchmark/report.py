"""Relatório de qualidade, custo e validação física para o EXP-04."""

from itertools import combinations
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..quadratic_problem import OBJECTIVES
from .pareto_metrics import distinct_indices, farthest_indices, hypervolume, quality, weak_coverage
from .physical import physical

NORMALIZED = [name + "_norm" for name in OBJECTIVES]
COST_KEYS = ["method", "seed", "evaluations"]
METRIC_KEYS = ["method", "seed", "evaluations", "origin"]
VARYING = ("NSGA-II", "WS-BFGS")


def describe(values, rng, resamples):
    values = np.asarray(values, dtype=float)
    first, third = np.quantile(values, [.25, .75])
    stats = dict(n=len(values), median=np.median(values), q1=first, q3=third, iqr=third - first,
                 mean=values.mean(), std=np.nan, ci_low=np.nan, ci_high=np.nan)
    if len(values) > 1:
        bootstrap = values[rng.integers(len(values), size=(resamples, len(values)))]
        stats.update(std=values.std(ddof=1), **dict(zip(
            ("ci_low", "ci_high"), np.quantile(np.median(bootstrap, axis=1), [.025, .975]))))
    return stats


def report(root, out, frozen, config):
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    ideal, span = frozen["ideal"], frozen["nadir"] - frozen["ideal"]
    reference, sampled, hv_point = frozen["reference"], frozen["sampled"], frozen["hv_point"]
    final_budget = config["checkpoints"][-1]
    tolerance = config["dedup_tol"]
    names = list(config["scenarios"])
    scenario_weights = np.array(list(config["scenarios"].values()))
    optima = pd.read_csv(out / "scenario_certificates.csv").groupby("scenario")["scalar"].min().reindex(names).to_numpy()
    nsga = pd.read_parquet(out / "nsga2_fronts.parquet")
    bfgs = pd.read_parquet(out / "bfgs_fronts.parquet")
    baselines = pd.concat([pd.read_csv(out / f"{label}_front.csv", float_precision="round_trip")
                           for label in ("weighted_sum", "reference")], ignore_index=True)
    empirical = pd.concat((nsga, bfgs, baselines), ignore_index=True)
    costs = pd.concat([pd.read_csv(out / label) for label in ("reference_cost.csv", "nsga2_cost.csv")],
                      ignore_index=True)
    bfgs_cost = pd.read_csv(out / "bfgs_cost.csv")
    bfgs_median = bfgs_cost.groupby(COST_KEYS, as_index=False).median(numeric_only=True).drop(columns="repetition")
    costs = pd.concat((costs, bfgs_median), ignore_index=True)
    costs.to_csv(out / "cost.csv", index=False)
    finals = empirical[(empirical["evaluations"] == final_budget) | ~empirical["method"].isin(VARYING)]
    groups = finals.groupby(METRIC_KEYS, sort=False)
    sizes = [len(distinct_indices((group[NORMALIZED].to_numpy() - ideal) / span, tolerance)) for _, group in groups]
    common_size = min(sizes)
    comparisons, sensitivity, coverage_sets = [], [], {}
    for key, group in empirical.groupby(METRIC_KEYS, sort=False):
        started = perf_counter()
        independent = key[2] == final_budget or key[0] not in VARYING
        raw = group[NORMALIZED].to_numpy()
        values = (raw - ideal) / span
        keep = distinct_indices(values, tolerance)
        reduced = values[keep]
        gaps = (raw @ scenario_weights.T).min(axis=0) - optima
        if (gaps < -config["kkt_tol"]).any():
            raise ArithmeticError("Um ponto empírico violou o limite escalar certificado.")
        gaps = np.maximum(gaps, 0)
        keys = dict(zip(METRIC_KEYS, key))
        scores = quality(reduced, reference, sampled, hv_point)
        comparisons.append(dict(**keys, size_policy="full", **scores,
                                **dict(zip((f"gap_{name}" for name in names), gaps)),
                                diagnostic_elapsed_s=perf_counter() - started))
        if independent:
            started = perf_counter()
            subset = farthest_indices(reduced, common_size)
            coverage_sets[key] = (reduced, reduced[subset])
            subset_gaps = (raw[keep[subset]] @ scenario_weights.T).min(axis=0) - optima
            comparisons.append(dict(**keys, size_policy="matched", **quality(reduced[subset], reference, sampled, hv_point),
                                    **dict(zip((f"gap_{name}" for name in names), np.maximum(subset_gaps, 0))),
                                    diagnostic_elapsed_s=perf_counter() - started))
            for tol in config["dedup_sensitivity"]:
                alternate = values[distinct_indices(values, tol)]
                sensitivity.append(dict(**keys, tolerance=tol, cardinality=len(alternate),
                                        hv=hypervolume(alternate, hv_point)))
        if key[0] == "NSGA-II" and key[2] == final_budget and key[3] == "archive":
            print(f"Relatório geométrico · seed {key[1]} concluída.", flush=True)
    pd.DataFrame(sensitivity).to_csv(out / "dedup_sensitivity.csv", index=False)
    coverage_table(coverage_sets, out)
    convergence = pd.DataFrame(comparisons).merge(costs, on=COST_KEYS, how="left", validate="many_to_one")
    if convergence["elapsed_s"].isna().any():
        raise ValueError("Checkpoint sem custo correspondente.")
    convergence.to_parquet(out / "convergence.parquet", index=False)
    metrics = convergence[(convergence["evaluations"] == final_budget) | ~convergence["method"].isin(VARYING)].copy()
    metrics.to_csv(out / "metrics_by_run.csv", index=False)
    output_stats(metrics, out, config)
    plot_quality(convergence, finals, metrics, figures)
    physical(root, out, figures, finals, frozen, config)


def coverage_table(sets, out):
    rows = []
    for (a, observed), (b, target) in combinations(sets.items(), 2):
        if a[0] == b[0] and a[1] != b[1]:
            continue
        for index, policy in enumerate(("full", "matched")):
            rows.append(dict(method_a=a[0], seed_a=a[1], origin_a=a[3], method_b=b[0], seed_b=b[1],
                             origin_b=b[3], size_policy=policy, c_a_b=weak_coverage(observed[index], target[index]),
                             c_b_a=weak_coverage(target[index], observed[index])))
    pd.DataFrame(rows).to_csv(out / "pairwise_coverage.csv", index=False)


def output_stats(metrics, out, config):
    rng = np.random.default_rng(config["bootstrap_seed"])
    keys = ["method", "origin", "size_policy"]
    variables = ["hv", "igd_plus", "igd_plus_sampled", "epsilon", "spacing", "coverage_to_ref",
                 "coverage_from_ref", "cardinality", "span_0", "span_1", "span_2", "gap_S1", "gap_S2",
                 "gap_S3", "elapsed_s", "working_bytes"]
    stats, deltas = [], []
    for group_keys, group in metrics.groupby(keys, sort=False):
        for variable in variables:
            options = dict(zip(keys, group_keys), metric=variable)
            stats.append(dict(**options, **describe(group[variable], rng, config["bootstrap_resamples"])))
            if group_keys[0] == "NSGA-II":
                same_size = metrics["size_policy"].eq(group_keys[2])
                fixed = metrics[same_size & metrics["method"].ne("NSGA-II")]
                for _, baseline in fixed.iterrows():
                    deltas.append(dict(**options, baseline=baseline["method"], baseline_origin=baseline["origin"],
                                       baseline_value=baseline[variable], **describe(
                                           group[variable] - baseline[variable], rng, config["bootstrap_resamples"])))
    pd.DataFrame(stats).to_csv(out / "metrics_summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "differences_summary.csv", index=False)


def plot_quality(convergence, finals, metrics, figures):
    display = finals.query("origin == 'certified' or origin == 'solutions' or (origin == 'population' and seed == 0)")
    colors = {"WS-231": "#236a9a", "WS-REF": "#777777", "WS-BFGS": "#d37527", "NSGA-II": "#368351"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    fig3, ax3 = plt.subplots(figsize=(7, 5), subplot_kw={"projection": "3d"}, layout="constrained")
    for method in ("WS-REF", "WS-231", "WS-BFGS", "NSGA-II"):
        group = display[display["method"].eq(method)]
        label = "NSGA-II (seed 0)" if method == "NSGA-II" else method
        for ax, (x, y) in zip(axes, ((0, 1), (0, 2), (1, 2))):
            ax.scatter(group[NORMALIZED[x]], group[NORMALIZED[y]], s=9, color=colors[method], label=label, alpha=.65)
            ax.set(xlabel=OBJECTIVES[x], ylabel=OBJECTIVES[y])
            ax.grid(alpha=.2)
        ax3.scatter(*group[NORMALIZED].to_numpy().T, s=8, color=colors[method], label=label)
    axes[0].legend(fontsize=8)
    ax3.set(xlabel=OBJECTIVES[0], ylabel=OBJECTIVES[1], zlabel=OBJECTIVES[2])
    ax3.legend(fontsize=8)
    fig.savefig(figures / "pareto_2d.pdf")
    fig3.savefig(figures / "pareto_3d.pdf")
    plt.close(fig)
    plt.close(fig3)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for (method, origin), group in convergence.query("size_policy == 'full'").groupby(["method", "origin"]):
        label = f"{method} ({origin})" if method in VARYING else method
        line = "--" if origin == "archive" else "-"
        for row, metric in enumerate(("hv", "igd_plus")):
            median = group.groupby("evaluations")[metric].median()
            for col, coordinate in enumerate(("evaluations", "elapsed_s")):
                ax = axes[row, col]
                if method not in VARYING:
                    if col == 0:
                        # O eixo de avaliações comuns não representa custo de QP.
                        continue
                    ax.scatter(group[coordinate], group[metric], s=22, color=colors[method], label=label)
                elif col == 0:
                    lo, hi = (group.groupby("evaluations")[metric].quantile(q) for q in (.25, .75))
                    ax.plot(median.index, median, line, color=colors[method], label=label)
                    ax.fill_between(median.index, lo, hi, color=colors[method], alpha=.12)
                else:
                    traces = [trace.sort_values(coordinate) for _, trace in group.groupby("seed")]
                    lower = max(trace[coordinate].min() for trace in traces)
                    upper = min(trace[coordinate].max() for trace in traces)
                    timeline = np.geomspace(lower, upper, 120) if upper > lower else np.array([lower])
                    values = [trace[metric].to_numpy()[np.searchsorted(trace[coordinate], timeline, side="right") - 1]
                              for trace in traces]
                    lo, center, hi = np.quantile(values, [.25, .5, .75], axis=0)
                    ax.step(timeline, center, line, where="post", color=colors[method], label=label)
                    ax.fill_between(timeline, lo, hi, step="post", color=colors[method], alpha=.12)
                ax.set(xscale="log", xlabel="Avaliações vetoriais" if col == 0 else "Tempo (s)",
                       ylabel="Hypervolume" if row == 0 else "IGD+")
                ax.grid(alpha=.2)
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.savefig(figures / "convergence.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for ax, metric in zip(axes, ("hv", "igd_plus", "spacing")):
        groups = metrics.query("size_policy == 'full'").groupby(["method", "origin"])
        ax.boxplot([group[metric] for _, group in groups],
                   tick_labels=[f"{method}\n{origin}" for (method, origin), _ in groups])
        ax.tick_params(axis="x", labelrotation=50, labelsize=7)
        ax.set(ylabel=metric)
    fig.savefig(figures / "metrics_boxplots.pdf")
    plt.close(fig)
