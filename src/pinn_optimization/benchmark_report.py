"""Tabelas, curvas de convergência e validação física do EXP-03."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark import THETA_COLUMNS
from .exp03_data import DNS_TEST_X, KNOTS, SpatialData
from .global_uniform import nondominated_mask
from .quadratic_problem import OBJECTIVES

GAP_FLOOR = 1e-15


def summary(frame, groups):
    result = frame.groupby(groups, sort=False).agg(
        runs=("F_best", "size"),
        F_min=("F_best", "min"),
        F_mean=("F_best", "mean"),
        F_median=("F_best", "median"),
        F_std=("F_best", "std"),
        gap_mean=("gap", "mean"),
        gap_median=("gap", "median"),
        success_rate=("success", "mean"),
        iterations_median=("n_iter", "median"),
        eval_f_median=("n_eval_f", "median"),
        eval_grad_median=("n_eval_grad", "median"),
        time_s_median=("elapsed_s", "median"),
        kkt_median=("KKT", "median"),
        evals_to_target_median=("evals_to_target", "median"),
    )
    result["success_pct"] = 100 * result.pop("success_rate")
    return result


def convergence_grid(trace, runs, coordinate):
    complete = trace[trace["complete_iteration"]] if coordinate == "iteration" else trace
    start = 0 if coordinate == "iteration" else 1
    end = runs["n_iter"].max() if coordinate == "iteration" else runs["n_eval_f"].max()
    grid = np.arange(start, end + 1)
    values = []
    denominators = []
    for _, series in complete.groupby("run_id", sort=False):
        indices = series[coordinate].to_numpy()
        j = np.searchsorted(indices, grid, side="right") - 1
        objectives = series["best_f"].to_numpy()
        values.append(np.where(j >= 0, objectives[j], np.nan))
    # Contagem de execuções que efetivamente consumiram a coordenada do eixo.
    column = "n_iter" if coordinate == "iteration" else "n_eval_f"
    denominators = np.sum(runs[column].to_numpy()[:, None] >= grid, axis=0)
    return grid, np.nanquantile(values, [.25, .5, .75], axis=0), denominators


def convergence(out, figures, runs, config):
    histories = pd.read_csv(out / "histories.csv.gz")
    improvements = pd.read_csv(out / "improvements.csv.gz")
    trace_sources = (("iteration", histories), ("n_eval_f", improvements))
    curve_rows = []
    for scenario, group in runs.groupby("scenario", sort=False):
        reference = group["F_ref"].iloc[0]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for column, (coordinate, trace) in enumerate(trace_sources):
            for method, trials in group.groupby("method", sort=False):
                grid, (q1, median, q3), active = convergence_grid(
                    trace[trace["run_id"].isin(trials["run_id"])], trials, coordinate,
                )
                for x, lo, mid, hi, n_active in zip(grid, q1, median, q3, active):
                    curve_rows.append((scenario, method, coordinate, x, lo, mid, hi, n_active, len(trials)))

                for row, logarithmic in enumerate((False, True)):
                    ax = axes[row, column]
                    def y(values):
                        return np.maximum(values - reference, GAP_FLOOR) if logarithmic else values

                    line, = ax.plot(grid, y(median), label=method)
                    ax.fill_between(grid, y(q1), y(q3), alpha=.14, color=line.get_color())
                    ax.set_xscale("symlog", linthresh=10)
                    ax.grid(alpha=.2)
            label = "Iterações completas" if column == 0 else "Avaliações de F"
            axes[0, column].set(xlabel=label, ylabel="Melhor F acumulado")
            axes[0, column].axhline(reference, color=".35", linestyle="--", linewidth=1, label="Referência")
            axes[1, column].set(xlabel=label, ylabel="Gap para a referência", yscale="log")
            axes[1, column].axhline(config["success_gap"], color=".35", linestyle="--", linewidth=1)
        axes[0, 0].legend(ncols=2)
        fig.suptitle(f"{scenario} · Mediana e intervalo interquartil")
        fig.savefig(figures / f"convergence_{scenario}.png", dpi=150)
        plt.close(fig)
    pd.DataFrame(curve_rows, columns=[
        "scenario", "method", "axis", "count", "q1_F", "median_F", "q3_F", "runs_reaching_count", "runs_total",
    ]).to_csv(out / "convergence.csv.gz", index=False)


def physical(out, figures, data, problems, refs, runs):
    representatives = (
        runs.sort_values(["F_best", "method", "seed"]).groupby(["scenario", "method"], sort=False).head(1)
    )
    heldout = data.dns_lines(DNS_TEST_X)
    rows = []
    for scenario, problem in problems.items():
        ref = refs.loc[scenario]
        selected = representatives[representatives["scenario"].eq(scenario)]
        spatial = selected.iloc[0][THETA_COLUMNS].to_numpy(dtype=float)
        uniform = np.full(len(KNOTS), ref["lambda_uniform"])
        models = {
            "Coarse": (np.zeros(len(KNOTS)), None),
            "PINN integral": (np.ones(len(KNOTS)), None),
            "Uniforme": (uniform, None),
            "Espacial": (spatial, selected.iloc[0]["run_id"]),
            **{
                row["method"]: (row[THETA_COLUMNS].to_numpy(dtype=float), row["run_id"])
                for _, row in selected.iterrows()
            },
        }
        for name, (point, run_id) in models.items():
            normalized = problem.individual_errors(point)
            tests = []
            for station in DNS_TEST_X:
                lines = [line for line in heldout if line.station == station]
                if len(lines) != 2:
                    raise ValueError(f"Suporte vetorial DNS insuficiente em x/h={station:g}.")
                tests.append(sum(line.mse(point) for line in lines))
            rows.append({
                "scenario": scenario, "model": name, "run_id": run_id,
                **dict(zip(THETA_COLUMNS, point)),
                "F": problem.objective(point),
                **dict(zip(OBJECTIVES, normalized * data.scales)),
                **dict(zip([f"{name}_norm" for name in OBJECTIVES], normalized)),
                **{f"test_mse_x_{station:g}": mse for station, mse in zip(DNS_TEST_X, tests)},
                "test_mse_mean": np.mean(tests),
                **{f"lambda_test_x_{station:g}": np.interp(station, KNOTS, point) for station in DNS_TEST_X},
            })
        maps(figures, scenario, data, uniform, spatial)

    representatives.to_csv(out / "representatives.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "physical_validation.csv", index=False)


def maps(figures, scenario, data, uniform, spatial):
    div_uniform = data.divergence(data.coarse + (data.basis @ uniform)[:, None] * data.delta)
    div_spatial = data.divergence(data.coarse + (data.basis @ spatial)[:, None] * data.delta)
    mask = data.cont_mask
    x, y = data.xy[mask].T
    gains = (div_uniform[mask]**2 - div_spatial[mask]**2, data.div_pinn[mask]**2 - div_spatial[mask]**2)
    limit = max(np.quantile(np.abs(gains), .99), np.finfo(float).eps)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5.5), layout="constrained")
    for ax, gain, label in zip(axes, gains, ("Uniforme", "PINN integral")):
        image = ax.scatter(x, y, c=gain, s=4, cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.set(title=f"{scenario} · {label} − Espacial", ylabel="y/h")
    axes[-1].set_xlabel("x/h")
    fig.colorbar(image, ax=axes, label=r"$D_{\mathrm{ref}}^2-D_{\mathrm{espacial}}^2$", extend="both")
    fig.savefig(figures / f"continuity_{scenario}.png", dpi=150)
    plt.close(fig)


def pareto(out, figures, data, refs):
    rows = []
    weights = ("w_fine", "w_cont", "w_dns")
    for scenario, row in refs.loc[refs.index.str.startswith("W")].iterrows():
        problem = data.problem(row[list(weights)].to_numpy())
        for family, point in (("uniforme", np.full(len(KNOTS), row["lambda_uniform"])),
                              ("espacial", row[THETA_COLUMNS].to_numpy())):
            rows.append({
                "weight_id": scenario, "family": family, **row[list(weights)].to_dict(),
                **dict(zip(OBJECTIVES, problem.individual_errors(point))),
            })
    comparison = pd.DataFrame(rows)
    comparison["joint_nondominated_3d"] = nondominated_mask(comparison[list(OBJECTIVES)])
    comparison.to_csv(out / "pareto_comparison.csv", index=False)

    # Cobertura com dominância estrita em pelo menos um objetivo e tolerância comum.
    coverage_rows = []
    points = {family: group[list(OBJECTIVES)].round(12).drop_duplicates().to_numpy()
              for family, group in comparison.groupby("family")}
    for source, target in (("espacial", "uniforme"), ("uniforme", "espacial")):
        diff = points[source][:, None, :] - points[target][None, :, :]
        dominated = ((diff <= 1e-10).all(axis=2) & (diff < -1e-10).any(axis=2)).any(axis=0)
        coverage_rows.append({
            "source": source, "target": target, "target_distinct": len(points[target]),
            "target_dominated": int(dominated.sum()), "coverage": float(dominated.mean()),
        })
    pd.DataFrame(coverage_rows).to_csv(out / "pareto_coverage.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (a, b) in zip(axes, ((0, 1), (2, 1), (0, 2))):
        x, y = OBJECTIVES[a], OBJECTIVES[b]
        for family, group in comparison.groupby("family"):
            cloud = ax.scatter(group[x], group[y], s=12, alpha=.3, label=family)
            front = group.loc[group["joint_nondominated_3d"]]
            ax.scatter(front[x], front[y], s=24, facecolors="none", edgecolors=cloud.get_facecolor()[0, :3],
                       alpha=1)
        ax.set(xlabel=f"{x} / escala Coarse", ylabel=f"{y} / escala Coarse")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Projeções dos objetivos · círculos vazados indicam não dominância conjunta em 3D")
    fig.savefig(figures / "pareto_comparison.png", dpi=150)
    plt.close(fig)


def report(root, out, config, problems, refs):
    runs = pd.read_csv(out / "runs.csv")
    sensitivity = pd.read_csv(out / "sensitivity.csv")
    summary(runs, ["scenario", "method"]).to_csv(out / "summary.csv")
    summary(sensitivity, ["method", "config_id"]).to_csv(out / "sensitivity_summary.csv")
    runs.groupby(["scenario", "method", "stop_reason"]).size().rename("runs").to_csv(out / "stop_reasons.csv")
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    convergence(out, figures, runs, config)
    data = SpatialData(root)
    physical(out, figures, data, problems, refs, runs)
    pareto(out, figures, data, refs)
    print("Relatório, validação reservada e Pareto exportados.")
