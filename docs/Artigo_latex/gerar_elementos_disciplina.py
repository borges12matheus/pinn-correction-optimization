"""Audita os resultados arquivados e produz os elementos do artigo da disciplina."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gerar_elementos import ARTICLE, FIGURES, ROOT, SCENARIOS, THETA, decimal, rows, scientific
from pinn_optimization.benchmark import execution_plan, start_points
from pinn_optimization.quadratic_problem import QuadraticProblem

HISTORICAL = ROOT / "results/exp03"
PAIRED = ROOT / "results/exp03_newton"
MULTIOBJ = ROOT / "results/exp04"
METHODS = ("Powell", "BFGS", "Newton", "AG", "SA", "FA")
COLORS = ("#22577a", "#6b4294", "#087a57", "#a14b08", "#96354b", "#886500")
UPSTREAM = {
    "notebooks/exp00_discovery.ipynb",
    "notebooks/exp01_global_uniform.ipynb",
    "src/pinn_optimization/global_uniform.py",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(directory, name):
    return pd.read_csv(directory / name, float_precision="round_trip")


def metadata(directory, config_name):
    data = json.loads((directory / "metadata.json").read_text())
    config = json.loads((ROOT / "configs" / f"{config_name}.json").read_text())
    check(config == data["config"], f"Configuração diferente de {directory.name}.")
    for name, expected in data["sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected and directory == HISTORICAL and name in UPSTREAM:
            print(f"Fonte de etapa anterior com revisão posterior ao EXP-03: {name}")
            continue
        check(actual == expected, f"Arquivo diferente do registro de {directory.name}: {name}")
    return config, data


def final_values(runs, problems, references):
    for scenario, group in runs.groupby("scenario"):
        points = group[THETA].to_numpy()
        check(((points >= 0) & (points <= 1)).all(), f"Ponto final inviável em {scenario}.")
        objectives = [problems[scenario].objective(point) for point in points]
        np.testing.assert_allclose(group.F_best, objectives, rtol=0, atol=1e-14)
        np.testing.assert_allclose(group.F_ref, references.at[scenario, "F_ref"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(runs.F_best - runs.F_ref, runs.gap, rtol=0, atol=1e-15)


def audit_traces(runs, history, improvements, config, problems, starts):
    history = history[history.run_id.isin(runs.run_id)]
    improvements = improvements[improvements.run_id.isin(runs.run_id)]
    complete = history.loc[history.complete_iteration]
    index = runs.set_index("run_id")
    first = complete.groupby("run_id").first().reindex(index.index)
    np.testing.assert_array_equal(first.iteration, 0)
    check(not complete.duplicated(["run_id", "iteration"]).any(), "Iterações duplicadas.")
    check(history.feasible.all(), "Histórico com avaliação inviável.")
    np.testing.assert_array_equal(complete.groupby("run_id").iteration.max().reindex(index.index), index.n_iter)
    np.testing.assert_array_equal(history.groupby("run_id").n_eval_f.max().reindex(index.index), index.n_eval_f)
    np.testing.assert_array_equal(improvements.groupby("run_id").best_f.min().reindex(index.index), index.F_best)
    targets = improvements.loc[improvements.best_f - improvements.run_id.map(index.F_ref) <= config["success_gap"]]
    first_target = targets.groupby("run_id").n_eval_f.min().reindex(index.index)
    np.testing.assert_array_equal(first_target, index.evals_to_target)
    np.testing.assert_array_equal(first_target.notna(), index.success)
    for row in runs[runs.method.isin((*METHODS[:3], "SA"))].itertuples():
        np.testing.assert_allclose(first.at[row.run_id, "current_f"],
                                   problems[row.scenario].objective(starts[row.seed]), rtol=0, atol=1e-14)
    return complete


def audit_runs(config):
    historical = read(HISTORICAL, "runs.csv")
    newton = read(PAIRED, "main.csv")
    paired = read(PAIRED, "bfgs_timing.csv")
    runs = pd.concat([historical, newton], ignore_index=True)
    seeds = set(range(config["runs"]))
    check(set(zip(runs.scenario, runs.method, runs.seed)) ==
          {(s, m, seed) for s in SCENARIOS for m in METHODS for seed in seeds}
          and len(runs) == 540 and runs.run_id.is_unique and runs.config_id.eq("base").all(),
          "A amostra principal precisa conter 30 execuções distintas por grupo.")
    check(len(read(HISTORICAL, "pilot.csv")) == 45 and len(read(PAIRED, "pilot.csv")) == 3,
          "Contagem de pilotos divergente.")
    original_bfgs = historical.query("method == 'BFGS'").set_index(["scenario", "seed"]).sort_index()
    paired_index = paired.set_index(["scenario", "seed"]).sort_index()
    counters = ["n_iter", "n_eval_f", "n_eval_grad", "evals_to_target", "success"]
    pd.testing.assert_frame_equal(original_bfgs[counters], paired_index[counters], check_dtype=False)
    starts = start_points(config)
    initial = read(HISTORICAL, "initial_points.csv").set_index("seed")
    np.testing.assert_array_equal(initial.loc[list(starts), THETA], list(starts.values()))
    for batch in (newton, paired):
        np.testing.assert_array_equal(batch[[f"initial_{name}" for name in THETA]], initial.loc[batch.seed, THETA])
    return runs, paired, starts


def performance(runs, paired):
    performance_rows, final_rows, robustness_rows = [], [], []
    for scenario in SCENARIOS:
        if performance_rows:
            for table in (performance_rows, final_rows, robustness_rows):
                table.append(r"\midrule")
        for method in METHODS:
            group = runs[(runs.scenario == scenario) & (runs.method == method)]
            time = paired.loc[paired.scenario.eq(scenario), "elapsed_s"] if method == "BFGS" else group.elapsed_s
            to_target = group.evals_to_target.dropna()
            performance_rows.append([
                scenario, method, decimal(100 * group.success.mean(), 1), decimal(group.n_eval_f.median(), 1),
                decimal(to_target.median(), 1) if len(to_target) else r"\textemdash",
                decimal(group.n_eval_grad.median(), 1),
                decimal(group.n_systems.median(), 1) if method == "Newton" else r"\textemdash",
                decimal(1e3 * time.median()),
            ])
            final = group.F_best.dropna()
            final_rows.append([
                scenario, method, str(len(final)), decimal(final.min(), 16), decimal(final.mean(), 16),
                scientific(final.std(ddof=1)), decimal(group.n_iter.median(), 1),
            ])
            if method in METHODS[:3]:
                q1, q3 = to_target.quantile([.25, .75])
                evaluations = rf"\([{decimal(q1)}\,;\,{decimal(q3)}]\)"
                robustness_rows.append([
                    scenario, method, scientific(group.gap.abs().max()), evaluations,
                    rf"{int(to_target.min())}--{int(to_target.max())}",
                ])
    rows("desempenho_disciplina", performance_rows)
    rows("estatisticas_disciplina", final_rows)
    rows("robustez_disciplina", robustness_rows)


def sensitivity(config, starts, runs, problems, references):
    sample = read(HISTORICAL, "sensitivity.csv")
    expected = {(scenario, method, seed, label) for scenario, method, seed, label, _, _
                in execution_plan(config, "sensitivity", starts)}
    check(len(sample) == len(expected) == 156 and sample.run_id.is_unique
          and set(zip(sample.scenario, sample.method, sample.seed, sample.config_id)) == expected,
          "Desenho da sensibilidade divergente da configuração.")
    final_values(sample, problems, references)
    np.testing.assert_array_equal(sample.success, sample.gap.le(config["success_gap"]))
    base = runs.query("scenario == 'S1' and seed < 10").set_index(["method", "seed"])
    observed = sample.query("config_id == 'base'").set_index(["method", "seed"])
    cols = ["F_best", "n_iter", "n_eval_f", "evals_to_target"]
    pd.testing.assert_frame_equal(observed[cols], base.loc[observed.index, cols])
    result = []
    for (method, level), group in sample.query("method in ['AG', 'SA', 'FA']").groupby(
        ["method", "config_id"], sort=False
    ):
        if level == "base" and result:
            result.append(r"\midrule")
        label = (level.replace("alfa", r"\(\alpha\)").replace("T0", r"\(T_0\)")
                 .replace("Pm", r"\(P_m\)").replace(".", ",")) if level != "base" else "Base"
        stop = {"orcamento": "Orçamento", "temperatura_minima": "Temperatura"}
        (reason,) = group.stop_reason.unique()
        result.append([
            method, label, str(len(group)), scientific(group.gap.mean()), scientific(group.gap.std(ddof=1)),
            decimal(100 * group.success.mean(), 0), decimal(group.n_eval_f.median(), 0),
            stop[reason],
        ])
    rows("sensibilidade_disciplina", result)


def convergence(runs, complete, reference):
    s1 = runs.query("scenario == 'S1'")
    complete = complete.loc[complete.run_id.isin(s1.run_id)]
    iterations = np.arange(complete.iteration.max() + 1)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.35), layout="constrained")
    for method, color in zip(METHODS, COLORS):
        ids = s1.loc[s1.method.eq(method), "run_id"]
        trajectories = complete.loc[complete.run_id.isin(ids)].pivot(index="iteration", columns="run_id", values="best_f")
        trajectories = trajectories.reindex(iterations).ffill()
        q1, median, q3 = trajectories.quantile([.25, .5, .75], axis=1).to_numpy()
        for axis, values in ((left, (q1, median, q3)), (right, np.maximum(np.array([q1, median, q3]) - reference, 1e-15))):
            low, mid, high = values
            axis.plot(iterations, mid, color=color, linewidth=1.5, label=method)
            axis.fill_between(iterations, low, high, color=color, alpha=.14)
    for axis in (left, right):
        axis.set(xlabel="Iterações completas", xlim=(0, iterations[-1]))
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xticks([0, 1, 10, 100, 1000], labels=["0", "1", "10", "100", "1000"])
        axis.grid(alpha=.25)
    left.set_ylabel("Melhor $F$")
    left.axhline(reference, linestyle=":", color=".3")
    right.set(ylabel=r"Melhor $F - F_{\rm ref}$", yscale="log")
    right.axhline(1e-6, linestyle=":", color=".3")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False)
    fig.savefig(FIGURES / "convergencia_disciplina_S1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def pareto_table(config):
    metrics = read(MULTIOBJ, "metrics_summary.csv").query("size_policy == 'full'")
    metrics = metrics.set_index(["method", "origin", "metric"])
    costs = read(MULTIOBJ, "cost.csv")
    budget = config["checkpoints"][-1]
    methods = [
        ("WS-231", "certified", "", 3),
        ("WS-REF", "certified", "", 2),
        ("WS-BFGS", "solutions", " (soluções)", 2),
        ("WS-BFGS", "archive", " (arquivo)", 2),
        ("NSGA-II", "population", " (frente final)", 2),
        ("NSGA-II", "archive", " (arquivo)", 2),
    ]
    table = []
    for method, origin, label, places in methods:
        timing = costs.loc[costs.method.eq(method)]
        if origin != "certified":
            timing = timing.loc[timing.evaluations.eq(budget)]
        values = [metrics.at[(method, origin, name), "median"] for name in ("igd_plus", "igd_plus_sampled")]
        table.append([method + label, *(decimal(value, 6) if value else "0" for value in values),
                      decimal(timing.elapsed_s.median(), places)])
    rows("pareto_disciplina", table)


def main():
    config, historical_meta = metadata(HISTORICAL, "exp03")
    _, paired_meta = metadata(PAIRED, "exp03_newton")
    multi_config, multi_meta = metadata(MULTIOBJ, "exp04")
    check(config == paired_meta["original_resolved_config"], "Newton depende de outra configuração escalar.")
    for key in ("dns_calibration", "dns_reserved"):
        check(historical_meta[key] == paired_meta[key] == multi_meta[key], f"Metadados divergentes: {key}.")
    for key in ("scales", "mask_size"):
        check(historical_meta[key] == multi_meta[key], f"Metadados divergentes: {key}.")
    with np.load(HISTORICAL / "baseline.npz") as baseline, np.load(MULTIOBJ / "baseline.npz") as multi:
        for key in ("blocks", "scales"):
            np.testing.assert_array_equal(baseline[key], multi[key])
        problems = {name: QuadraticProblem(baseline["blocks"], baseline["scales"], weights)
                    for name, weights in config["scenarios"].items()}
    references = read(HISTORICAL, "reference.csv").set_index("scenario")
    runs, paired, starts = audit_runs(config)
    final_values(runs, problems, references)
    check(runs.n_eval_f.le(config["budget"]).all(), "Orçamento escalar excedido.")
    complete = audit_traces(
        runs, pd.concat([read(HISTORICAL, "histories.csv.gz"), read(PAIRED, "histories.csv")]),
        pd.concat([read(HISTORICAL, "improvements.csv.gz"), read(PAIRED, "improvements.csv")]),
        config, problems, starts,
    )
    performance(runs, paired)
    sensitivity(config, starts, runs, problems, references)
    convergence(runs, complete, references.at["S1", "F_ref"])
    pareto_table(multi_config)
    copyfile(PAIRED / "validacao_disciplina.tex", ARTICLE / "tabelas/validacao_disciplina.tex")
    copyfile(PAIRED / "lambda_axial_disciplina.pdf", FIGURES / "lambda_axial_disciplina.pdf")
    copyfile(MULTIOBJ / "figures/pareto_2d.pdf", FIGURES / "exp04_pareto.pdf")
    print("Auditadas 540 execuções principais, 90 medições pareadas e 156 execuções de sensibilidade.")


if __name__ == "__main__":
    main()
