"""Tabelas e figuras da revisão, a partir dos resultados congelados do EXP-03."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pinn_optimization.exp03_data import KNOTS, SpatialData

ARTICLE = Path(__file__).resolve().parent
ROOT = ARTICLE.parents[1]
RESULTS = ROOT / "results/exp03"
FIGURES = ARTICLE / "figures"
SCENARIOS = ("S1", "S2", "S3")
MODELS = ("Coarse", "PINN integral", "Uniforme", "Espacial")
PALETTE = ("#22577a", "#6b4294", "#087a57", "#b54c19", "#886500")
THETA = [f"theta_{i}" for i in range(len(KNOTS))]


def decimal(value, places=2):
    return f"{value:.{places}f}".replace(".", ",")


def scientific(value):
    if value == 0:
        return "$0$"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"\({mantissa.replace('.', '{,}')}\times 10^{{{int(exponent)}}}\)"


def rows(name, records):
    lines = [values if isinstance(values, str) else " & ".join(values) + r" \\" for values in records]
    (ARTICLE / "tabelas" / f"{name}.tex").write_text("\n".join([*lines, r"\bottomrule"]) + "\n")


def performance():
    runs = pd.read_csv(RESULTS / "runs.csv")
    trace = pd.read_csv(RESULTS / "improvements.csv.gz")
    trajectory = trace.merge(runs[["run_id", "F_ref"]], on="run_id", validate="many_to_one")
    target = trajectory.loc[trajectory.best_f - trajectory.F_ref <= 1e-6].groupby("run_id").n_eval_f.min()
    np.testing.assert_array_equal(runs.run_id.map(target), runs.evals_to_target)
    data = pd.read_csv(RESULTS / "summary.csv")
    output = []
    for i, row in enumerate(data.itertuples()):
        if i and row.method == "Powell":
            output.append(r"\midrule")
        output.append([
            row.scenario, row.method, decimal(row.F_min, 6), decimal(row.F_mean, 6), scientific(row.F_std),
            scientific(row.gap_mean), decimal(row.success_pct, 1), decimal(row.iterations_median, 1),
            decimal(row.eval_f_median, 1),
            decimal(row.evals_to_target_median, 1) if pd.notna(row.evals_to_target_median) else r"\textemdash",
            decimal(row.eval_grad_median, 1), decimal(1000 * row.time_s_median, 1),
        ])
    rows("desempenho", output)


def supplementary_tables(physical):
    refs = pd.read_csv(RESULTS / "reference.csv").set_index("scenario").loc[list(SCENARIOS)]
    rows("condicionamento", [
        [scenario, str(int(row["rank"])), scientific(row.eig_0), scientific(row.eig_4),
         decimal(row.condition), scientific(row.KKT)]
        for scenario, row in refs.iterrows()
    ])
    sensitivity = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    labels = {"base": "Base", "zero": r"\(\mathbf{0}\)", "centro": r"\(0{,}5\mathbf{1}\)", "um": r"\(\mathbf{1}\)"}
    rows("sensibilidade", [
        [r.method, labels.get(r.config_id, r.config_id.replace("alfa", r"\(\alpha\)").replace(".", ",")),
         str(r.runs), scientific(r.gap_mean), scientific(r.F_std) if r.runs > 1 else r"\textemdash",
         decimal(r.success_pct, 1), decimal(r.eval_f_median, 1)]
        for r in sensitivity.itertuples()
    ])
    output, gains = [], []
    for scenario in SCENARIOS:
        data = physical.loc[scenario]
        uniform, spatial = data.loc["Uniforme"], data.loc["Espacial"]
        if output:
            output.append(r"\midrule")
        for model in MODELS:
            row = data.loc[model]
            output.append([
                scenario, model, *(decimal(row[k], 6) for k in ("F", "E_fine_norm", "E_cont_norm", "E_DNS_norm")),
                decimal(row.test_mse_mean * 1e4, 6),
            ])
        gains.append([
            scenario, *(decimal(100 * (1 - spatial[k] / uniform[k]))
                        for k in ("F", "E_cont", "test_mse_mean")),
        ])
    rows("validacao", output)
    rows("ganhos", gains)


def convergence():
    data = pd.read_csv(RESULTS / "convergence.csv.gz").query("scenario == 'S1'")
    ref = pd.read_csv(RESULTS / "reference.csv").set_index("scenario").at["S1", "F_ref"]
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.4), layout="constrained")
    for col, (axis, xlabel) in enumerate((("iteration", "Iterações completas"), ("n_eval_f", "Avaliações de $F$"))):
        points = data.loc[data.axis.eq(axis)]
        for color, (method, track) in zip(PALETTE, points.groupby("method", sort=False)):
            x = track["count"].to_numpy()
            y = track[["q1_F", "median_F", "q3_F"]].to_numpy().T
            if x[-1] < points["count"].max():
                x = np.r_[x, points["count"].max()]
                y = np.column_stack((y, y[:, -1]))
            for row, values in enumerate((y, np.maximum(y - ref, 1e-15))):
                lo, median, hi = values
                ax = axes[row, col]
                ax.plot(x, median, color=color, label=method, linewidth=1.5)
                ax.fill_between(x, lo, hi, color=color, alpha=.12)
                ax.set(xlabel=xlabel, xscale="symlog", ylabel=("Melhor $F$" if row == 0 else "Gap"))
                ax.grid(alpha=.23)
        axes[0, col].axhline(ref, linestyle=":", color=".3")
        axes[1, col].set_yscale("log")
        axes[1, col].axhline(1e-6, linestyle=":", color=".3")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False)
    fig.savefig(FIGURES / "convergencia_S1.pdf")
    plt.close(fig)


def pareto():
    data = pd.read_csv(RESULTS / "pareto_comparison.csv")
    xlabels = {"E_fine": r"$\widehat E_{\rm Fine}$", "E_cont": r"$\widehat E_{\rm cont}$", "E_DNS": r"$\widehat E_{\rm DNS}$"}
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0), layout="constrained")
    for ax, (x, y) in zip(axes, (("E_fine", "E_cont"), ("E_DNS", "E_cont"), ("E_fine", "E_DNS"))):
        for color, family in zip((PALETTE[0], PALETTE[3]), ("espacial", "uniforme")):
            cloud = data[data.family.eq(family)]
            ax.scatter(cloud[x], cloud[y], color=color, alpha=.32, s=14, label=family.capitalize())
            front = cloud[cloud.joint_nondominated_3d]
            ax.scatter(front[x], front[y], edgecolors=color, facecolors="none", linewidths=.85, s=23)
        ax.set(xlabel=xlabels[x], ylabel=xlabels[y])
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(FIGURES / "pareto_exp03.pdf")
    plt.close(fig)


def spatial_figures(physical):
    fig, ax = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    for scenario, color in zip(SCENARIOS, PALETTE):
        spatial = physical.loc[(scenario, "Espacial"), THETA].to_numpy(dtype=float)
        uniform = physical.loc[(scenario, "Uniforme"), "theta_0"]
        ax.plot(KNOTS, spatial, "o-", color=color, label=scenario)
        ax.axhline(uniform, linestyle="--", color=color, linewidth=1)
    ax.set(xticks=KNOTS, xlim=(-3.4, 19.4), ylim=(.60, 1.025), xlabel="$x/h$", ylabel=r"$\lambda(x/h)$")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    ax.grid(alpha=.25)
    fig.savefig(FIGURES / "lambda_axial.pdf")
    plt.close(fig)

    data = SpatialData(ROOT)
    mask = data.cont_mask
    xy = data.xy[mask]
    gains = []
    for scenario in SCENARIOS[:2]:
        divergences = {}
        for model in ("Espacial", "Uniforme"):
            point = physical.loc[(scenario, model), THETA].to_numpy(dtype=float)
            velocity = data.coarse + (data.basis @ point)[:, None] * data.delta
            divergences[model] = data.divergence(velocity)[mask]
        gains.append([
            divergences["Uniforme"]**2 - divergences["Espacial"]**2,
            data.div_pinn[mask]**2 - divergences["Espacial"]**2,
        ])
    limit = np.quantile(np.abs(gains), .99)
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.15), sharex=True, sharey=True, layout="constrained")
    for idx, (ax, gain) in enumerate(zip(axes.flat, np.reshape(gains, (4, -1)))):
        reference = ("Uniforme", "PINN integral")[idx % 2]
        scenario = SCENARIOS[idx // 2]
        plot = ax.scatter(*xy.T, c=gain, s=1.8, cmap="coolwarm", vmin=-limit, vmax=limit, rasterized=True)
        ax.set_title(f"{scenario} · {reference} − espacial")
        if idx % 2 == 0:
            ax.set_ylabel("$y/h$")
        if idx >= 2:
            ax.set_xlabel("$x/h$")
    fig.colorbar(plot, ax=axes, extend="both", label=r"$D_{\rm ref}^2-D_{\rm espacial}^2$")
    fig.savefig(FIGURES / "ganho_continuidade.pdf", dpi=240)
    plt.close(fig)


def main():
    (ARTICLE / "tabelas").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11, "pdf.fonttype": 42})
    metadata = json.loads((RESULTS / "metadata.json").read_text())
    for name, frozen in metadata["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != frozen:
            raise ValueError(f"Fonte difere da execução congelada: {name}")
    performance()
    physical = pd.read_csv(RESULTS / "physical_validation.csv").set_index(["scenario", "model"])
    supplementary_tables(physical)
    convergence()
    pareto()
    spatial_figures(physical)


if __name__ == "__main__":
    main()
