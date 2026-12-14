"""Auditoria dos representantes físicos e elementos regenerados da disciplina."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from ..benchmark import THETA_COLUMNS
from ..exp03_data import DNS_TEST_X, KNOTS, SpatialData
from ..exp04_benchmark.multiobjective import direct_field_errors, station_errors
from ..quadratic_problem import OBJECTIVES


def audit_physical(root, out, original, historical, combined, problems):
    data = SpatialData(root)
    old = pd.read_csv(original / "physical_validation.csv", float_precision="round_trip")
    old_rep = pd.read_csv(original / "representatives.csv", float_precision="round_trip").set_index("run_id")
    ws = pd.read_csv(root / "results/exp04/physical_validation.csv", float_precision="round_trip")
    ws_front = pd.read_csv(root / "results/exp04/weighted_sum_front.csv", float_precision="round_trip")
    ws_columns = [f"theta_{i}" for i in range(1, 6)]
    exact_runs = pd.concat([pd.read_csv(path, float_precision="round_trip")
                            for path in (original / "runs.csv", out / "main.csv")]).set_index("run_id")
    old_selection = select(historical)
    new_selection = select(combined)
    reserved = data.dns_lines(DNS_TEST_X)
    rows, comparisons, gains = [], [], []
    for scenario, problem in problems.items():
        reference = old[old.scenario.eq(scenario)].set_index("model")
        old_id = reference.loc["Espacial", "run_id"]
        if old_selection.loc[scenario, "run_id"] != old_id:
            raise AssertionError(f"Falha ao rastrear o representante original de {scenario}.")
        original_point = old_rep.loc[old_id, THETA_COLUMNS].to_numpy(float)
        np.testing.assert_array_equal(original_point, reference.loc["Espacial", THETA_COLUMNS].to_numpy(float))
        new_row = new_selection.loc[scenario]
        new_point = exact_runs.loc[new_row.run_id, THETA_COLUMNS].to_numpy(float)
        ws_row = ws.query("method == 'WS-231' and criterion == @scenario").iloc[0]
        ws_point = ws_row[ws_columns].to_numpy(float)
        ws_match = ws_front.loc[np.max(abs(ws_front[ws_columns].to_numpy() - ws_point), axis=1) <= 1e-12].iloc[0]
        cases = [
            ("Coarse", reference.loc["Coarse", THETA_COLUMNS].to_numpy(float), "", "", np.nan),
            ("PINN integral", reference.loc["PINN integral", THETA_COLUMNS].to_numpy(float), "", "", np.nan),
            ("Uniforme", reference.loc["Uniforme", THETA_COLUMNS].to_numpy(float), "", "", np.nan),
            ("Representante original", original_point, old_id, old_rep.loc[old_id, "method"], old_rep.loc[old_id, "seed"]),
            ("Espacial", new_point, new_row.run_id, new_row.method, new_row.seed),
            ("WS-231", ws_point, "", "WS-231", np.nan),
        ]
        points = np.stack([point for _, point, *_ in cases])
        fields = data.coarse[:, :, None] + data.delta[:, :, None] * (data.basis @ points.T)[:, None, :]
        raw = direct_field_errors(data, fields)
        normalized = raw / data.scales
        scores = normalized @ problem.weights
        station = station_errors(LinearNDInterpolator(data.triangulation, fields), reserved)
        mse = np.stack([station[x, 0] + station[x, 1] for x in DNS_TEST_X], axis=1)
        np.testing.assert_allclose(normalized, [problem.individual_errors(point) for point in points],
                                   atol=1e-11, rtol=1e-9)
        raw_columns = list(OBJECTIVES)
        station_columns = [f"test_mse_x_{x:g}" for x in DNS_TEST_X]
        np.testing.assert_allclose(raw[3], reference.loc["Espacial", raw_columns].to_numpy(float), atol=1e-14, rtol=1e-10)
        np.testing.assert_allclose(mse[3], reference.loc["Espacial", station_columns].to_numpy(float), atol=1e-14, rtol=1e-10)
        np.testing.assert_allclose(raw[5], ws_row[raw_columns].to_numpy(float), atol=1e-14, rtol=1e-10)
        np.testing.assert_allclose(mse[5].mean(), ws_row.test_mse_mean, atol=1e-14, rtol=1e-10)
        comparisons.append(dict(scenario=scenario, original_run=old_id, selected_run=new_row.run_id,
                                ws_weight=int(ws_match.weight_id), ws_fine=ws_match.w_fine,
                                ws_cont=ws_match.w_cont, ws_dns=ws_match.w_dns,
                                theta_delta_ws=np.max(abs(ws_point-original_point)),
                                gap_F_ws=scores[5]-scores[3], gap_test_ws=mse[5].mean()-mse[3].mean(),
                                theta_delta_new=np.max(abs(new_point-original_point)),
                                gap_F_new=scores[4]-scores[3], gap_test_new=mse[4].mean()-mse[3].mean()))
        gains.append(dict(scenario=scenario, F_gain_pct=100*(1-scores[4]/scores[2]),
                          E_cont_gain_pct=100*(1-raw[4,1]/raw[2,1]),
                          test_gain_pct=100*(1-mse[4].mean()/mse[2].mean())))
        for index, (label, point, run, method, seed) in enumerate(cases):
            rows.append(dict(scenario=scenario, model=label, run_id=run, method=method, seed=seed,
                             **dict(zip(THETA_COLUMNS, point)), F=scores[index],
                             **dict(zip(raw_columns, raw[index])),
                             **dict(zip([key+"_norm" for key in raw_columns], normalized[index])),
                             **dict(zip(station_columns, mse[index])), test_mse_mean=mse[index].mean()))

    physical = pd.DataFrame(rows)
    pd.DataFrame(comparisons).to_csv(out / "representative_audit.csv", index=False)
    pd.DataFrame(gains).to_csv(out / "physical_gains.csv", index=False)
    physical.to_csv(out / "physical_validation.csv", index=False)
    new_selection.to_csv(out / "representatives.csv")
    return physical


def select(runs):
    return (runs.sort_values(["F_best", "method", "seed"])
            .groupby("scenario", sort=False).head(1).set_index("scenario"))


def export_tables(out, stats, physical):
    def number(value, digits=1):
        return f"{value:.{digits}f}".replace(".", ",") if pd.notna(value) else r"\textemdash"

    def write(name, rows):
        lines = [r"\midrule" if row is None else " & ".join(row) + r" \\" for row in rows]
        (out / f"{name}.tex").write_text("\n".join([*lines, r"\bottomrule", ""]))

    table = []
    for scenario, frame in stats.groupby("scenario", sort=False):
        for method in ("Powell", "BFGS", "Newton", "AG", "SA", "FA"):
            row = frame[frame.method.eq(method)].iloc[0]
            table.append((scenario, method, number(row.success_pct), number(row.eval_f_median),
                          number(row.evals_to_target_median), number(row.eval_grad_median),
                          number(row.systems_median), number(row.time_s_median * 1000, 2)))
        table.append(None)
    write("desempenho_disciplina", table[:-1])

    table = []
    for scenario, frame in physical.groupby("scenario", sort=False):
        for row in frame.itertuples():
            if row.model not in ("Representante original", "WS-231"):
                table.append((scenario, row.model, *[number(value, 6) for value in
                            (row.F, row.E_fine_norm, row.E_cont_norm, row.E_DNS_norm, row.test_mse_mean*1e4)]))
        table.append(None)
    write("validacao_disciplina", table[:-1])

    fig, ax = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    for color, (scenario, frame) in zip(("#1d5c86", "#6b4696", "#157551"), physical.groupby("scenario", sort=False)):
        selected = frame.set_index("model")
        ax.plot(KNOTS, selected.loc["Espacial", THETA_COLUMNS].to_numpy(float),
                "o-", color=color, label=scenario, markersize=5)
        ax.axhline(selected.loc["Uniforme", THETA_COLUMNS[0]], color=color, linestyle="--", linewidth=1)
    ax.set(xticks=KNOTS, xlim=(-3.4, 19.4), ylim=(.60, 1.025), xlabel="$x/h$", ylabel=r"$\lambda(x/h)$")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    ax.grid(alpha=.25)
    fig.savefig(out / "lambda_axial_disciplina.pdf")
    plt.close(fig)
