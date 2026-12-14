"""Seleção por calibração e validação física do EXP-04."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from ..exp03_data import COMPONENTS, DNS_CALIBRATION_X, DNS_TEST_X, KNOTS, SpatialData
from ..quadratic_problem import OBJECTIVES
from ..reference_active_set import uniform_reference
from .multiobjective import THETA, direct_field_errors, errors, station_errors

NORMALIZED = [name + "_norm" for name in OBJECTIVES]


def physical(root, out, figures, fronts, frozen, config):
    selected = []
    criteria = {**config["scenarios"], **dict(zip(OBJECTIVES, np.eye(3)))}
    for (method, seed, origin), group in fronts.groupby(["method", "seed", "origin"], sort=False):
        group = group.copy()
        for criterion, weight in criteria.items():
            group["scalar"] = group[NORMALIZED].to_numpy() @ weight
            row = group.sort_values(["scalar", *NORMALIZED, *THETA]).iloc[0]
            selected.append(dict(method=method, seed=seed, origin=origin, criterion=criterion,
                                 **row[THETA].to_dict()))

    data = SpatialData(root)
    for criterion, weight in criteria.items():
        intensity, _ = uniform_reference(data.problem(weight))
        for method, point in (("Coarse", np.zeros(len(KNOTS))), ("PINN integral", np.ones(len(KNOTS))),
                              ("Uniforme", np.full(len(KNOTS), intensity))):
            selected.append(dict(method=method, seed=-1, origin="control", criterion=criterion,
                                 **dict(zip(THETA, point))))
    representatives = pd.DataFrame(selected)
    representatives.to_csv(out / "physical_selection.csv", index=False)
    # A primeira construção das linhas reservadas ocorre depois de gravar a seleção.
    heldout = data.dns_lines(DNS_TEST_X)
    unique = representatives[THETA].drop_duplicates(ignore_index=True)
    verified, station_rows = [], []
    for start in range(0, len(unique), 16):
        group = unique.iloc[start:start + 16]
        points = group.to_numpy()
        field = data.coarse[:, :, None] + data.delta[:, :, None] * (data.basis @ points.T)[:, None, :]
        direct = direct_field_errors(data, field)
        calibration_and_holdout = station_errors(LinearNDInterpolator(data.triangulation, field),
                                                  [*data.calibration, *heldout])
        scales = frozen["scales"]
        np.testing.assert_allclose(direct / scales, errors(points, frozen["blocks"]), **config["equivalence"])
        values = dict(zip(OBJECTIVES, direct.T))
        values.update(dict(zip(NORMALIZED, (direct / scales).T)))
        for split, stations in (("calibration", DNS_CALIBRATION_X), ("test", DNS_TEST_X)):
            station_mses = []
            for station in stations:
                ux, uy = (calibration_and_holdout[(station, i)] for i in range(2))
                station_mses.append(ux + uy)
                station_rows.append(group.assign(split=split, station=station, mse_ux=ux, mse_uy=uy, mse=ux + uy))
                values[f"{split}_mse_x_{station:g}"] = ux + uy
            values[f"{split}_mse_mean"] = np.mean(station_mses, axis=0)
        verified.append(group.assign(**values))
    result = representatives.merge(pd.concat(verified), on=THETA, validate="many_to_one")
    result["F"] = np.einsum("ij,ij->i", result[NORMALIZED], np.array([criteria[key] for key in result["criterion"]]))
    result.to_csv(out / "physical_validation.csv", index=False)
    representatives.merge(pd.concat(station_rows), on=THETA).to_parquet(out / "physical_dns.parquet", index=False)
    physical_figures(data, representatives, figures)


def physical_figures(data, representatives, figures):
    display = representatives.query(
        "origin == 'control' or method == 'WS-231' or (method == 'WS-BFGS' and origin == 'solutions') "
        "or (method == 'NSGA-II' and origin == 'population' and seed == 0)"
    )
    for scenario in ("S1", "S2", "S3"):
        rows = display[display["criterion"].eq(scenario)]
        points = rows[THETA].to_numpy()
        labels = rows["method"].replace({"NSGA-II": "NSGA-II (seed 0)"})
        field = data.coarse[:, :, None] + data.delta[:, :, None] * (data.basis @ points.T)[:, None, :]
        fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
        ax.plot(KNOTS, points.T, marker=".")
        ax.set(xlabel="$x/H$", ylabel="$\\lambda(x/H)$", ylim=(-.05, 1.05), title=scenario)
        ax.legend(labels, ncol=2)
        fig.savefig(figures / f"lambda_{scenario}.pdf")
        plt.close(fig)

        divergence = data.divergence(field)[data.cont_mask]
        x, y = data.xy[data.cont_mask].T
        limit = max(np.quantile(np.abs(divergence), .98), np.finfo(float).eps)
        fig, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(10, 7), layout="constrained")
        for ax, values, label in zip(axes.flat, divergence.T, labels):
            image = ax.scatter(x, y, c=values, s=2, cmap="coolwarm", vmin=-limit, vmax=limit, rasterized=True)
            ax.set(title=label, xlabel="$x/H$", ylabel="$y/H$")
        fig.colorbar(image, ax=axes, label="Divergência discreta", extend="both")
        fig.savefig(figures / f"divergence_{scenario}.pdf")
        plt.close(fig)

        interpolate = LinearNDInterpolator(data.triangulation, field)
        for split, stations in (("calibration", DNS_CALIBRATION_X), ("test", DNS_TEST_X)):
            fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
            for col, station in enumerate(stations):
                profile = data.dns[data.dns["x"].eq(station)].sort_values("y")
                velocity = interpolate(profile[["x", "y"]].to_numpy())
                for i, component in enumerate(COMPONENTS):
                    ax = axes[i, col]
                    ax.plot(velocity[:, i, :], profile["y"])
                    ax.plot(profile[f"{component}_dns"], profile["y"], "k--", lw=1.2)
                    ax.set(xlabel=component, ylabel="$y/H$", title=f"$x/H={station:g}$")
            axes[0, 0].legend([*labels, "DNS"], fontsize=7)
            fig.savefig(figures / f"dns_{split}_{scenario}.pdf")
            plt.close(fig)
