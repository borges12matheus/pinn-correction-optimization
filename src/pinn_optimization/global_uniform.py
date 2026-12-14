import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COMPONENTS = ("u", "v")
CORRECTIONS = {"coarse": 0.0, "pinn": 1.0}
REGION_LABELS = ["x ≤ 0", "0 < x ≤ 4", "4 < x ≤ 10", "x > 10"]
DNS_CALIBRATION_X = (-3.0, 6.0, 15.0)

"""Ajuste e validação da correção uniforme do EXP-01."""


def _validate_intensity(intensity):
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("A intensidade da correção deve estar entre 0 e 1.")


def objective_fine(fields, intensity, *, u_ref=1.0):
    """Erro quadrático médio vetorial frente à Fine, com velocidades em U/U₀."""
    _validate_intensity(intensity)
    if not np.isfinite(u_ref) or u_ref <= 0:
        raise ValueError("A velocidade de referência deve ser positiva e finita.")

    coarse, pinn, fine = (
        fields[[f"ux_{model}", f"uy_{model}"]].to_numpy(dtype=float)
        for model in ("coarse", "pinn", "fine")
    )
    valid = (np.isfinite(coarse) & np.isfinite(pinn) & np.isfinite(fine)).all(axis=1)
    if not valid.any():
        raise ValueError("Sem velocidades válidas em comum para o objetivo Fine.")

    residual = coarse[valid] - fine[valid]
    delta = pinn[valid] - coarse[valid]
    # Realiza-se a normalização por u_ref
    error = (residual + intensity * delta) / u_ref
    return float(np.mean(np.sum(error**2, axis=1)))


def objective_continuity(fields, intensity):
    """Média de D_λ² na máscara comum das divergências Coarse e PINN."""
    _validate_intensity(intensity)
    divergence = fields[["div_coarse", "div_pinn"]].to_numpy(dtype=float)
    valid = np.isfinite(divergence).all(axis=1)
    if not valid.any():
        raise ValueError("Sem divergências válidas em comum para o objetivo de continuidade.")

    coarse, pinn = divergence[valid].T
    corrected = coarse + intensity * (pinn - coarse)
    return float(np.mean(corrected**2))


def objective_dns(profiles, intensity, *, u_ref=1.0):
    """Soma dos MSE de Ux e Uy nos perfis DNS de calibração já alinhados."""
    _validate_intensity(intensity)
    if not np.isfinite(u_ref) or u_ref <= 0:
        raise ValueError("A velocidade de referência deve ser positiva e finita.")

    calibration = profiles.loc[profiles["x"].isin(DNS_CALIBRATION_X)]
    if set(calibration["x"]) != set(DNS_CALIBRATION_X):
        raise ValueError("Uma ou mais estações DNS de calibração estão ausentes.")

    profile_mse = {"ux": [], "uy": []}
    for position, profile in calibration.groupby("x"):
        profile = profile.sort_values("y")
        spacing = np.diff(profile["y"].to_numpy(dtype=float))
        if not (np.isfinite(spacing) & (spacing > 0)).all():
            raise ValueError(f"Coordenadas y/h inválidas ou duplicadas em x/h={position:g}.")

        for component, values in profile_mse.items():
            columns = [f"{component}_{model}" for model in ("coarse", "pinn", "dns")]
            speeds = profile[columns].to_numpy(dtype=float)
            valid = np.isfinite(speeds).all(axis=1)
            intervals = valid[:-1] & valid[1:]
            if not intervals.any():
                continue
            left = np.flatnonzero(intervals)
            endpoints = np.stack([left, left + 1])
            coarse, pinn, dns = speeds.T
            coarse, pinn, dns = coarse[endpoints], pinn[endpoints], dns[endpoints]
            error = (coarse + intensity * (pinn - coarse)) / u_ref - dns
            values.append(np.average((error**2).mean(axis=0), weights=spacing[intervals]))

    if not all(profile_mse.values()):
        raise ValueError("Suporte DNS insuficiente para calcular os dois erros de velocidade.")
    return float(sum(np.mean(values) for values in profile_mse.values()))


def evaluate_objectives(fields, profiles, intensities, *, u_ref=1.0) -> pd.DataFrame:
    """Avalia os três objetivos brutos para os valores de λ solicitados."""
    return pd.DataFrame(
        (
            {
                "λ": intensity,
                "E_fine": objective_fine(fields, intensity, u_ref=u_ref),
                "E_cont": objective_continuity(fields, intensity),
                "E_DNS": objective_dns(profiles, intensity, u_ref=u_ref),
            }
            for intensity in intensities
        ),
        columns=["λ", "E_fine", "E_cont", "E_DNS"],
    ).set_index("λ")


def normalize_objectives(values: pd.DataFrame, coarse_scales: pd.Series) -> pd.DataFrame:
    """Divide cada objetivo pela escala E(0) de mesmo nome."""
    return values.div(_aligned_coarse_scales(coarse_scales, values.columns), axis="columns")


def _aligned_coarse_scales(coarse_scales, objectives):
    scales = coarse_scales.reindex(objectives)
    valid_scales = np.isfinite(scales) & scales.gt(0)
    if not valid_scales.all():
        invalid = ", ".join(scales.index[~valid_scales])
        raise ValueError(f"Escalas Coarse ausentes, não positivas ou não finitas: {invalid}.")

    return scales


def weighted_objective(
    normalized_values: pd.DataFrame, *, w_fine: float, w_cont: float, w_dns: float,
) -> pd.Series:
    """Combina os valores ou os coeficientes dos objetivos normalizados por linha."""
    weights = pd.Series({"E_fine": w_fine, "E_cont": w_cont, "E_DNS": w_dns}, dtype=float)
    if not (np.isfinite(weights) & weights.ge(0)).all():
        raise ValueError("Os pesos dos objetivos devem ser finitos e não negativos.")
    if not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("A soma dos pesos dos objetivos deve ser igual a 1.")

    objectives = normalized_values.loc[:, weights.index]
    return objectives.dot(weights).rename("F")


def quadratic_objective_coefficients(normalized_values: pd.DataFrame) -> pd.DataFrame:
    """Recupera (c, b, a) da quadrática exata pelos valores em λ = 0, 0,5 e 1."""
    nodes = normalized_values.reindex(index=[0.0, 0.5, 1.0])
    if not np.isfinite(nodes.to_numpy(dtype=float)).all():
        raise ValueError("São necessários objetivos finitos em λ = 0, 0,5 e 1.")

    at_zero, at_half, at_one = nodes.to_numpy(dtype=float)
    curvature = 2 * ((at_one - at_half) - (at_half - at_zero))
    linear = at_one - at_zero - curvature
    return pd.DataFrame(
        [at_zero, linear, curvature], index=["c", "b", "a"], columns=nodes.columns,
    )


def minimize_quadratic(coefficients: pd.Series) -> tuple[float, float]:
    """Retorna (λ ótimo, F ótimo) para c + bλ + aλ² em [0, 1]."""
    constant, linear, curvature = coefficients.reindex(["c", "b", "a"]).to_numpy(dtype=float)
    if not np.isfinite([constant, linear, curvature]).all():
        raise ValueError("Os coeficientes c, b e a devem ser finitos.")

    tolerance = 64 * np.finfo(float).eps * max(abs(constant), abs(linear), abs(curvature))
    if curvature < -tolerance:
        raise ValueError("Curvatura negativa incompatível com um objetivo quadrático convexo.")
    curvature = max(0.0, curvature)

    if linear >= 0:
        optimum = 0.0
    elif curvature <= -0.5 * linear:
        optimum = 1.0
    else:
        optimum = -0.5 * linear / curvature
    minimum = constant + optimum * (linear + optimum * curvature)
    return float(optimum), float(minimum)


def sweep_weights(
    objective_coefficients: pd.DataFrame, coarse_scales: pd.Series, *, divisions: int = 20,
) -> pd.DataFrame:
    """Resolve a grade de pesos (i,j,k)/divisions com i+j+k=divisions."""
    if divisions < 1:
        raise ValueError("A grade de pesos deve ter pelo menos uma divisão.")

    coefficients = objective_coefficients.loc[["c", "b", "a"]]
    scales = _aligned_coarse_scales(coarse_scales, coefficients.columns)
    rows = []
    for i in range(divisions + 1):
        for j in range(divisions - i + 1):
            weights = {
                "w_fine": i / divisions,
                "w_cont": j / divisions,
                "w_dns": (divisions - i - j) / divisions,
            }
            combined = weighted_objective(coefficients, **weights)
            optimum, minimum = minimize_quadratic(combined)
            normalized = coefficients.loc["c"] + optimum * (
                coefficients.loc["b"] + optimum * coefficients.loc["a"]
            )
            rows.append({
                **weights,
                "lambda_opt": optimum,
                "F_opt": minimum,
                "F_coarse": combined.loc["c"],
                "F_pinn": combined.sum(),
                **(normalized * scales).to_dict(),
                **normalized.add_suffix("_norm").to_dict(),
            })

    result = pd.DataFrame(rows)
    for reference in ("coarse", "pinn"):
        baseline = result[f"F_{reference}"]
        result[f"gain_vs_{reference}_pct"] = 100 * (
            1 - result["F_opt"] / baseline.where(baseline > 0)
        )
    return result


def nondominated_mask(objectives: pd.DataFrame, *, atol: float = 1e-10) -> pd.Series:
    """Marca as linhas não dominadas, com todos os objetivos a minimizar."""
    values = objectives.to_numpy(dtype=float)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("A tolerância de dominância deve ser finita e não negativa.")
    if values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("A comparação de dominância requer objetivos finitos.")

    difference = values[:, None, :] - values[None, :, :]
    dominates = (difference <= atol).all(axis=2) & (difference < -atol).any(axis=2)
    return pd.Series(~dominates.any(axis=0), index=objectives.index, name="non_dominated")
