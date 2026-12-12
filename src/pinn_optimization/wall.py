"""Wall quantities for the lower wall downstream of a backward-facing step."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WallResult:
    profile: pd.DataFrame
    reattachment_x_h: float | None
    crossings_x_h: tuple[float, ...]


def wall_coefficients(
    fields: pd.DataFrame,
    *,
    ux: str,
    pressure: str,
    h: float,
    u_ref: float,
    nu: float,
    max_wall_distance: float,
    x_step: float = 0.0,
    y_wall: float = 0.0,
    p_ref: float | None = None,
    x_ref_h: float | None = None,
    rho: float | None = None,
) -> WallResult:
    """Compute Cf, Cp, and reattachment on the stationary lower wall.

    The dataframe contains x/y coordinates and vertical profiles at shared x
    stations. Coordinates, h, ux, u_ref and nu must use consistent units.
    Pressure is kinematic by default. Supply rho when pressure is in Pa. Pass
    either an external p_ref or a downstream x_ref_h within the sampled wall.
    Output distances x_h and reattachment are relative to the step.

    max_wall_distance bounds the wall stencil in coordinate units. Only
    stations with samples in this band are considered, and each must contain
    two interior samples. Cf uses a quadratic through no-slip and those two
    nearest interior samples.
    Cp uses sampled wall pressure, or linear extrapolation from those interior
    samples if there is no wall sample. The last negative-to-positive crossing
    is selected if Cf is positive at the end of the domain (ignoring zeros).
    The result also includes all candidate crossings and sampled wall Ux.
    """
    scales = [h, u_ref, nu, max_wall_distance]
    if rho is not None:
        scales.append(rho)
    if not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError("h, u_ref, nu, max_wall_distance and rho must be positive and finite")
    if not np.isfinite([x_step, y_wall]).all():
        raise ValueError("x_step and y_wall must be finite")
    if (p_ref is None) == (x_ref_h is None):
        raise ValueError("Provide exactly one of p_ref and x_ref_h")
    if not np.isfinite(p_ref if x_ref_h is None else x_ref_h):
        raise ValueError("The pressure reference must be finite")

    samples = fields[["x", "y", ux, pressure]]
    if not np.isfinite(samples[["x", "y"]].to_numpy()).all():
        raise ValueError("Wall reconstruction requires finite coordinates")
    wall_tol = 1e-9 * h
    samples = samples.loc[
        (samples["x"] > x_step)
        & samples["y"].between(y_wall - wall_tol, y_wall + max_wall_distance)
    ].sort_values(["x", "y"])
    if samples["x"].nunique() < 2:
        raise ValueError("At least two downstream x stations in the wall band are required")

    rows = []
    for x, profile in samples.groupby("x", sort=False):
        distances = profile["y"] - y_wall
        wall = profile.loc[distances <= wall_tol]
        interior = profile.loc[distances > wall_tol].iloc[:2]
        if len(wall) > 1 or len(interior) < 2:
            raise ValueError(f"Expected one wall sample at most and two interior samples at x={x:g}")
        y1, y2 = interior["y"].to_numpy(dtype=float) - y_wall
        if y2 <= y1:
            raise ValueError(f"Duplicate interior distances at x={x:g}")
        u1, u2 = interior[ux].to_numpy(dtype=float)
        wall_ux = np.nan if wall.empty else float(wall[ux].iloc[0])
        if wall.empty:
            p1, p2 = interior[pressure].to_numpy(dtype=float)
            wall_pressure = p1 - y1 * (p2 - p1) / (y2 - y1)
        else:
            wall_pressure = float(wall[pressure].iloc[0])
        if not np.isfinite([u1, u2, wall_pressure]).all():
            raise ValueError(f"Non-finite velocity or pressure in the wall stencil at x={x:g}")

        # The intercept of the line through u(y1)/y1 and u(y2)/y2 is du/dy at y=0.
        gradient = (y2 * (u1 / y1) - y1 * (u2 / y2)) / (y2 - y1)
        rows.append(((x - x_step) / h, wall_pressure, wall_ux, 2 * nu * gradient / u_ref**2))

    profile = pd.DataFrame(rows, columns=["x_h", "p_wall", "ux_wall", "Cf"])
    x_h = profile["x_h"].to_numpy()
    if x_ref_h is not None:
        if not x_h[0] <= x_ref_h <= x_h[-1]:
            raise ValueError("x_ref_h must be within the sampled downstream wall")
        p_ref = np.interp(x_ref_h, x_h, profile["p_wall"])
    pressure_scale = 0.5 * u_ref**2 * (1.0 if rho is None else rho)
    profile["Cp"] = (profile["p_wall"] - p_ref) / pressure_scale

    cf = profile["Cf"].to_numpy()
    nonzero = np.flatnonzero(cf)
    crossings = []
    for left, right in zip(nonzero[:-1], nonzero[1:]):
        if cf[left] < 0 < cf[right]:
            if right == left + 1:
                crossing = x_h[left] - cf[left] * (x_h[right] - x_h[left]) / (cf[right] - cf[left])
            else:
                # Report the midpoint of the exact zero interval.
                crossing = (x_h[left + 1] + x_h[right - 1]) / 2
            crossings.append(float(crossing))
    reattachment = crossings[-1] if crossings and cf[nonzero[-1]] > 0 else None
    return WallResult(profile, reattachment, tuple(crossings))
