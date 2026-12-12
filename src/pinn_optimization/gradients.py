import numpy as np
import pandas as pd

def add_velocity_gradients_from_grid(
    df,
    ux_col="Ux",
    uy_col="Uy",
    suffix="",
):
    """
    Calcula gradientes espaciais do campo de velocidade em uma malha 2D:

        du_dx, du_dy, dv_dx, dv_dy

    Também calcula:
        divergência
        vorticidade wz
        taxa de cisalhamento Sxy
    """

    required_cols = {"x", "y", ux_col, uy_col}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(f"Colunas ausentes: {sorted(missing)}")

    result = df.copy()

    xs = np.sort(result["x"].unique())
    ys = np.sort(result["y"].unique())

    if len(xs) < 3 or len(ys) < 3:
        raise ValueError(
            "São necessários pelo menos 3 pontos em x e y "
            "para calcular os gradientes."
        )

    # Verifica se há mais de um valor para a mesma coordenada
    duplicated = result.duplicated(subset=["x", "y"]).any()

    if duplicated:
        raise ValueError(
            "Existem coordenadas (x, y) duplicadas. "
            "Verifique se há múltiplos valores de z ou pontos repetidos."
        )

    Ux_grid = (
        result
        .pivot(index="y", columns="x", values=ux_col)
        .reindex(index=ys, columns=xs)
    )

    Uy_grid = (
        result
        .pivot(index="y", columns="x", values=uy_col)
        .reindex(index=ys, columns=xs)
    )

    # Verifica lacunas da malha, comuns na região sólida do degrau
    valid_mask = (
        np.isfinite(Ux_grid.to_numpy())
        & np.isfinite(Uy_grid.to_numpy())
    )

    if not valid_mask.all():
        print(
            "Aviso: a malha possui pontos ausentes. "
            "Gradientes próximos à região sólida devem ser tratados com cuidado."
        )

    # np.gradient aceita diretamente os vetores de coordenadas.
    # Isso é mais seguro que usar apenas o espaçamento médio.
    du_dy, du_dx = np.gradient(
        Ux_grid.to_numpy(),
        ys,
        xs,
        edge_order=2,
    )

    dv_dy, dv_dx = np.gradient(
        Uy_grid.to_numpy(),
        ys,
        xs,
        edge_order=2,
    )

    divergence = du_dx + dv_dy
    wz = dv_dx - du_dy

    # Componente de cisalhamento do tensor de deformação
    sxy = 0.5 * (du_dy + dv_dx)

    fields = {
        f"du_dx{suffix}": du_dx,
        f"du_dy{suffix}": du_dy,
        f"dv_dx{suffix}": dv_dx,
        f"dv_dy{suffix}": dv_dy,
        f"div_u{suffix}": divergence,
        f"wz{suffix}": wz,
        f"sxy{suffix}": sxy,
    }

    gradient_df = pd.DataFrame({
        "x": np.tile(xs, len(ys)),
        "y": np.repeat(ys, len(xs)),
    })

    for name, values in fields.items():
        gradient_df[name] = values.reshape(-1)

    return result.merge(
        gradient_df,
        on=["x", "y"],
        how="left",
        validate="one_to_one",
    )
