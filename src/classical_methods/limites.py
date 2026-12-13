"""Intervalo admissível de uma busca linear em uma caixa."""

import numpy as np


def intervalo_viavel(x, direcao, limites):
    inferior, superior = (np.broadcast_to(limite, x.shape) for limite in limites)
    move = direcao != 0
    if not move.any():
        return 0., 0.
    passos_a = (inferior[move] - x[move]) / direcao[move]
    passos_b = (superior[move] - x[move]) / direcao[move]
    return float(np.minimum(passos_a, passos_b).max()), float(np.maximum(passos_a, passos_b).min())
