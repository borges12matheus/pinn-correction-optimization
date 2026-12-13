"""Algoritmo de Vagalumes para minimização multidimensional."""
import numpy as np


def colonia_vagalumes(
    f, N, Gmax, Lm, dim, alfa=.2, beta0=1., gamma=1., decaimento=.97, seed=42, *, registrar=None
):
    if N < 2 or dim < 1 or Gmax < 0:
        raise ValueError("Requer N >= 2, dim >= 1 e Gmax >= 0.")
    if not (alfa >= 0 and beta0 > 0 and gamma >= 0 and 0 < decaimento <= 1):
        raise ValueError("Parâmetros de atração e perturbação inválidos.")
    a, b = (np.broadcast_to(np.asarray(v, dtype=float), (dim,)) for v in Lm)
    if not np.all(np.isfinite(a) & np.isfinite(b) & (a < b)):
        raise ValueError("Os limites devem ser finitos e inferior < superior.")

    # A população em [0, 1]^dim evita favorecer eixos com maior amplitude.
    rng = np.random.default_rng(seed)
    populacao = rng.random((N, dim))
    n_eval = 0

    def avaliar(z):
        nonlocal n_eval
        n_eval += 1
        return f(*(a + z * (b - a)))

    valores = np.array([avaliar(z) for z in populacao])
    idx = np.argmin(valores)
    melhor, f_melhor = populacao[idx].copy(), valores[idx]
    historico = [(0, *(a + melhor * (b - a)), f_melhor)]

    if registrar is not None:
        registrar(0, f_melhor)

    for k in range(1, Gmax + 1):
        for i in range(N):
            for j in np.flatnonzero(valores < valores[i]):
                if valores[j] >= valores[i]:
                    continue
                d = populacao[j] - populacao[i]
                beta = beta0 * np.exp(-gamma * (d @ d))
                novo = populacao[i] + beta * d + alfa * (rng.random(dim) - .5)
                populacao[i] = np.clip(novo, 0, 1)
                valores[i] = avaliar(populacao[i])
                if valores[i] < f_melhor:
                    melhor, f_melhor = populacao[i].copy(), valores[i]

        historico.append((k, *(a + melhor * (b - a)), f_melhor))
        if registrar is not None:
            registrar(k, f_melhor)
        alfa *= decaimento

    return a + melhor * (b - a), f_melhor, n_eval, np.array(historico)
