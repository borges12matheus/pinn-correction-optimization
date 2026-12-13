import numpy as np

def recozimento_simulado(
    f,
    alfa,
    T0,
    T_min,
    Gmax,
    Lm,
    x0=None,
    seed=None,
    *, dim=2, amplitude=None, registrar=None, verbose=True,
):

    # Inicialização
    rng = np.random if seed is None else np.random.RandomState(seed)
    x_atual = rng.uniform(Lm[0], Lm[1], size=dim) if x0 is None else np.array(x0, dtype=float)
    if x_atual.shape != (dim,) or np.any((x_atual < Lm[0]) | (x_atual > Lm[1])):
        raise ValueError("O ponto inicial deve pertencer ao domínio de busca.")
    T = T0

    fx_atual = f(*x_atual)

    x_melhor = x_atual.copy()
    fx_melhor = fx_atual

    # Contador de avaliações
    n_eval = 1

    # Histórico de convergência
    historico = [(0, *x_melhor, fx_melhor)]

    if registrar is not None:
        registrar(0, fx_atual)

    for i in range(Gmax):

        # Critério de parada
        if T <= T_min:
            if verbose:
                print(f"Temperatura mínima atingida na iteração {i}")
            break

        # Perturbação independente para cada variável
        r = rng.random_sample((4, len(x_atual)))
        rand = r[0] + r[1] - r[2] - r[3]

        # Geração de uma nova solução
        passo = T if amplitude is None else amplitude * (T / T0)
        x_novo = x_atual + passo * rand
        x_novo = np.clip(x_novo, Lm[0], Lm[1])

        # Avaliação da função objetivo
        fx_novo = f(*x_novo)
        n_eval += 1

        delta_E = fx_novo - fx_atual

        # Aceitação de uma solução melhor
        if delta_E < 0:
            x_atual = x_novo
            fx_atual = fx_novo

        # Aceitação probabilística de uma solução pior ou igual
        else:
            P = np.exp(-delta_E / T)
            r = rng.random_sample()

            if r < P:
                x_atual = x_novo
                fx_atual = fx_novo

        # Atualização da melhor solução global
        if fx_atual < fx_melhor:
            x_melhor = x_atual.copy()
            fx_melhor = fx_atual

        # Armazenamento do histórico
        historico.append((i + 1, *x_melhor, fx_melhor))

        # Resfriamento
        T = alfa * T

        if registrar is not None:
            registrar(i + 1, fx_atual)
        if verbose:
            print(
                f"Iteração: {i + 1}\n"
                f"Temperatura: {T:.6f}\n"
                f"X_melhor: {x_melhor}\n"
                f"FX_melhor: {fx_melhor:.8f}\n"
            )

    return x_melhor, fx_melhor, n_eval, np.array(historico)