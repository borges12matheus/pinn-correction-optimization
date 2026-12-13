import numpy as np
if __package__:
    from .busca_unidimensional import metodo_secao_aurea
    from .limites import intervalo_viavel
else:
    from busca_unidimensional import metodo_secao_aurea
    from limites import intervalo_viavel

def powell(
    f,
    x0,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None,
    *, limites=None, registrar=None, verbose=True,
):

    x = np.array(x0, dtype=float)
    n = len(x)

    # Matriz inicial de direções
    u = np.eye(n)

    # Contador de avaliações
    fx = f(*x)
    n_eval = 1

    # Historico de iterações
    historico = [(0, *x, fx)]

    # Parâmetros da busca unidimensional
    if parametros_busca is None:
        parametros_busca = {
            "a0": -10,
            "b0": 10,
            "n": 50,
            "tol": 1e-8
        }

    if registrar is not None:
        registrar(0, fx)

    def buscar(direcao, fx_atual):
        nonlocal n_eval

        def avaliar(alpha):
            nonlocal n_eval
            ponto = x + alpha * direcao
            if limites is not None:
                ponto = np.clip(ponto, *limites)
            n_eval += 1
            return ponto, f(*ponto)

        if limites is None:
            alpha, _, convergiu = metodo_busca(
                f=lambda passo: avaliar(passo)[1], **parametros_busca,
            )
            if verbose and not convergiu:
                print("A busca unidimensional não convergiu!")
            return x + alpha * direcao, fx_atual

        inferior, superior = intervalo_viavel(x, direcao, limites)
        melhor, valor = x, fx_atual

        def phi(alpha):
            nonlocal melhor, valor
            ponto, custo = avaliar(alpha)
            if custo < valor:
                melhor, valor = ponto, custo
            return custo

        for extremo in (inferior, superior):
            if extremo != 0:
                phi(extremo)
        if superior - inferior > parametros_busca["tol"]:
            opcoes = dict(parametros_busca, a0=inferior, b0=superior)
            alpha, _, _ = metodo_busca(f=phi, **opcoes)
            phi(alpha)
        return melhor, valor

    for k in range(iter_max):
        anterior = x.copy()
        for direcao in u:
            x, fx = buscar(direcao, fx)
        deslocamento = x - anterior
        norma = np.linalg.norm(deslocamento)
        convergiu = norma < epsilon
        if not convergiu:
            propostas = np.vstack((u[1:], deslocamento / norma))
            # A caixa pode degenerar a base ao fixar várias coordenadas.
            u = np.eye(n) if limites is not None and np.linalg.matrix_rank(propostas) < n else propostas
            x, fx = buscar(propostas[-1], fx)
        elif limites is not None and not np.array_equal(u, np.eye(n)):
            # Confirme a parada com uma varredura canônica após a troca de base.
            u = np.eye(n)
            convergiu = False

        if limites is None:
            fx = f(*x)
            n_eval += 1
        historico.append((k + 1, *x, fx))
        if registrar is not None:
            registrar(k + 1, fx)
        if verbose:
            print(f"Iteração {k + 1}: X = {x}, f(X) = {fx:.8f}")
        if convergiu:
            break

    return x, fx, n_eval, np.array(historico)

def otimizador_powell(phi, x0):
    return powell(
        f=phi,
        x0=x0
    )