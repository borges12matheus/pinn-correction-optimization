import numpy as np
if __package__:
    from .busca_unidimensional import metodo_secao_aurea
    from .limites import intervalo_viavel
else:
    from busca_unidimensional import metodo_secao_aurea
    from limites import intervalo_viavel

def metrica_variavel(
    f,
    gradf,
    x0,
    theta=1,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None,
    *, limites=None, registrar=None, verbose=True, armijo=1e-4,
):

    x = np.array(x0, dtype=float)
    n = len(x)

    # Matriz pseudo-Hessiana inicial
    H = np.eye(n)

    # Contador de avaliações
    fx = f(*x)
    n_eval = 1

    # Histórico de iterações
    historico = [(0, *x, fx)]

    # Parâmetros da busca unidimensional
    if parametros_busca is None:
        parametros_busca = {
            "a0": 0,
            "b0": 1,
            "n": 50,
            "tol": 1e-8
        }

    if registrar is not None:
        registrar(0, fx)

    livres_anteriores = None
    gradiente_atual = gradf(*x)
    for k in range(iter_max):
        if limites is None:
            if np.linalg.norm(gradiente_atual) < epsilon:
                break
            direcao = -H @ gradiente_atual

            def phi(alpha):
                nonlocal n_eval
                n_eval += 1
                return f(*(x + alpha * direcao))

            alpha, _, convergiu = metodo_busca(f=phi, **parametros_busca)
            if verbose and not convergiu:
                print("A busca unidimensional não convergiu!")
            x_novo = x + alpha * direcao
            fx_novo = f(*x_novo)
            n_eval += 1
        else:
            inferior, superior = limites
            projetado = np.clip(x - gradiente_atual, inferior, superior) - x
            if np.linalg.norm(projetado, ord=np.inf) <= epsilon:
                break
            na_base, no_topo = x <= inferior, x >= superior
            livres = ~((na_base & (gradiente_atual >= 0)) | (no_topo & (gradiente_atual <= 0)))
            if not np.array_equal(livres, livres_anteriores):
                H = np.eye(n)
                livres_anteriores = livres
            direcao = np.zeros(n)
            direcao[livres] = -H[np.ix_(livres, livres)] @ gradiente_atual[livres]
            direcao[(na_base & (direcao < 0)) | (no_topo & (direcao > 0))] = 0
            if (gradiente_atual @ direcao >= 0
                    or intervalo_viavel(x, direcao, limites)[1] < 1e-12):
                direcao = projetado
                H = np.eye(n)

            alpha = min(1., intervalo_viavel(x, direcao, limites)[1])
            derivada = gradiente_atual @ direcao
            for _ in range(54):
                x_novo = np.clip(x + alpha * direcao, inferior, superior)
                fx_novo = f(*x_novo)
                n_eval += 1
                if fx_novo <= fx + armijo * alpha * derivada:
                    break
                alpha /= 2
            else:
                raise ArithmeticError("Busca de Armijo não encontrou um passo viável de descida.")

        gradiente_novo = gradf(*x_novo)

        # Parâmetros da métrica variável
        p = x_novo - x
        y = gradiente_novo - gradiente_atual

        sigma = p @ y
        tau = y @ H @ y

        Hy = H @ y

        # Atualização da matriz pseudo-Hessiana
        curvatura_minima = 0.0 if limites is None else 1e-12 * np.linalg.norm(p) * np.linalg.norm(y)
        if sigma > curvatura_minima and tau > 0:

            D = (
                ((sigma + theta * tau) / sigma**2)
                * np.outer(p, p)

                + ((theta - 1) / tau)
                * np.outer(Hy, Hy)

                - (theta / sigma)
                * (np.outer(Hy, p) + np.outer(p, Hy))
            )

            H = H + D

        elif limites is not None:
            H = np.eye(n)

        x, fx, gradiente_atual = x_novo, fx_novo, gradiente_novo
        historico.append((k + 1, *x, fx))
        if registrar is not None:
            registrar(k + 1, fx)
        if verbose:
            print(f"Iteração {k + 1}: X = {x}, f(X) = {fx:.8f}")

    return x, fx, n_eval, np.array(historico)
