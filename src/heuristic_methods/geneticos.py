import numpy as np

def convert_to_bin(num,L):
  binary = np.zeros(L, dtype=int)
  for i in range(L):
    binary[i] = (num%2)
    num = num // 2
  return binary[::-1]

def convert_to_int(binary):
  num = 0
  n = len(binary) -1
  for i in range(len(binary)):
    num += binary[i]*2**n
    n -= 1
  return num

def decodificar(individuo, L, Lm):

    # Separa os cromossomos das duas variáveis
    bin_x1 = individuo[:L]
    bin_x2 = individuo[L:]

    # Conversão para decimal
    d1 = convert_to_int(bin_x1)
    d2 = convert_to_int(bin_x2)

    # Limites do domínio
    a, b = Lm

    # Conversão para o domínio contínuo
    x1 = a + (d1 / (2**L - 1)) * (b - a)
    x2 = a + (d2 / (2**L - 1)) * (b - a)

    return np.array([x1, x2])

def fitness(f, populacao, L, Lm):

    m = len(populacao)
    fit = np.zeros(m)

    for j in range(m):

        x = decodificar(populacao[j], L, Lm)
        fit[j] = f(*x)

    return fit

def fit_percentual(fit):

    # Transformação para minimização
    aptidao = 1 / (1 + fit - np.min(fit))

    # Probabilidade individual
    perc = aptidao / np.sum(aptidao)

    # Probabilidade acumulada
    acumulado = np.cumsum(perc)

    acumulado[-1] = 1.0

    return perc, acumulado


def rodar_roleta(per_rand, per_acum):
    indice = np.zeros(len(per_rand), dtype=int)

    for i in range(len(per_rand)):
        for j, item in enumerate(per_acum):
            if per_rand[i] <= item:
                indice[i] = j
                break

    return indice

def seleciona_individuos(indice, populacao):
  nova_populacao = []
  fitness = []
  for i in indice:
    nova_populacao.append(populacao[i])
  return np.array(nova_populacao)

def cruzamento(pai1, pai2):
    corte = np.random.randint(1, len(pai1))

    filho1 = pai1.copy()
    filho2 = pai2.copy()

    filho1[corte:] = pai2[corte:]
    filho2[corte:] = pai1[corte:]

    return filho1, filho2

def cruzamento_populacao(populacao, Pc):

    nova_populacao = populacao.copy()
    n = len(populacao)

    for i in range(0, n-1, 2):

        if np.random.ranf() < Pc:

            nova_populacao[i], nova_populacao[i+1] = cruzamento(
                populacao[i], populacao[i+1]
            )

    return nova_populacao

def mutacao(populacao, Pm):
    nova_populacao = populacao.copy()

    for i in range(len(populacao)):
        for j in range(len(populacao[i])):

            if np.random.ranf() < Pm:
                nova_populacao[i, j] = 1 - populacao[i, j]

    return nova_populacao

def descendentes_reais(populacao, fit, Pc, Pm, sigma, limites, rng):
    """Torneio binário, cruzamento aritmético e mutação gaussiana."""
    n, dim = populacao.shape
    adversarios = rng.integers(n, size=(n, 2))
    vencedores = adversarios[np.arange(n), np.argmin(fit[adversarios], axis=1)]
    filhos = populacao[vencedores].copy()
    for i in range(0, n - 1, 2):
        if rng.random() < Pc:
            mistura = rng.random()
            pai, mae = filhos[i:i + 2].copy()
            filhos[i] = mistura * pai + (1 - mistura) * mae
            filhos[i + 1] = mistura * mae + (1 - mistura) * pai
    mutantes = rng.random((n, dim)) < Pm
    filhos += rng.normal(0, sigma, size=(n, dim)) * mutantes
    return np.clip(filhos, *limites)


def genetico_min(
    f, N, L, Gmax, Pc, Pm, Lm, seed=42,
    *, dim_real=None, sigma=.1, registrar=None, verbose=True,
):
    """Minimização genética. Por padrão mantém a codificação binária original."""
    real = dim_real is not None
    if real:
        rng = np.random.default_rng(seed)
        populacao = rng.uniform(*Lm, size=(N, dim_real))

        def avaliar(individuos):
            return np.array([f(*individuo) for individuo in individuos])

        def decodificar_melhor(individuo):
            return individuo.copy()
    else:
        np.random.seed(seed)
        populacao = np.random.randint(0, 2, size=(N, 2 * L))

        def avaliar(individuos):
            return fitness(f, individuos, L, Lm)

        def decodificar_melhor(individuo):
            return decodificar(individuo, L, Lm)

    fit = avaliar(populacao)
    n_eval = N
    idx = np.argmin(fit)
    melhor_individuo, melhor_fit = populacao[idx].copy(), fit[idx]
    x_melhor = decodificar_melhor(melhor_individuo)
    historico = [(0, *x_melhor, melhor_fit)]
    if registrar is not None:
        registrar(0, melhor_fit)

    for k in range(1, Gmax + 1):
        if real:
            populacao = descendentes_reais(populacao, fit, Pc, Pm, sigma, Lm, rng)
            # O elite é copiado com seu valor já conhecido.
            populacao[0] = melhor_individuo
            fit = np.r_[melhor_fit, avaliar(populacao[1:])]
            n_eval += N - 1
        else:
            _, acumulado = fit_percentual(fit)
            indices = rodar_roleta(np.random.ranf(N), acumulado)
            populacao = seleciona_individuos(indices, populacao)
            populacao = mutacao(cruzamento_populacao(populacao, Pc), Pm)
            fit = avaliar(populacao)
            n_eval += N

        idx = np.argmin(fit)
        if fit[idx] < melhor_fit:
            melhor_fit = fit[idx]
            melhor_individuo = populacao[idx].copy()
            x_melhor = decodificar_melhor(melhor_individuo)

        historico.append((k, *x_melhor, melhor_fit))
        if registrar is not None:
            registrar(k, fit[idx])
        if verbose:
            print(f"Geração: {k} | X: {x_melhor} | FX: {melhor_fit:.8f}")

    return x_melhor, melhor_fit, n_eval, np.array(historico)
