import numpy as np

def metodo_secao_aurea(
    a0, 
    b0, 
    n, 
    tol, 
    f, 
    verbose=False
):

  # Validação inicial e calculo do fibonnaci
  if (a0 >= b0) or (tol <= 0) or (n < 2):
    raise RuntimeError("Parâmetros inseridos são inconsistentes!")
  else:
    # Inicializando vetores de intervalos
    a = np.zeros(n)
    b = np.zeros(n)
    y = np.zeros(n)
    z = np.zeros(n)

    # Definição do intervalo inicials
    a[0] = a0
    b[0] = b0
    historico = [b0 - a0]

    # Definindo o y e z iniciais
    tau = (np.sqrt(5) - 1) / 2

    y[0] = a[0] + (1-tau)*(b[0]-a[0])
    z[0] = a[0] + tau*(b[0]-a[0])

    # Calcula o f(y) e f(z)
    fy = f(y[0])
    fz = f(z[0])
    if verbose:
      print(f"\nInicial")
      print(a[0], b[0], y[0], z[0])
      print(fy, fz)


    # Processo iterativo de validação do intervalo
    for i in range(n-1):
      e = b[i]-a[i]
      convergiu = (e <= tol)
      if not convergiu:
        if verbose:
          print(f"\nInteração: {i+1}")
          print(f"ε : {e}")
        if fy >= fz:
          a[i+1] = y[i]
          b[i+1] = b[i]
          historico.append(b[i+1] - a[i+1])
          y[i+1] = z[i]
          fy = fz
          z[i+1] = a[i+1] + tau*(b[i+1]-a[i+1])
          fz = f(z[i+1])

        else:
          a[i+1] = a[i]
          b[i+1] = z[i]
          historico.append(b[i+1] - a[i+1])
          z[i+1] = y[i]
          fz = fy
          y[i+1] = a[i+1] + (1-tau)*(b[i+1]-a[i+1])
          fy = f(y[i+1])
        if verbose:
          print(f"a:{a[i+1]} até b:{b[i+1]}")
          print(f"y:{y[i+1]} até z:{z[i+1]}")
          print(f"f(y):{fy} e f(z):{fz}")
      else:
        e = b[i] - a[i]
        # Verificação após a atualização
        a_final = a[i]
        b_final = b[i]
        x_m = (a_final + b_final)/2
        if verbose:
          print(f"\nConvergiu em N: {i}")
          print(f"Intervalo final: [{a_final}, {b_final}]")
          print(f"ε : {e}")
          print(f"x_m: {x_m} e f({x_m}): {f(x_m)}")
        return x_m, historico, convergiu

    # Caso o número máximo de iterações seja atingido
    a_final = a[-1]
    b_final = b[-1]
    e = b_final - a_final
    convergiu = (e <= tol)
    # Resultado
    x_m = (a_final + b_final)/2
    print("\nNúmero máximo de iterações atingido.")
    if convergiu:
      print(f"\nConvergiu com x_m = {x_m} e ε={e}")
    else:
      print(f"\nNão convergiu em {n} iterações!\nx_m = {x_m} e ε={e}")
    return x_m, historico, convergiu


def metodo_fibonnaci(a0, b0, h, tol, f, verbose = False):

  # Validação inicial e calculo do fibonnaci
  if (a0 >= b0) or (tol <= 0) or (h <= 0):
    raise RuntimeError("Parâmetros inseridos são inconsistentes!")
  elif b0 - a0 <= tol:
    return (a0 + b0) / 2, [b0 - a0], True
  else:
    # Encontrando o número Fibonacci
    fb_n2 = ((1+2*h)*(b0-a0))/tol
    n=1
    fb = [1,1]
    while fb_n2 > fb[-1]:
      fb.append(fb[-1]+fb[-2])
      n+=1
      if n > 1000:
        raise RuntimeError("Limite de iterações excedido.")
    if verbose:
      print("### Encontrando o número Fibonnaci ###")
      print(f"FB_n+1 = {fb_n2}")
      print(f"Len(Fb):{len(fb)} Fb: {fb}")
      print(f"n={n}")
      print("---------------------------------")

    # Definir y e z inicial
    a = np.zeros(n+1)
    b = np.zeros(n+1)
    y = np.zeros(n+1)
    z = np.zeros(n+1)
    iter = n

    # Definição do intervalo inicials
    a[0] = a0
    b[0] = b0
    historico = [b0 - a0]
    fbn = np.array(fb)
    rho = 1 - fbn[n-1]/fbn[n]
    y[0] = a[0] + rho*(b[0]-a[0])
    z[0] = b[0] - rho*(b[0]-a[0])
    n -= 1

    # Calcula o f(y) e f(z)
    fy = f(y[0])
    fz = f(z[0])
    if verbose:
      print(f"\nInicial n={n}")
      print(a[0], b[0], y[0], z[0])
      print(fy, fz)

    # Processo iterativo de validação do intervalo
    for i in range(iter):
      if verbose:
        print(f"\nIteração: {i+1}")
      if n == 1:
        # Pontos coincidentes
        x_m = (a[i] + b[i])/2

        # Perturbação relativa ao intervalo
        delta = h * (b[i] - a[i])

        y_final = x_m - delta
        z_final = x_m + delta

        if f(y_final) >= f(z_final):
            a_final = y_final
            b_final = b[i]
            historico.append(b_final - a_final)
        else:
            a_final = a[i]
            b_final = z_final
            historico.append(b_final - a_final)

        # Resultado final
        x_m = (a_final + b_final) / 2
        e = b_final - a_final
        convergiu = (e<=tol)
        if verbose:
          if convergiu:
            print("Convergiu!!!")
          else:
            print("Não convergiu!!!")
          print(f"Razão final de Fibonacci atingida")
          print(f"Intervalo final: [{a_final}, {b_final}]")
          print(f"Comprimento (L): {e}")
          print(f"rho={rho}")
          print(f"Estimativa do minimizador: {x_m}")
          print(f"f(x_m): {f(x_m)}")
        return x_m, historico, convergiu

      else:
        if (fy >= fz):
          a[i+1] = y[i]
          b[i+1] = b[i]
          historico.append(b[i+1] - a[i+1])
          y[i+1] = z[i]
          fy = fz
          rho = 1 - (fbn[n-1]/fbn[n])
          z[i+1] = b[i+1] - rho*(b[i+1]-a[i+1])
          fz = f(z[i+1])
          e = b[i]-a[i]
          if verbose:
            print(f"ε : {e}")
            print(f"a:{a[i+1]} até b:{b[i+1]}")
            print(f"y:{y[i+1]} até z:{z[i+1]}")
            print(f"f(y):{fy} e f(z):{fz}")
            print(f"rho={rho} - n={n}")
          n -= 1

        else:
          a[i+1] = a[i]
          b[i+1] = z[i]
          historico.append(b[i+1] - a[i+1])
          z[i+1] = y[i]
          fz = fy
          rho = 1 - (fbn[n-1]/fbn[n])
          y[i+1] = a[i+1] + rho*(b[i+1]-a[i+1])
          fy = f(y[i+1])
          e = b[i]-a[i]
          if verbose:
            print(f"ε : {e}")
            print(f"a:{a[i+1]} até b:{b[i+1]}")
            print(f"y:{y[i+1]} até z:{z[i+1]}")
            print(f"f(y):{fy} e f(z):{fz}")
            print(f"rho={rho} - n={n}")
          n -= 1

def secao_aurea_adaptativa(f, bilateral=False, passo=1., tol=1e-11):
    """Delimita um intervalo de descida a partir de zero e aplica seção áurea."""
    origem = f(0.)
    for _ in range(48):
        candidatos = (passo, -passo) if bilateral else (passo,)
        meio, valor = min(((t, f(t)) for t in candidatos), key=lambda item: item[1])
        if valor < origem:
            break
        passo *= .5
    else:
        return 0., [], True

    esquerda, direita = 0., 2 * meio
    for _ in range(20):
        novo_valor = f(direita)
        if novo_valor >= valor:
            break
        esquerda, meio, valor = meio, direita, novo_valor
        direita *= 2

    # A redução a partir de um ponto finito também serve para barreiras
    # cujo domínio corta um dos lados do intervalo.
    a, b = sorted((esquerda, direita))
    alpha, historico, convergiu = metodo_secao_aurea(a, b, 100, tol, f)
    melhor = alpha if f(alpha) < valor else meio
    return melhor, historico, convergiu
