# Otimização da correção espacial de campos CFD por PINNs

Trabalho de Otimização Clássica do PPGMO/UFCAT. O projeto ajusta a intensidade de uma correção de velocidade prevista por uma PINN previamente treinada para o escoamento sobre um degrau (*backward-facing step*, BFS) a $Re_h=5100$. O ajuste combina três objetivos normalizados pelo erro da malha grossa (*Coarse*).

- Erro quadrático da velocidade frente à simulação RANS em malha fina (*Fine*).
- Erro quadrático do resíduo de continuidade.
- Erro quadrático frente aos perfis de simulação numérica direta (DNS).

A calibração DNS usa $x/h=-3,6,15$. As estações $x/h=4,10,19$ ficam reservadas para avaliar a correção no mesmo escoamento.

**Artigo** · [PDF revisado](docs/Artigo_latex/main.pdf) · [Fonte LaTeX](docs/Artigo_latex/main.tex) · [Instruções de compilação](docs/Artigo_latex/README.md)

## Experimentos

| Etapa | O que faz |
|---|---|
| [EXP-00 · Preparação dos dados](notebooks/exp00_discovery.ipynb) | Alinha os campos CFD e as previsões neurais e prepara os perfis DNS. |
| [EXP-01 · Correção uniforme](notebooks/exp01_global_uniform.ipynb) | Ajusta uma intensidade única para o domínio e avalia 231 combinações de pesos. |
| [EXP-02 · Correção espacial](notebooks/exp02_spatial_correction.ipynb) | Ajusta cinco intensidades em $x/h=-3,0,4,10,19$, com interpolação linear entre os nós. |
| [EXP-03 · Benchmark de otimização](notebooks/exp03_optimizer_benchmark.ipynb) | Compara Powell, BFGS, algoritmo genético real, recozimento simulado e vagalumes com uma referência quadrática certificada por conjuntos ativos. |

Os EXP-01 a EXP-03 partem dos [campos exportados](data/exp00/bfs_fields.parquet) e dos [perfis DNS alinhados](data/dns/profiles_comparative.csv). Para regenerar essas entradas no EXP-00, é preciso ter as previsões originais de PINN e MLP e apontar o notebook para os arquivos locais.

## Reprodução

Execute os comandos na raiz do projeto com Python 3.10 e o gerenciador [uv](https://docs.astral.sh/uv/).

~~~bash
uv sync --locked --inexact
.venv/bin/python -m unittest discover -s tests -v
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  -m pinn_optimization.benchmark --stage all --out results/exp03_repro
~~~

O comando grava a reprodução em um diretório separado. As etapas também podem ser chamadas individualmente, na ordem `baseline`, `pilot`, `main`, `sensitivity` e `report`, com o mesmo `--out`. A [configuração](configs/exp03.json) define pesos, sementes, orçamento e parâmetros dos métodos. O [roteiro do EXP-03](docs/EXP-03_Benchmark_Metodos_Otimizacao.md) detalha o protocolo.

Para abrir os notebooks com JupyterLab, execute `uv run --locked --with jupyterlab jupyter lab` na raiz. O notebook do EXP-03 lê os resultados de `results/exp03` por padrão.

## Resultados do EXP-03

Em 450 execuções principais, BFGS, Powell e algoritmo genético atingiram o alvo $F-F_{\mathrm{ref}}\le10^{-6}$ em todas as suas execuções. BFGS teve o menor custo mediano, com 21 a 30 avaliações da função por cenário e contagem separada de gradientes. Com pesos iguais para DNS e continuidade, a correção espacial reduziu o objetivo ponderado em **2,84%** e o MSE no DNS reservado em **4,45%** frente à correção uniforme, com aumento do erro frente à Fine.

- [Resumo por método e cenário](results/exp03/summary.csv) e [execuções individuais](results/exp03/runs.csv)
- [Referência certificada](results/exp03/reference.csv) e [proveniência](results/exp03/metadata.json)
- [Sensibilidade](results/exp03/sensitivity_summary.csv) e [curvas de convergência](results/exp03/figures/)
- [Validação DNS](results/exp03/physical_validation.csv) e [cobertura de Pareto](results/exp03/pareto_coverage.csv)

Os tempos medem o ajuste quadrático reduzido. A validação se limita ao BFS no Reynolds estudado.

## Código

- [`src/pinn_optimization/`](src/pinn_optimization/) reúne os operadores dos campos, a formulação dos objetivos e a CLI do benchmark.
- [`src/classical_methods/`](src/classical_methods/) e [`src/heuristic_methods/`](src/heuristic_methods/) contêm as implementações dos métodos.
- [`tests/`](tests/) verifica a referência quadrática, os limites e os contadores dos métodos.
