# Otimização multiobjetivo da correção espacial de campos de velocidade por PINNs

Trabalho de Otimização Clássica do Programa de Pós-Graduação em Modelagem e Otimização da Universidade Federal de Catalão (PPGMO/UFCAT). A investigação parte de duas perguntas. Em quais condições variar a intensidade da correção ao longo do escoamento melhora o compromisso entre fidelidade numérica e consistência física? Quanto esforço os diferentes métodos de otimização exigem para encontrar boas soluções?

**Artigo da disciplina** · [PDF](docs/Artigo_latex/artigo_otimizacao_disciplina.pdf) · [Fonte LaTeX](docs/Artigo_latex/artigo_otimizacao_disciplina.tex) · [Organização e compilação](docs/Artigo_latex/README.md)

**Repositório principal da pesquisa** · [bfs-physics-informed-learning](https://github.com/borges12matheus/bfs-physics-informed-learning)

## Problema

O caso estudado é um escoamento bidimensional sobre um degrau descendente (*backward-facing step*, BFS) a $Re_h=5100$. A rede neural informada pela física (PINN) já foi treinada. A otimização escolhe quanto de sua correção de velocidade aplicar em cinco nós axiais, com interpolação linear entre eles. Cinco intensidades iguais recuperam a correção uniforme.

O ajuste usa três erros, cada um normalizado pelo valor na malha grossa (*Coarse*).

- Erro quadrático vetorial frente à solução em malha refinada (*Fine*).
- Média do quadrado da divergência discreta, usada como resíduo de continuidade.
- Erro quadrático frente aos perfis de simulação numérica direta (DNS).

A calibração DNS usa as estações $x/h=-3,6,15$. As estações $x/h=4,10,19$ ficam reservadas para avaliar a correção no mesmo escoamento.

## Experimentos

| Etapa | Papel na investigação | Material |
| --- | --- | --- |
| EXP-00 · Preparação dos dados | Alinha os campos de velocidade e prepara os perfis DNS. | [Notebook](notebooks/exp00_discovery.ipynb) |
| EXP-01 · Correção uniforme | Ajusta uma intensidade para todo o domínio e estabelece a referência uniforme. | [Notebook](notebooks/exp01_global_uniform.ipynb) |
| EXP-02 · Correção espacial | Ajusta intensidades nos nós $x/h=-3,0,4,10,19$ para avaliar o efeito da modulação axial. | [Notebook](notebooks/exp02_spatial_correction.ipynb) |
| EXP-03 · Comparação escalar | Compara Powell, BFGS, Newton com conjunto ativo, algoritmo genético real, recozimento simulado e vagalumes em três cenários com pesos fixos e ótimo certificado. | [Notebook da rodada original](notebooks/exp03_optimizer_benchmark.ipynb) · [Rodada de Newton](results/exp03_newton/README.md) |
| EXP-04 · Comparação multiobjetivo | Compara aproximações da fronteira de Pareto obtidas por soma ponderada e por otimização vetorial direta com NSGA-II. | [Notebook](notebooks/exp04_multiobjective_comparison.ipynb) · [Resultados](results/exp04/) |

## Resultados

- **Correção espacial.** Ao priorizar continuidade e DNS em S2, a correção espacial reduziu o objetivo ponderado em **2,84%** e o erro quadrático médio DNS reservado em **4,45%** frente à correção uniforme otimizada. O erro frente à malha Fine aumentou, e a PINN integral manteve um erro DNS reservado ligeiramente menor. [Validação física](results/exp03_newton/physical_validation.csv)
- **EXP-03.** As **540 execuções principais** incluem as 450 originais e 90 de Newton. Newton atingiu o alvo nas 90 execuções, com medianas de **5, 4 e 2** avaliações do objetivo em S1, S2 e S3. BFGS atingiu o mesmo alvo com medianas de **18, 16,5 e 25**. Os tempos da comparação pareada medem somente o ajuste quadrático reduzido. [Resumo por cenário e método](results/exp03_newton/summary.csv) · [Execuções principais](results/exp03_newton/runs_combined.csv)
- **EXP-04.** Sob 20.000 avaliações vetoriais, o arquivo de pontos não dominados da soma ponderada com BFGS obteve IGD+ de **0,000537** contra a referência densa. Para o NSGA-II, as medianas em 30 sementes foram **0,002667** no arquivo e **0,018380** na frente da população final. A ordem entre a grade certificada de 231 pesos e o arquivo do NSGA-II variou com a reamostragem da referência. [Métricas resumidas](results/exp04/metrics_summary.csv) · [Figuras](results/exp04/figures/)

## Reprodução

Na raiz do repositório, prepare o ambiente com Python 3.10 e [uv](https://docs.astral.sh/uv/).

~~~bash
uv sync --locked --inexact
.venv/bin/python -m unittest discover -s tests -v
~~~

Para repetir as rodadas escalares e multiobjetivo, execute os comandos abaixo. Eles gravam as novas saídas em diretórios separados. A rodada de Newton e o EXP-04 partem da base congelada em `results/exp03`.

~~~bash
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pinn_optimization.benchmark \
  --stage all --config configs/exp03.json --out results/exp03_repro
.venv/bin/python -m pinn_optimization.exp03_newton \
  --config configs/exp03_newton.json --out results/exp03_newton_repro
.venv/bin/python -m pinn_optimization.exp04_benchmark \
  --stage all --config configs/exp04.json --out results/exp04_repro
~~~

As rodadas usam os [campos exportados](data/exp00/bfs_fields.parquet) e os [perfis DNS alinhados](data/dns/profiles_comparative.csv). Para regenerar essas entradas no EXP-00, aponte o notebook de preparação para os dados e as previsões neurais originais. Para abrir os notebooks, execute `uv run --locked --with jupyterlab jupyter lab` na raiz.

A compilação do artigo usa os resultados arquivados. As dependências LaTeX e os comandos de pós-processamento e compilação estão no [README do artigo](docs/Artigo_latex/README.md).

## Organização do repositório

- [`notebooks/`](notebooks/) apresenta as etapas experimentais e os resultados.
- [`configs/`](configs/) define cenários, orçamentos e parâmetros das rodadas.
- [`src/pinn_optimization/`](src/pinn_optimization/) reúne os operadores físicos, a formulação e as interfaces de execução. Os otimizadores ficam em [`src/classical_methods/`](src/classical_methods/) e [`src/heuristic_methods/`](src/heuristic_methods/).
- [`results/`](results/) reúne resultados, figuras e metadados das execuções.
- [`tests/`](tests/) verifica a formulação quadrática, os otimizadores e as métricas de Pareto.

## Autor e contato

Matheus da Silva Borges · [matheussilva.borges@discente.ufcat.edu.br](mailto:matheussilva.borges@discente.ufcat.edu.br)
