# Artigo de Otimização Clássica

**Otimização multiobjetivo da correção espacial de campos de velocidade por redes neurais informadas pela física** · [PDF da disciplina](artigo_otimizacao_disciplina.pdf) · [Fonte LaTeX](artigo_otimizacao_disciplina.tex)

## Contexto e problema

No escoamento bidimensional sobre um degrau descendente (BFS), a expansão separa o escoamento e produz uma região de recirculação antes do recolamento. O artigo investiga se, nesse caso a número de Reynolds 5100, vale a pena variar ao longo do domínio a fração da correção de velocidade fornecida por uma rede neural informada pela física (PINN) já treinada.

A análise e a definição do problema partiram de duas perguntas.

1. Em quais condições variar a intensidade da correção melhora o compromisso entre fidelidade à malha refinada, continuidade e concordância com a simulação numérica direta (DNS)?
2. Quanto esforço computacional os métodos de otimização exigem e com que precisão resolvem o problema?

O ajuste escolhe cinco intensidades em nós axiais, com interpolação linear entre eles. Os três erros medem aspectos distintos do campo corrigido. A malha refinada fornece uma referência numérica de discretização, a divergência discreta mede o resíduo de continuidade e os perfis DNS avaliam a concordância com velocidades de referência em estações específicas. Os perfis de calibração e os reservados para avaliação pertencem ao mesmo escoamento.

## Organização do artigo

A introdução apresenta o caso físico, as perguntas e a sequência experimental. A revisão da literatura e a formulação descrevem a geometria, a parametrização axial, os três erros e a estrutura quadrática convexa do problema escalar. Em seguida, o artigo apresenta os métodos clássicos, as heurísticas e meta-heurísticas e o protocolo usado para certificar referências e medir desempenho. Os resultados discutem primeiro o efeito físico da correção, depois custo, convergência e robustez e, por fim, as aproximações da fronteira de Pareto. Os apêndices reúnem as instruções de reprodução e os pseudocódigos das meta-heurísticas.

| Etapa | Papel na investigação |
| --- | --- |
| EXP-00 | Alinha os campos de velocidade e prepara os perfis DNS usados nas etapas seguintes. [Notebook](../../notebooks/exp00_discovery.ipynb) |
| EXP-01 | Ajusta uma intensidade única para todo o domínio e estabelece a referência uniforme. [Notebook](../../notebooks/exp01_global_uniform.ipynb) |
| EXP-02 | Permite variar a intensidade em cinco nós e avalia o efeito físico da modulação espacial. [Notebook](../../notebooks/exp02_spatial_correction.ipynb) |
| EXP-03 | Compara os métodos em três cenários com pesos fixos e uma referência escalar certificada. As 540 execuções principais incluem a rodada de Newton com conjunto ativo. [Resultados originais](../../results/exp03/) · [Rodada de Newton](../../results/exp03_newton/) |
| EXP-04 | Compara as aproximações da fronteira multiobjetivo obtidas por soma ponderada e por busca vetorial direta com NSGA-II. [Resultados](../../results/exp04/) |

## Compilar a partir dos resultados arquivados

O ambiente registrado usa Python 3.10.20 e as dependências fixadas em [uv.lock](../../uv.lock). A compilação requer uma distribuição TeX com `latexmk`, pdfLaTeX, Babel para português do Brasil, PGF/TikZ, Booktabs e siunitx.

Na raiz do repositório, instale as dependências e execute o [pós-processamento do artigo](gerar_elementos_disciplina.py). O script confere dados e configurações, recompõe as tabelas de desempenho e de Pareto, gera a figura de convergência e reúne os elementos da validação física e da análise multiobjetivo a partir dos resultados arquivados.

~~~bash
uv sync --locked --inexact
.venv/bin/python -m unittest discover -s tests -v
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  -m docs.Artigo_latex.gerar_elementos_disciplina
cd docs/Artigo_latex
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  artigo_otimizacao_disciplina.tex
~~~

## Reexecutar os experimentos

A reprodução começa com os [campos exportados no EXP-00](../../data/exp00/bfs_fields.parquet) e os [perfis DNS alinhados](../../data/dns/profiles_comparative.csv). A preparação a partir dos dados originais está no [notebook do EXP-00](../../notebooks/exp00_discovery.ipynb) e no [README do projeto](../../README.md).

Execute os comandos abaixo na raiz do repositório. Eles gravam em diretórios separados. A rodada de Newton e o EXP-04 usam a base congelada em `results/exp03`. As tabelas e os tempos apresentados no artigo vêm dos resultados arquivados.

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

Os metadados registram as configurações resolvidas, o ambiente, a revisão e os hashes das fontes e entradas. [EXP-03](../../results/exp03/metadata.json) · [Rodada de Newton](../../results/exp03_newton/metadata.json) · [EXP-04](../../results/exp04/metadata.json)
