# Newton com conjunto ativo no EXP-03

Esta rodada adiciona 90 execuções escalares de Newton às 450 execuções
principais arquivadas em `results/exp03`. Os três pilotos e as 90
repetições pareadas de BFGS para medir tempo estão fora dessa contagem.
A montagem e o teste de definitude positiva da Hessiana ocorreram uma
vez por cenário e foram medidos separadamente. Os tempos de Newton e
BFGS incluem a instrumentação e foram obtidos no mesmo ambiente,
alternando a ordem por semente. A repetição do BFGS confirmou os
contadores e o sucesso de todas as execuções originais.

## Reprodução

Da raiz do repositório, execute os testes e grave uma rodada separada.

```bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv/bin/python -m pinn_optimization.exp03_newton \
  --config configs/exp03_newton.json --out results/exp03_newton_repro
```

`metadata.json` registra configuração, revisão, ambiente e hashes.
`main.csv`, `pilot.csv`, `newton_steps.csv`, `histories.csv` e
`improvements.csv` permitem rastrear cada execução de Newton.
`bfgs_timing.csv` reúne as medições pareadas e confere os contadores
históricos. `curvature.csv` registra autovalores extremos, posto,
condicionamento, certificado e preparação de cada cenário.

O artigo da disciplina incorpora `desempenho_disciplina.tex` e
`validacao_disciplina.tex` no diretório `tabelas`, e
`lambda_axial_disciplina.pdf` no diretório `figures`. Para compilar,
execute em `docs/Artigo_latex`.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error artigo_otimizacao_disciplina.tex
```

## Conferência

- Newton atingiu o alvo nos 90 pontos iniciais. O resíduo projetado
  máximo e a maior diferença absoluta frente à referência ficaram
  abaixo de 3 × 10⁻¹⁶. As medianas de avaliações de função
  até o alvo foram 5, 4 e 2 em S1, S2 e S3. BFGS precisou de 18,
  16,5 e 25 avaliações, respectivamente.
- A seleção por objetivo escalar, método e semente preservou os
  representantes originais. A tabela física e a Figura 2 usam BFGS
  com sementes 10 e 7 em S1 e S2, e Powell com semente 4 em S3.
  `representative_audit.csv` registra as diferenças frente ao WS-231.
- Para os representantes, os três erros foram recalculados a partir
  dos campos em precisão dupla e comparados à avaliação reduzida com
  tolerâncias absoluta de 10⁻¹¹ e relativa de 10⁻⁹.
  As estações reservadas foram avaliadas após a seleção. A inclusão
  de Newton preservou os ganhos físicos arredondados de S1–S3.
- A revisão P0, com cinco métodos, está arquivada junto ao PDF final.
  O EXP-04 e o artigo completo foram preservados. Gradiente projetado
  como método independente ficou para trabalho futuro.
