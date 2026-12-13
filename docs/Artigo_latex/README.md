# Versão revisada do artigo EXP-03

A versão final está em [main.tex](main.tex) e [main.pdf](main.pdf). O
cabeçalho institucional e a estrutura são os do template da disciplina.
A revisão segue a [nota de revisão](../NOTA_REVISAO_EXP03_ARTIGO.md).
A [versão de 12/12/2026](../EXP-03_Artigo.pdf) fica disponível para comparação.

## Reproduzir a revisão

Na raiz do repositório, execute o pós-processamento dos resultados
existentes. O script confere os hashes das fontes congeladas e verifica o
primeiro ponto em que cada execução atingiu o alvo. As saídas são as
tabelas LaTeX e quatro figuras na pasta do artigo.

~~~bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/Artigo_latex/gerar_elementos.py
cd docs/Artigo_latex
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
~~~

## Proveniência

- A execução está registrada em [metadata.json](../../results/exp03/metadata.json), com configuração, ambiente, commit de base e SHA-256 dos dados e fontes. Os arquivos do EXP-03 estavam na árvore de trabalho. O repositório local carece de URL remota e de um commit ou tag que inclua a versão integral dos resultados. O artigo identifica o commit de base e o registro dos arquivos efetivamente usados.
- A referência de Borges, Moura Jr. e Vedovotto foi conferida na versão local do manuscrito ETEME 2026, que fundamenta a abordagem em outro Reynolds. A identificação bibliográfica segue a versão local.
- O ganho reservado em S3 é 0,32% com a precisão integral dos CSVs. O valor de 0,33% da nota era uma aproximação calculada sobre valores arredondados. A diferença histórica do EXP-01 continua registrada sem atribuição de causa.
