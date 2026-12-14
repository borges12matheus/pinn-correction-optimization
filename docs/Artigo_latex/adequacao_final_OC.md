# Conferência do trabalho final de Otimização Clássica

A conferência usa o [roteiro local](../roteiro_adequacao_final_OC.md) e a
paginação do [PDF revisado](artigo_otimizacao_disciplina.pdf). Os dois
PDFs de avaliação citados no roteiro não foram encontrados na árvore do
projeto. A versão extensa [main.tex](main.tex) serviu de apoio para
localizar os históricos, a sensibilidade e o protocolo.

| Exigência descrita no roteiro | Páginas | Evidência |
|---|---:|---|
| Estrutura editorial e identificação institucional | 1–4 | Cabeçalho, cinco palavras-chave, siglas na primeira ocorrência, roteiro das seções e distinção entre a malha refinada e a DNS. As Figuras 1–4 trazem a fonte. |
| Orientação 3 · Métodos clássicos | 4–6 | Direções, passos viáveis, atualização de Powell, Armijo e salvaguardas do BFGS, sistema reduzido e mudanças do conjunto ativo em Newton. A Tabela 3 distingue as paradas internas. |
| Orientação 4 · Heurísticas e meta-heurísticas | 5–6, 13–14 | Inspiração, operadores e valores da configuração principal na Tabela 2 e pseudocódigos do AG, SA, FA e NSGA-II no Apêndice B. |
| Orientação 5 · Implementação | 5–7 | Módulos, dependências, ambientes histórico e pareado, álgebra linear, redução QR e certificado independente. A RAM das máquinas permanece sem comprovação documental. |
| Orientação 6.1 · Desempenho | 8–9 | A Tabela 5 preserva custo, sucesso e tempos. A Tabela 6 acrescenta \(n\), mínimo, média, desvio padrão amostral e iterações medianas com base nas 540 execuções. |
| Orientação 6.2 · Convergência e robustez | 9–11 | A Figura 3 usa iterações registradas em S1. A Tabela 7 compara os 30 pontos iniciais pareados. A Tabela 8 recupera 150 ensaios de sensibilidade com AG, SA e FA. O texto descreve também os seis diagnósticos clássicos suplementares. |
| Validação física e comparação multiobjetivo | 7–8, 11–12 | A Tabela 4 preserva a referência uniforme dos 4,45% de S2, o menor erro reservado da PINN integral e o aumento do erro Fine. O EXP-04 permanece complementar, com orçamento vetorial próprio e arquivo observacional separado da população. |
| Conclusões e trabalhos futuros | 12–13 | Recomendação de Newton com Hessiana exata, comparação de custo sem derivadas com Powell e extensão para outros números de Reynolds e parametrizações. |
| Apêndice A · Códigos e reprodução | 13 | Configurações, fontes, resultados, dependências e comandos reunidos no [README](README.md). A modalidade prevista para a entrega é um link, ainda pendente de publicação e conferência de acesso à versão correspondente ao PDF. |

## Auditoria e reprodução

- A amostra principal reúne 450 execuções históricas e 90 de Newton,
  com 30 sementes em cada um dos 18 grupos. Os 45 pilotos históricos,
  os três pilotos de Newton, as 90 repetições pareadas de BFGS, as
  156 execuções de sensibilidade e o EXP-04 foram excluídos dessa
  contagem. As 540 execuções principais devolveram objetivo finito.
  O pós-processamento recalcula o objetivo no ponto devolvido,
  confere o primeiro alcance do alvo e lê os contadores registrados.
- Os dados exportados, a configuração congelada e as fontes dos
  otimizadores conferem com os registros. Os notebooks do EXP-00 e
  EXP-01 e o módulo \`global_uniform.py\` têm revisões posteriores ao
  registro histórico do EXP-03. Na repetição com os arquivos atuais,
  os pontos, objetivos e contadores comparados em cada execução
  principal e de sensibilidade coincidiram com o arquivo histórico.
  Os blocos reduzidos e as escalas arquivados coincidem entre EXP-03
  e EXP-04. A figura nova usa os históricos arquivados.
- O notebook exploratório
  [EXP-02](../../notebooks/exp02_spatial_correction.ipynb)
  contém uma chamada a \`scipy.optimize.lsq_linear\`. No EXP-03 e no
  EXP-04, os problemas foram remontados dos campos exportados, e as
  referências e soluções apresentadas foram recalculadas pelos
  módulos do projeto. SciPy fornece triangulação e interpolação
  nesses experimentos. A inspeção verifica as chamadas utilizadas,
  e a confirmação de autoria dos códigos cabe ao discente.
- EXP-03, Newton/BFGS e EXP-04 foram executados em uma cópia separada
  dos arquivos com o ambiente Python local. As execuções, contadores
  e valores físicos comparados dos experimentos escalares coincidiram
  com os registros. No EXP-04, os indicadores IGD+ das duas
  referências e os valores da validação física também coincidiram.
  O PDF usa os tempos arquivados.
- Os 18 testes locais passaram. A compilação concluiu sem referências
  indefinidas ou caixas excedentes, e as 14 páginas foram revisadas.
  A cópia anterior dos fontes, configurações, resultados e PDF foi
  preservada em \`/tmp/adequacao-oc.Icq18d\`.

A versão revisada está disponível localmente. A entrega depende da
disponibilização dos códigos e da conferência de acesso. A capacidade
de RAM dos ambientes históricos ainda precisa de registro, e a
confirmação de autoria permanece a cargo do discente.
