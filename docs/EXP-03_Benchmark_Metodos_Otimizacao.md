# EXP-03 — Benchmark comparativo de métodos de otimização

**Projeto:** Otimização multiobjetivo da correção espacial de campos CFD por PINNs  
**Data:** 12/12/2026  
**Status:** etapas P0–P6 executadas no workspace. Veja a seção 15 para reprodução e resultados.  
**Dependências:** EXP-01 (correção global uniforme) e EXP-02 (correção espacial axial)  
**Finalidade:** trabalho final de Otimização Clássica — PPGMO/UFCAT

## 1. Contexto e objetivo

Investigar o desempenho de métodos clássicos e meta-heurísticos na determinação da intensidade espacial ótima de uma correção neural previamente treinada para o escoamento backward-facing step (BFS). O EXP-03 não envolve novo treinamento da PINN, geração de CFD ou alteração da parametrização espacial.

### 1.1 Consolidado experimental

| Experimento | Formulação | Resultado registrado |
|---|---|---|
| EXP-01 | Intensidade uniforme, uma variável | Quadrática convexa; solução analítica e verificação em grade; 231 pesos |
| EXP-02 | Interpolação linear axial, cinco variáveis | Mínimos quadrados limitados; 231 pesos; melhora do compromisso agregado |

Resultados históricos reportados na análise dos notebooks (arredondados; conferir com os artefatos originais antes de publicar):

| Cenário | F uniforme | F espacial | Ganho relativo |
|---|---:|---:|---:|
| Pesos iguais | 0,366505 | 0,358609 | 2,15% |
| DNS + continuidade | 0,544795 | 0,529307 | 2,84% |

A correção espacial preservou aproximadamente a fidelidade DNS de teste da PINN integral e melhorou a continuidade, mas sacrificou parte da fidelidade Fine. Os dados reservados pertencem ao mesmo escoamento; não demonstram generalização para outros Reynolds. Os ganhos em F são comparáveis somente dentro de uma mesma combinação de pesos.

### 1.2 Perguntas de investigação

- Qual método encontra soluções mais próximas do ótimo quadrático restrito?
- Qual apresenta menor esforço computacional e melhor robustez a inicializações ou hiperparâmetros?
- A solução encontrada preserva os ganhos físicos e numéricos observados no EXP-02?

Hipótese: métodos clássicos tendem a ser mais eficientes neste problema convexo de baixa dimensão. A hipótese deverá ser testada, não assumida.

## 2. Requisitos obrigatórios da disciplina

Fonte: `main(3).pdf`, Template para o Trabalho Final de Otimização Clássica, seções 3–7 e apêndice.

- [x] Implementar integralmente pelo discente pelo menos dois métodos clássicos.
- [x] Implementar integralmente pelo discente pelo menos três métodos heurísticos.
- [x] Descrever princípios, atualizações, busca unidimensional quando aplicável e critérios de parada.
- [x] Apresentar pseudocódigos e hiperparâmetros das meta-heurísticas.
- [x] Comparar valor ótimo, iterações, avaliações da função e tempo.
- [x] Apresentar curvas de convergência por iteração.
- [x] Analisar condições iniciais, sensibilidade a hiperparâmetros, média e desvio padrão de múltiplas execuções.
- [x] Registrar ambiente computacional e disponibilizar códigos completos executáveis.

**Restrição:** não utilizar `scipy.optimize` ou outras bibliotecas prontas de otimização nos algoritmos submetidos. O BVLS do EXP-02 é um resultado histórico de desenvolvimento, não um dos métodos exigidos. Consultar o professor antes de incluí-lo como referência externa no artigo. A referência oficial proposta abaixo é implementada pelo discente. NumPy para álgebra linear não é um solver pronto de otimização.

## 3. Congelamento dos experimentos anteriores

### 3.1 Fontes efetivamente utilizadas nos notebooks

- `exp01_global_uniform.ipynb`;
- `exp02_spatial_correction.ipynb`;
- `data/exp00/bfs_fields.parquet`;
- `data/dns/profiles_comparative.csv`;
- módulo `pinn_optimization.global_uniform`.

O EXP-02 utiliza H = U0 = 1 para os campos exportados, nós `[-3, 0, 4, 10, 19]`, DNS de calibração `[-3, 6, 15]` e DNS reservado `[4, 10, 19]`. Manter as escalas e a interpretação adimensional do notebook; verificar metadados de origem.

### 3.2 Checklist de congelamento

- [x] Registrar commit, versão dos dados, caso BFS/Re, checkpoint da PINN, seed e dependências.
- [x] Preservar notebooks e resultados anteriores sem sobrescrita.
- [x] Reproduzir os cenários selecionados com os mesmos operadores e máscaras.
- [x] Investigar a discrepância histórica do EXP-01 antes de afirmar reprodução exata; documentar eventual diferença de operador/dados.
- [x] Exportar escalas coarse, blocos reduzidos QR, pesos, nós e resultados de referência.
- [x] Confirmar que nenhuma informação DNS reservada é usada na escolha dos pesos, ajuste ou hiperparâmetros.

**Aceitação:** baseline versionado e diferenças documentadas; nenhuma alteração silenciosa nos dados ou objetivos.

## 4. Formulação matemática congelada

Seja $\Delta\mathbf U=\mathbf U_{PINN}-\mathbf U_{coarse}$. A correção espacial é

$$
\mathbf U_{\theta}=\mathbf U_{coarse}+\lambda(x/H)\Delta\mathbf U,\qquad
\lambda(x/H)=\sum_{j=1}^{5}\theta_j B_j(x/H),\qquad 0\leq\theta_j\leq1.
$$

As funções $B_j$ são as bases lineares por partes nos cinco nós do EXP-02. O caso uniforme é recuperado com $\theta=\lambda\mathbf 1$.

Objetivos: MSE vetorial Fine, média da divergência ao quadrado e erro DNS por quadratura dos perfis de calibração, com as mesmas ponderações do EXP-02. Cada bloco residual incorpora sua ponderação amostral:

$$
E_i(\theta)=\|A_i\theta+r_i\|_2^2,\qquad S_i=E_i(0)>0,\qquad \widehat E_i=E_i/S_i.
$$

$$
F(\theta;w)=\sum_i w_i\widehat E_i(\theta),\qquad w_i\geq0,\quad \sum_iw_i=1.
$$

Na continuidade, manter o operador discreto aplicado a cada incremento $B_j\Delta\mathbf U$ e à coarse, incluindo estênceis que cruzam nós. Não substituir por uma simples interpolação das divergências. O EXP-02 registra 49.869 pontos válidos na máscara comum.

### 4.1 Forma quadrática e derivadas

$$
Q=\sum_i\frac{w_i}{S_i}A_i^TA_i,\quad b=2\sum_i\frac{w_i}{S_i}A_i^Tr_i,\quad c=\sum_i\frac{w_i}{S_i}r_i^Tr_i=1.
$$

$$
F=\theta^TQ\theta+b^T\theta+c,\qquad g=2Q\theta+b,\qquad H_F=2Q.
$$

A matriz Q é semidefinida positiva; unicidade depende de seu posto. Registrar autovalores, posto e condicionamento por cenário. Não pressupor convexidade estrita para DNS isolado.

A implementação pode construir Q, b e c diretamente dos blocos QR já normalizados, **sem dividir novamente por S_i**. Todos os métodos devem utilizar a mesma função escalar e precisão numérica.

### 4.2 Interface sugerida

```python
class QuadraticProblem:
    def objective(self, theta): ...
    def gradient(self, theta): ...
    def hessian(self): ...
    def individual_errors(self, theta): ...
```

- [x] Validar F(0)=1, F(1) equivalente à PINN integral.
- [x] Validar vetores uniformes 0, 0.5, 1 e pelo menos 20 vetores aleatórios contra os resíduos QR e avaliação direta.
- [x] Verificar gradiente por diferenças finitas em pontos interiores.
- [x] Verificar simetria e semidefinição positiva de Q dentro da tolerância numérica.

Tolerância inicial sugerida para equivalência de F: `atol=1e-10, rtol=1e-8`; justificar alterações.

## 5. Referência própria: enumeração de conjuntos ativos

Para cinco variáveis, enumerar as 243 configurações de cada coordenada: livre, fixada em 0 ou fixada em 1. Esta referência não substitui os cinco algoritmos exigidos.

Para cada configuração, separar índices livres L e ativos A. Resolver

$$
2Q_{LL}\theta_L=-b_L-2Q_{LA}\theta_A.
$$

Usar álgebra linear NumPy. Verificar viabilidade e condições KKT: gradiente zero nas livres, não negativo no limite inferior e não positivo no superior. Para bloco singular, usar mínimos quadrados lineares, verificar consistência e viabilidade; uma solução de norma mínima inviável não prova inexistência de solução no conjunto ativo. Neste caso, procurar outras configurações ou tratar explicitamente o espaço nulo. Uma solução viável que satisfaz KKT certifica ótimo global por convexidade.

Registrar F_ref, theta_ref, resíduo KKT e diagnóstico de posto. Se não houver certificado, interromper o benchmark e investigar. Não usar o BVLS como substituto silencioso.

Resíduo recomendado: $\|\theta-\Pi_{[0,1]^5}(\theta-g)\|_\infty$.

- [x] Validar referência em quadráticas sintéticas com ótimo interior e de fronteira.
- [x] Conferir F_ref <= F_uniforme + tolerância.
- [x] Recalcular os dois cenários históricos e, para resultados finais do artigo, a grade de 231 pesos com a referência própria.
- [x] Não exigir igualdade entre vetores ótimos quando houver múltiplas soluções; comparar F e KKT.

## 6. Métodos a implementar

| ID | Método | Categoria | Tratamento de restrições |
|---|---|---|---|
| M01 | Powell | Clássico, ordem zero | Busca linear limitada ao intervalo viável |
| M02 | BFGS com conjunto ativo | Clássico, quase-Newton | Direção no subespaço livre e busca viável |
| M03 | Algoritmo genético real | Meta-heurístico | Operadores limitados ou reparo explícito |
| M04 | Recozimento simulado | Meta-heurístico | Propostas viáveis por reflexão ou reparo |
| M05 | Colônia de vagalumes | Meta-heurístico | Atualizações com reparo explícito |

Reaproveitar as implementações da disciplina, generalizando para n dimensões. Não usar chamadas a solvers prontos. Se o BFGS restrito se mostrar inviável no prazo, substituir por máxima descida projetada com justificativa, mantendo dois métodos clássicos.

### 6.1 Powell

- Direções iniciais canônicas; calcular intervalo admissível de passo por coordenada.
- Implementar seção áurea para minimizar F ao longo da direção, incluindo extremos do intervalo.
- Atualizar direções conforme a variante de Powell adotada; tratar direções nulas e degeneradas.
- Registrar tolerância de busca linear, critério de parada e avaliações internas.

### 6.2 BFGS

- Usar gradiente analítico; determinar variáveis ativas conforme posição e sinal do gradiente.
- Construir direção de descida no subespaço livre; liberar coordenadas quando o sinal KKT exigir.
- Limitar o passo à caixa; busca linear própria (Armijo ou seção áurea, documentando a escolha).
- Atualizar inversa aproximada da Hessiana quando a condição de curvatura for satisfeita; reinicializar quando necessário, inclusive em mudanças de subespaço.
- Parar pelo gradiente projetado, não apenas pela norma do gradiente irrestrito.

### 6.3 Algoritmo genético

Representação real de cinco genes, seleção por torneio, cruzamento aritmético, mutação gaussiana, elitismo. Registrar população, probabilidades de cruzamento/mutação, amplitude e regra de reparo. Contabilizar cada avaliação de indivíduo.

### 6.4 Recozimento simulado

Proposta aleatória multidimensional, aceitação de Metropolis para minimização, resfriamento geométrico, melhor solução histórica. Registrar temperatura inicial/final, taxa de resfriamento, amplitude e número de propostas.

### 6.5 Vagalumes

Atratividade $\beta(r)=\beta_0 e^{-\gamma r^2}$, movimento em direção a indivíduos com menor F, componente aleatória e reparo de limites. Registrar população, alfa, beta0, gama e regra de atualização. Contabilizar todas as avaliações, inclusive dentro dos pares.

### 6.6 Contrato comum

```python
result = optimize(problem, x0=None, seed=None, config=None)
# result: theta, f_best, n_iter, n_eval_f, n_eval_grad,
#         elapsed_s, history, stop_reason, success
```

Histórico: iteração, avaliações acumuladas, melhor F até o momento, F corrente quando aplicável, tempo e viabilidade. Avaliações iniciais e buscas internas entram no orçamento; não contar diagnósticos posteriores como chamadas do algoritmo. Cada método deve retornar a melhor solução viável encontrada.

## 7. Cenários e protocolo experimental

| ID | w_fine | w_cont | w_dns |
|---|---:|---:|---:|
| S1 | 1/3 | 1/3 | 1/3 |
| S2 | 0 | 0,5 | 0,5 |
| S3 | 0 | 1 | 0 |

S1 e S2 preservam os cenários selecionados do EXP-02. S3 é proposto para testar a prioridade exclusiva à continuidade. Não escolher cenários após consultar DNS reservado.

### 7.1 Configuração inicial proposta (ajustável no piloto)

- 30 execuções por método e cenário, total de 450 execuções principais.
- Seeds 0–29; gerar e salvar 30 pontos iniciais comuns para os clássicos e SA; populações reproduzíveis para AG e FA.
- Orçamento máximo inicial de 5.000 avaliações de F por execução, incluindo inicialização; parar antes se o critério próprio for satisfeito.
- Tolerância de sucesso pós-execução: $F-F_{ref}\leq10^{-6}$ e viabilidade; registrar também KKT.
- Usar `float64`, mesma máquina e execução serial para comparação temporal; separar preparação dos dados/QR do tempo do solver.
- Não fornecer F_ref ao critério de parada principal. Registrar avaliações até atingir o alvo apenas como métrica retrospectiva.

Configuração piloto sugerida: Powell/BFGS tolerância 1e-8; AG população 30, Pc 0,8, Pm por gene 0,2, sigma 0,1; SA T0 0,1, resfriamento 0,995, amplitude 0,1; FA população 20, alfa 0,1, beta0 1, gama 1. Esses valores são propostas, não resultados calibrados. Ajustar em piloto de calibração e congelar antes das rodadas principais.

### 7.2 Sensibilidade e robustez

Além das 450 execuções, executar estudo reduzido em S1, com 10 seeds por configuração e variação de um hiperparâmetro por vez: AG população 15/30/60 e mutação 0,1/0,2/0,4; SA T0 0,03/0,1/0,3 e resfriamento 0,99/0,995/0,999; FA população 10/20/40 e alfa 0,05/0,1/0,2. Manter demais parâmetros fixos e orçamento comum. Para clássicos, analisar distribuição dos resultados por ponto inicial, incluindo zero, um e centro como casos diagnósticos adicionais.

- [x] Rodar piloto com poucas seeds e validar contadores, limites e estabilidade.
- [x] Congelar configurações e registrar qualquer alteração do protocolo.
- [x] Executar benchmark principal e estudo de sensibilidade separadamente.
- [x] Registrar falhas e paradas por orçamento sem excluir resultados desfavoráveis.

## 8. Métricas e análise

Por cenário e método: melhor/média/mediana/desvio padrão de F, gap absoluto F-F_ref, taxa de sucesso, iterações, avaliações de F e gradiente, tempo, resíduo KKT e motivo de parada. Não agregar F de pesos diferentes como se fossem a mesma função. Comparar distância a theta_ref somente quando houver unicidade comprovada.

Curvas: melhor F por iteração (obrigatório) e por avaliações acumuladas; mediana e intervalo interquartil entre execuções. Para séries de comprimentos diferentes, documentar regra de extensão do melhor valor após parada e distinguir orçamento não consumido. Mostrar também gap em escala log com piso numérico explícito.

Tabela final sugerida:

| Cenário | Método | Melhor F | Média ± DP | Gap médio | Sucesso (%) | Iterações | Aval. F | Aval. grad | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | Powell | — | — | — | — | — | — | — | — |

Usar média ou mediana identificada para iterações, avaliações e tempo. Interpretar custo das derivadas separadamente; igualdade de avaliações de F não implica igualdade de trabalho computacional.

## 9. Consolidação física e multiobjetivo

- [x] Recalcular erros individuais Fine, continuidade e DNS de calibração para soluções representativas.
- [x] Escolher solução representativa por critério prévio (menor F de calibração, com desempate determinístico); nunca pelo DNS de teste.
- [x] Avaliar DNS reservado em 4, 10 e 19, reportando erro por estação e agregado.
- [x] Comparar coarse, PINN integral, uniforme e espacial com mesmo operador e escalas.
- [x] Gerar mapas de ganho adicional de continuidade: D_global² − D_espacial² e D_PINN² − D_espacial².
- [x] Calcular dominância conjunta entre famílias global e espacial, cobertura. O hipervolume é opcional e ficou fora desta rodada. Não confundir projeções 2D com dominância 3D.
- [x] Registrar que a preservação do DNS reservado é parcialmente explicada por intensidades próximas de 1 nessas estações.

Coeficiente de fricção e recolamento: opcionais, apenas se houver dados e procedimento físico consistente. Não condicionar a conclusão da disciplina a esses experimentos. Não alegar redução de custo de inferência, generalização multi-Re ou superioridade física universal.

## 10. Implementação no repositório

- Métodos clássicos em [src/classical_methods](../src/classical_methods) e heurísticos em [src/heuristic_methods](../src/heuristic_methods).
- Operadores do EXP-02 em [exp03_data.py](../src/pinn_optimization/exp03_data.py). Interface quadrática em [quadratic_problem.py](../src/pinn_optimization/quadratic_problem.py) e certificado em [reference_active_set.py](../src/pinn_optimization/reference_active_set.py).
- Orquestração, instrumentação e relatório em [benchmark.py](../src/pinn_optimization/benchmark.py), [benchmark_solvers.py](../src/pinn_optimization/benchmark_solvers.py) e [benchmark_report.py](../src/pinn_optimization/benchmark_report.py).
- Configuração em [exp03.json](../configs/exp03.json) e análise no [notebook EXP-03](../notebooks/exp03_optimizer_benchmark.ipynb).
- Resultados em [results/exp03](../results/exp03). Os arquivos de histórico e de melhorias por avaliação são CSV comprimidos com gzip.

Execute da raiz do repositório. Fixe uma thread do OpenBLAS para
reproduzir a configuração de comparação temporal.

```bash
.venv/bin/python -m unittest discover -s tests -v
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pinn_optimization.benchmark --stage all
```

A opção `--stage` também executa `baseline`, `pilot`, `main`, `sensitivity` e `report` individualmente, nessa ordem. A opção `--out` permite gravar outra execução em diretório próprio.


## 11. Sequência de execução e critérios de aceite

| Fase | Entrega | Estimativa | Aceitação |
|---|---|---:|---|
| P0 | Congelar EXP-01/02 | 0,5 dia | Baselines e proveniência registrados |
| P1 | Quadrática e referência própria | 0,5 dia | Equivalência e KKT verificados |
| P2 | Adaptar cinco métodos | 2 dias | Testes sintéticos e restrições aprovados |
| P3 | Piloto e benchmark | 1 dia | 450 execuções registradas ou desvios justificados |
| P4 | Robustez e análise | 1 dia | Sensibilidade, tabelas e curvas completas |
| P5 | Consolidação física/Pareto | 1 dia | Validação reservada e comparação consistente |
| P6 | Redação e revisão | 3 dias | Template atendido, códigos executáveis |

Estimativa total: 9 dias, condicionada ao reaproveitamento dos códigos. Priorizar requisitos obrigatórios se houver atraso; mapas adicionais e hipervolume são complementares.

## 12. Estrutura do artigo e entregáveis

Título sugerido: **Otimização Multiobjetivo da Correção Espacial de Campos CFD por PINNs: Um Estudo Comparativo de Métodos Clássicos e Meta-heurísticos**.

| Seção do template | Conteúdo |
|---|---|
| Resumo | Problema, cinco métodos, principais resultados após benchmark; 3–5 palavras-chave |
| 1. Introdução | Contexto BFS/RANS/PINN, motivação, objetivos e organização |
| 2. Revisão e formulação | Correções global/espacial, objetivos, restrições, dados e convexidade |
| 3. Métodos clássicos | Powell e BFGS, atualizações, busca linear e parada |
| 4. Meta-heurísticas | AG, SA, FA, pseudocódigos e hiperparâmetros |
| 5. Implementação | Ambiente, código próprio, referência e protocolo |
| 6. Resultados | EXP-01/02 como motivação e EXP-03 como comparação central; robustez e convergência |
| 7. Conclusões | Método mais adequado segundo evidências, ganhos físicos, limitações |
| Apêndice | Link para commit/repositório com códigos completos |

### Definition of done

- [x] Dois clássicos e três meta-heurísticos próprios executados e documentados.
- [x] Referência quadrática restrita certificada sem solver pronto de otimização.
- [x] Comparação reproduzível com múltiplas inicializações, seeds e sensibilidade.
- [x] Tabelas, curvas por iteração e avaliações, hardware e parâmetros registrados.
- [x] Validação física independente da calibração no mesmo caso, sem seleção por teste.
- [x] Resultados históricos reconciliados ou diferenças explicitadas.
- [x] Artigo e código atendem ao template; limitações declaradas.

## 13. Fora do escopo imediato

PINN adaptativa com gate aprendido, correção bidimensional, treinamento conjunto, novos Reynolds, novos dados Fine, seletividade computacional e investigação extensa de nós. São perspectivas para a dissertação, não pré-requisitos do EXP-03.

## 14. Fontes e decisões de planejamento

O roteiro original usou os notebooks EXP-01/02, o template `main(3).pdf` e os próximos passos discutidos em 12/12/2026. A seção 15 registra a reprodução com os dados atualmente disponíveis. A nomenclatura EXP-03 refere-se ao pipeline atual de correção axial, não ao antigo EXP-03 gaussiano; preservar ambos em namespaces distintos se coexistirem. Métodos específicos, orçamento, seeds, tolerâncias, hiperparâmetros, estrutura de diretórios e prazos são decisões propostas para execução, não exigências literais do professor. Nenhum arquivo remoto foi alterado.


## 15. Registro da execução

### P0–P1 · Referências congeladas

Os dados exportados são do BFS a $Re_H=5100$, PINN-CONT seed 42, conforme a proveniência do EXP-00. Os hashes dos dados, notebooks, fontes e o estado de trabalho estão em [metadata.json](../results/exp03/metadata.json). Os blocos QR normalizados, as escalas, os nós e as estações estão em [baseline.npz](../results/exp03/baseline.npz). A referência certificou S1–S3 e os 231 pesos da grade. Nos dois cenários históricos do EXP-02, os valores de $F$ uniforme e espacial concordam com os números arredondados do roteiro em $10^{-6}$. DNS isolado tem posto 4 na grade, enquanto S1–S3 têm posto 5. [reference.csv](../results/exp03/reference.csv)

No cenário histórico do EXP-01, os dados atuais deram $\lambda=0{,}9224688730$ e $F=0{,}5447949206$. São diferenças de $+5{,}85\times10^{-5}$ em $\lambda$ e $-5{,}31\times10^{-5}$ em $F$ frente à publicação interna de referência. As divergências exportadas coincidem com as recalculadas na máscara comum de 49.869 pontos, e os três objetivos uniformes coincidem com a avaliação atual do EXP-01 em $\lambda=0,0{,}5,1$. A mudança de operador entre os códigos atuais não explica a discrepância. A origem exata depende dos artefatos históricos que geraram os valores anteriores. [metadata.json](../results/exp03/metadata.json)

### P2–P4 · Métodos, piloto e robustez

Powell mantém a rotação de direções e a seção áurea. A caixa impõe o intervalo viável, inclui seus extremos na avaliação e permite reiniciar a base ao perder posto. BFGS mantém a atualização inversa da métrica variável com parâmetro igual a 1, restringe a direção às variáveis livres e usa Armijo com projeção e reinício quando necessário. O modo real do AG preserva o laço evolutivo da versão binária. O SA mantém o ruído original, Metropolis, projeção na caixa e resfriamento geométrico. Sua amplitude é multiplicada por $T/T_0$. O FA conserva a atualização assíncrona por pares e o decaimento de alfa. [Configuração](../configs/exp03.json)

O piloto de 45 corridas confirmou viabilidade e contadores. A rodada principal manteve a configuração proposta para testar os métodos sob as mesmas condições, inclusive o comportamento do SA. Foram 450 corridas principais e 156 no estudo separado, com 150 corridas de sensibilidade e seis diagnósticos clássicos. O orçamento máximo de 5.000 inclui inicialização, avaliações de buscas lineares e cada movimento avaliado no FA. O elite reaproveita seu valor no AG. O tempo mede o método e sua instrumentação e exclui preparação, QR, referência e diagnósticos posteriores. A mediana por avaliação usa cada melhora observada. A mediana por iteração usa ciclos completos. Após a parada, as curvas conservam a melhor solução disponível e a tabela de convergência informa quantas corridas de fato atingiram cada contagem. [Resumo principal](../results/exp03/summary.csv), [sensibilidade](../results/exp03/sensitivity_summary.csv), [convergência](../results/exp03/convergence.csv.gz)

BFGS atingiu o alvo em 90 de 90 corridas, com medianas entre 21 e 30 avaliações de F por cenário e contagem de gradientes registrada separadamente. Powell e AG também atingiram o alvo em 90 de 90. FA atingiu 59 de 90, com maior dificuldade em S3. SA terminou pela temperatura mínima nas 90 corridas principais. No estudo S1, resfriar mais lentamente reduziu o gap médio do SA de 0,0662 para 0,0120 com `alfa=0,999` e usou todo o orçamento. Esses resultados caracterizam a configuração executada. [Resultados individuais](../results/exp03/runs.csv), [motivos de parada](../results/exp03/stop_reasons.csv)

### P5–P6 · Evidência física e redação

Com os candidatos escolhidos pelo menor F de calibração, o ganho espacial frente ao uniforme foi de 2,15% em S1, 2,84% em S2 e 0,29% em S3. O MSE no DNS reservado diminuiu 2,39% e 4,45% em S1 e S2 frente ao uniforme, com erro Fine maior. Em S1 a intensidade foi aproximadamente 1 nas três estações reservadas, e em S2 ficou entre 0,948 e 1, o que ajuda a explicar a proximidade do desempenho da PINN integral nessas estações. Os mapas usam uma escala visual simétrica limitada pelo percentil 99 do módulo dos ganhos para cada cenário. As métricas usam a máscara inteira. Na grade amostrada, 127 de 142 resultados uniformes distintos foram dominados por uma solução espacial e a dominância inversa ficou em zero. A cobertura usa resultados distintos por família, arredondados a 12 casas, e dominância estrita em pelo menos um dos três objetivos normalizados com tolerância absoluta $10^{-10}$. [Validação física](../results/exp03/physical_validation.csv), [cobertura Pareto](../results/exp03/pareto_coverage.csv)

O [manuscrito LaTeX](EXP-03_Artigo.tex) segue a estrutura do template em `../artigo_tex/main.tex` no workspace do projeto. O [PDF](EXP-03_Artigo.pdf) inclui a comparação, as curvas e os pseudocódigos. O apêndice aponta para a CLI e os fontes executáveis. A identificação bibliográfica dos métodos é dada no artigo.
