# EXP-01 · P1 — Otimização multiobjetivo da correção global uniforme

**Status:** extensão proposta do EXP-01 já executado. Os resultados históricos abaixo constituem a referência de regressão; os novos cenários ainda precisam ser executados.

## 1. Objetivo e hipótese

Determinar qual percentual da amplitude da correção prevista pela PINN deve ser aplicado uniformemente ao escoamento Backward-Facing Step (BFS), buscando compromissos entre três critérios: fidelidade numérica à malha *fine*, consistência com a equação de continuidade e fidelidade aos dados DNS.

**Hipótese:** aplicar integralmente a correção neural não é necessariamente ótimo quando esses critérios são considerados simultaneamente. A intensidade ótima depende das prioridades expressas pelos pesos da soma ponderada.

A investigação reutiliza a PINN-CONT congelada, sem retreinamento, e constitui a primeira etapa da P1. A correção global por componente (EXP-02) será avaliada posteriormente com os mesmos objetivos e pesos.

## 2. Carregar os dados do EXP-00

Reutilizar `fields.parquet`, `dns_profiles.parquet` e `metadata.json` de `results/exp00/`, para o benchmark Re = 5100 e a PINN-CONT com semente 42. Manter coordenadas `x/H`, `y/H` e velocidades `u/U₀`, `v/U₀`.

| Uso do DNS | Estações x/H |
|---|---|
| Calibração | −3, 6, 15 |
| Teste reservado | 4, 10, 19 |

Preservar a quadratura trapezoidal nos trechos observados e interpoláveis, a ponderação igual dos perfis disponíveis por componente e a máscara comum de continuidade (49.869 dos 49.941 pontos). Utilizar o mesmo alinhamento espacial entre coarse, fine e PINN. Para o erro fine, preservar inicialmente a média por ponto do EXP-01, sem alterar silenciosamente a ponderação espacial.

## 3. Aplicar o mesmo coeficiente às duas componentes

$$
\mathbf U_\lambda=\mathbf U_{coarse}+\lambda\Delta\mathbf U,\qquad
\Delta\mathbf U=\mathbf U_{PINN}-\mathbf U_{coarse},\qquad 0\leq\lambda\leq1.
$$

| λ | Interpretação |
|---:|---|
| 0 | Coarse original |
| 0,25 | 25% da amplitude da correção neural |
| 0,50 | 50% da amplitude |
| 0,75 | 75% da amplitude |
| 1 | PINN integral |

A variável de decisão é λ; os pesos são parâmetros externos de preferência. λ não representa percentual de área corrigida, redução de erro ou economia computacional. O ótimo é restrito à família de campos interpolados entre coarse e PINN.

Como λ é constante e o operador discreto de derivadas é linear e comum:

$$
D_\lambda=D_{coarse}+\lambda(D_{PINN}-D_{coarse}),\qquad D=\partial_xu+\partial_yv.
$$

A otimização atua apenas sobre as velocidades; não implica correção da pressão ou do fechamento de turbulência.

## 4. Definir os objetivos e a soma ponderada

| Objetivo | Definição | Interpretação |
|---|---|---|
| $E_{fine}$ | Média de $(u_\lambda-u_{fine})^2+(v_\lambda-v_{fine})^2$ nos pontos comuns válidos | Discrepância numérica em relação à fine |
| $E_{cont}$ | Média de $D_\lambda^2$ na máscara comum | Consistência com a continuidade |
| $E_{DNS}$ | Soma dos erros quadráticos médios ponderados por componente nos perfis de calibração | Fidelidade aos dados DNS amostrados |

Normalizar cada objetivo pelo erro correspondente da coarse: $S_i=E_i(0)$ e $\widehat E_i=E_i/S_i$. Recalcular $S_{fine}$ a partir dos campos originais, sem usar o RMS arredondado do relatório. As escalas históricas são $S_{DNS}=6,863535\times10^{-4}$ e $S_{cont}=2,222430\times10^{-4}$. Se uma escala for nula ou inválida, interromper a configuração e documentar o problema.

$$
\min_{0\leq\lambda\leq1} F(\lambda;\mathbf w)=w_f\widehat E_{fine}(\lambda)+w_c\widehat E_{cont}(\lambda)+w_d\widehat E_{DNS}(\lambda),
\qquad w_f+w_c+w_d=1,\quad w_i\geq0.
$$

### 4.1 Cenários de execução

| Cenário | Pesos na ordem (fine, continuidade, DNS) | Questão investigada | Prioridade |
|---|---|---|---|
| A | $(\alpha,1-\alpha,0)$ | Compromisso numérico–continuidade | Alta |
| B | $(0,1-\alpha,\alpha)$ | Compromisso DNS–continuidade | Alta |
| C | $(\alpha,0,1-\alpha)$ | Compatibilidade entre fine e DNS | Alta |
| D | $(i/10,j/10,k/10)$, $i+j+k=10$ | Compromisso simultâneo entre os três critérios | Complementar |

Para D, usar pesos $(i/20,j/20,k/20)$ com inteiros não negativos que somam 20. A grade com passo 0,05 tem 231 combinações e inclui as 21 configurações de cada um dos cenários A–C nas arestas. A configuração $(1/3,1/3,1/3)$ pertence aos sete cenários iniciais e é avaliada separadamente. Usar B com $alpha=0{,}5$ para comparar com o resultado histórico.

### 4.2 Solução analítica e métodos clássicos

Cada objetivo normalizado é quadrático em λ, pois os campos, a interpolação e as derivadas são fixos e lineares. Pré-calcular os coeficientes $a_i,b_i,c_i$ de cada objetivo e combiná-los pelos pesos:

$$
F=c+b\lambda+a\lambda^2,\qquad (a,b,c)=\sum_i w_i(a_i,b_i,c_i).
$$

Para a>0, usar $\lambda^*=\operatorname{clip}(-b/(2a),0,1)$. Para o caso linear, comparar os extremos; em empate escolher λ=0. Tratar pequenos erros de arredondamento com tolerância documentada; curvatura negativa significativa indica falha de implementação.

Usar a solução analítica como referência, grid de 101 pontos como verificação inicial e seção áurea, Fibonacci e busca aleatória como métodos comparativos. Comparar explicitamente os extremos também nos métodos de busca. Registrar valor ótimo, λ, avaliações, tempo e diferença para o ótimo analítico. Para busca aleatória, usar 10 seeds fixadas e reportar média e desvio padrão. Priorizar três configurações representativas por par de objetivos (α=0,25; 0,50; 0,75) para a comparação algorítmica.

## 5. Reproduzir os resultados históricos (regressão)

O EXP-01 original usou somente DNS e continuidade na função objetivo, com pesos iguais. A fine era uma referência auxiliar de avaliação.

$$
F_{hist}(\lambda)=1-0,98687444\lambda+0,53494328\lambda^2.
$$

| Campo | λ | DNS calibração | Continuidade | F histórico |
|---|---:|---:|---:|---:|
| Coarse | 0 | 6,86353 × 10⁻⁴ | 2,22243 × 10⁻⁴ | 1,000000 |
| PINN integral | 1 | 4,00051 × 10⁻⁴ | 1,14072 × 10⁻⁴ | 0,548069 |
| Correção uniforme | 0,92241034 | 4,12986 × 10⁻⁴ | 1,08452 × 10⁻⁴ | 0,544848 |

O grid histórico encontrou λ=0,92. A correção otimizada reduziu F em 0,59% frente à PINN integral. Esses números são resultados anteriores, não resultados da nova varredura.

## 6. Analisar os compromissos multiobjetivo

Para cada configuração, registrar os pesos, λ ótimo, os três objetivos brutos e normalizados, F e as variações percentuais em relação à coarse e à PINN. Comparar também os valores dos objetivos da fine, quando disponíveis.

Gerar gráficos de λ ótimo versus α, objetivos individuais versus λ e diagramas de Pareto para A–C. Filtrar soluções dominadas no espaço de objetivos correspondente a cada cenário, usando tolerância numérica documentada. No cenário D, filtrar considerando os três objetivos. Identificar coarse e PINN nos gráficos como baselines, sem presumir que sejam não dominadas. A soma ponderada fornece soluções suportadas; não alegar cobertura geral de toda fronteira sem verificação. Não comparar diretamente F de pesos diferentes como se fosse uma única métrica.

## 7. Validar nos perfis DNS reservados

Fixar as configurações de interesse usando somente calibração (extremos, pesos iguais e compromissos escolhidos pela análise de Pareto de calibração). Avaliar posteriormente nos perfis x/H = 4, 10, 19, sem reajustar pesos ou λ com base no teste.

Referência histórica:

| x/H | Coarse | PINN integral | Uniforme histórica | Fine |
|---|---:|---:|---:|---:|
| 4 | 6,49249 × 10⁻⁴ | 3,09630 × 10⁻⁴ | 3,17368 × 10⁻⁴ | 3,06982 × 10⁻⁴ |
| 10 | 1,22035 × 10⁻³ | 5,94787 × 10⁻⁴ | 6,28757 × 10⁻⁴ | 5,93099 × 10⁻⁴ |
| 19 | 8,48985 × 10⁻⁴ | 4,17307 × 10⁻⁴ | 4,42442 × 10⁻⁴ | 4,13962 × 10⁻⁴ |
| Agregado | 9,06194 × 10⁻⁴ | 4,40575 × 10⁻⁴ | 4,62856 × 10⁻⁴ | 4,38014 × 10⁻⁴ |

Historicamente, λ=0,92241034 reduziu o erro DNS de teste em 48,9% e o resíduo quadrático de continuidade em 51,2% frente à coarse. Frente à PINN integral, o erro DNS aumentou 5,1% e a continuidade melhorou 4,9%. O DNS valida somente os perfis amostrados; a continuidade é avaliada no mesmo domínio usado na otimização.

## 8. Comparar no domínio e por faixa axial

Preservar a análise espacial do EXP-01 para os compromissos selecionados. Reportar RMS vetorial frente à fine, mapas de erro e divergência e contribuições regionais ao ganho de continuidade. Historicamente, o RMS frente à fine foi 0,01523 (coarse), 0,00174 (uniforme) e 0,00123 (PINN integral), em unidades de U₀.

| Faixa x/H | Contribuição histórica à redução global de continuidade |
|---|---:|
| x/H ≤ 0 | 8,16 × 10⁻⁹ |
| 0 < x/H ≤ 4 | 1,06965 × 10⁻⁴ |
| 4 < x/H ≤ 10 | 5,39616 × 10⁻⁶ |
| x/H > 10 | 1,42183 × 10⁻⁶ |
| Domínio | 1,13791 × 10⁻⁴ |

A faixa 0 < x/H ≤ 4 respondeu por 94,0% do ganho histórico de continuidade. Investigar se essa concentração permanece sob outros pesos, motivando a futura correção espacial, sem concluir antecipadamente que basta corrigir essa região.

## 9. Implementação e artefatos

Antes de alterar código, inspecionar `src.global_uniform`, `notebooks/01_global_uniform.ipynb` e `results/exp01/`. O comando histórico é:

```bash
MPLBACKEND=Agg .venv/bin/python -m src.global_uniform
```

Reutilizar as funções existentes, acrescentar o objetivo fine e parametrizar os pesos. Preservar o comando histórico e seus resultados. Criar uma execução separada para P1, com caminho sugerido `results/p1/exp01/`; confirmar a convenção real do repositório antes de implementar.

| Artefato proposto | Conteúdo |
|---|---|
| `metadata.json` | Proveniência, escalas, coeficientes, máscaras, pesos e seeds |
| `weight_sweep.csv` | Uma linha por configuração, λ ótimo e métricas |
| `pareto_solutions.csv` | Soluções não dominadas por cenário |
| `optimizer_benchmark.csv` | Comparação dos métodos |
| `dns_test_metrics.csv` | Validação independente por perfil e agregado |
| `spatial_metrics.csv` | Métricas por faixa axial |
| `corrected_fields.parquet` | Campos dos compromissos selecionados, identificados por configuração |
| Figuras PNG/PDF | Curvas de objetivos, Pareto, λ versus pesos, perfis e mapas |

## 10. Critérios de aceitação e ordem de execução

- [ ] Reproduzir EXP-01 histórico (λ e F com tolerância absoluta de 10⁻⁶, considerando arredondamento dos valores publicados).
- [ ] Verificar λ=0 e λ=1 contra os campos coarse e PINN; validar objetivos quadráticos contra cálculo direto em vários valores de λ.
- [ ] Executar cenários A, B e C e gerar curvas de compromisso e soluções não dominadas.
- [ ] Comparar métodos clássicos com o ótimo analítico; reportar diferenças sem ocultar falhas.
- [ ] Fixar soluções de interesse e avaliar DNS reservado, sem vazamento de teste.
- [ ] Executar D se houver tempo e registrar limitações.
- [ ] Reutilizar objetivos, escalas e pesos no EXP-02 para comparar correção uniforme e por componente.

**Escopo mínimo:** A–C, solução analítica, grid, seção áurea, Fibonacci, validação DNS e gráficos. Prazo estimado: 1–2 dias, condicionado à disponibilidade dos artefatos existentes.

**Limitações:** a fine é referência numérica RANS, não verdade física; a continuidade é condição necessária, mas insuficiente para garantir fidelidade física; a otimização é pós-treinamento, em um Reynolds, sem demonstração de generalização ou redução efetiva de custo de inferência. Não exigir que o ótimo supere todas as referências em todas as métricas: o compromisso entre objetivos é o resultado investigado.
