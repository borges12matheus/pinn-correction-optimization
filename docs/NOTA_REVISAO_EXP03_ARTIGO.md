# Nota de revisão — Artigo EXP-03

**Objetivo:** consolidar a versão final do trabalho de Otimização Clássica a partir dos experimentos existentes, sem ampliar o escopo experimental.

**Fontes:** `EXP-03_Artigo.pdf` (versão de 12/12/2026), `exp03_optimizer_benchmark.ipynb`, resultados EXP-01/02 e template da disciplina. Esta nota consolida o parecer anterior; não constitui uma nova execução ou auditoria dos algoritmos.

## 1. Diretrizes gerais

- [ ] Preservar a formulação axial por cinco nós, os três cenários e o protocolo de 450 execuções principais.
- [ ] Manter Powell, BFGS, AG real, SA e FA como métodos comparados; não substituir resultados desfavoráveis por novas configurações escolhidas retrospectivamente.
- [ ] Distinguir resultados de calibração, validação DNS reservada e generalização para outros escoamentos (não demonstrada).
- [ ] Não atribuir à otimização redução do custo total CFD–PINN: os tempos medem a otimização quadrática reduzida.
- [ ] Não iniciar EXP-04; priorizar redação e pós-processamento dos resultados existentes.

## 2. P0 — Revisões essenciais por seção

### Resumo

- [ ] Explicitar que o problema é quadrático convexo com restrições de caixa e cinco parâmetros.
- [ ] Manter o número de execuções e o critério de sucesso de 10⁻⁶.
- [ ] Incluir o resultado S2: redução de aproximadamente 2,84% em F e 4,45% no MSE DNS reservado frente à uniforme.
- [ ] Incluir a dominância de 127/142 soluções uniformes distintas (89,44%) no conjunto amostrado em três objetivos.
- [ ] Preservar a ressalva de aumento do erro Fine; substituir “corridas” por “execuções”.

### 1. Introdução

- [ ] Contextualizar o custo do refinamento CFD e a motivação da correção coarse-to-fine, sem alegar economia computacional não medida neste estudo.
- [ ] Apresentar a PINN previamente treinada e citar o trabalho anterior que a fundamenta, conferindo os metadados bibliográficos.
- [ ] Explicar o conflito entre fidelidade à Fine, continuidade e DNS e a limitação de uma intensidade uniforme.
- [ ] Formular a pergunta de pesquisa: a modulação axial melhora os compromissos multiobjetivo e quais algoritmos resolvem o problema com maior eficiência e robustez?
- [ ] Explicitar objetivos geral e específicos e organização do artigo.

### 2. Revisão e formulação

- [ ] Acrescentar referências pertinentes e verificadas sobre correção RANS por ML, PINNs em CFD, soma ponderada, Pareto e otimização convexa. Não inventar referências ou alegar novidade sem revisão.
- [ ] Apresentar o domínio, Re_h = 5100, origem dos campos, adimensionalização e PINN congelada; esclarecer se h = U0 = 1 representa a escala adimensional dos dados.
- [ ] Definir ΔU = U_PINN − U_coarse, λ(x/h) = Σ θ_j B_j(x/h), U_θ = U_coarse + λΔU, nós −3, 0, 4, 10, 19 e θ ∈ [0,1]^5.
- [ ] Mostrar que a correção uniforme é o caso θ = λ1.
- [ ] Apresentar as funções objetivo originais antes da forma matricial:
  - Fine: E_f = (1/N_f) Σ ||U_θ,k − U_fine,k||².
  - Continuidade: E_c = (1/N_c) Σ (D_h U_θ,k)², com operador discreto e máscara comum de 49.869 pontos.
  - DNS: explicitar a média quadrática trapezoidal por perfil e componente, intervalos válidos e agregação exatamente conforme o código. Não substituir por uma média simples de pontos.
- [ ] Explicar S_i = E_i(0) > 0, Ê_i = E_i/S_i, F = Σ w_i Ê_i, w_i ≥ 0, Σ w_i = 1. A normalização torna os objetivos comparáveis relativamente à coarse; não iguala automaticamente sua sensibilidade.
- [ ] Mostrar como os fatores de média/integração são incorporados em A_i e r_i para obter E_i = ||A_i θ + r_i||².
- [ ] Apresentar Q = Σ (w_i/S_i) A_iᵀ A_i, b = 2Σ (w_i/S_i) A_iᵀr_i, c = 1; gradiente 2Qθ+b e Hessiana 2Q.
- [ ] Justificar Q semidefinida positiva e distinguir convexidade de convexidade estrita (posto completo nos três cenários; caso DNS exclusivo com posto 4).
- [ ] Explicitar KKT na caixa: g_j = 0 no interior; g_j ≥ 0 no limite inferior; g_j ≤ 0 no superior. Certificação numérica com tolerância, não exatidão simbólica.
- [ ] Explicar que aplicar o operador discreto a B_jΔU incorpora a variação espacial da intensidade; não pressupor regra do produto discreta exata.
- [ ] Definir calibração DNS (−3, 6, 15) e teste (4, 10, 19), esclarecendo que são perfis reservados do mesmo escoamento, não casos independentes de Reynolds.

### 3–4. Métodos clássicos e meta-heurísticos

- [ ] Preservar as variantes efetivamente implementadas: Powell com seção áurea e reinicialização de direções; BFGS com subespaço livre, Armijo e gradiente projetado; AG real, SA e FA.
- [ ] Explicitar fórmulas de atualização, tratamento de limites, critérios de parada, hiperparâmetros e pseudocódigos coerentes com o código.
- [ ] Distinguir a variante de Powell implementada do algoritmo original quando necessário.
- [ ] Manter a configuração principal congelada após o piloto; relatar sensibilidade como análise separada.

### 5. Implementação computacional

- [ ] Documentar ambiente (Linux, Python 3.10.20, NumPy 2.2.6, Ryzen 5 5500, execução serial e OpenBLAS com uma thread), conferindo metadados.
- [ ] Explicar compressão QR, equivalência da quadrática com os campos e teste de gradiente por diferenças finitas.
- [ ] Descrever referência própria por enumeração das 3⁵ = 243 configurações de restrições, resolução dos sistemas e verificação KKT (10⁻⁹).
- [ ] Esclarecer uso de SciPy apenas na preparação/interpolação, não na otimização reportada.
- [ ] Registrar 45 execuções piloto, 30 sementes por método/cenário, orçamento máximo de 5.000 avaliações de F, pontos iniciais compartilhados quando aplicável e alvo retrospectivo F − F_ref ≤ 10⁻⁶.
- [ ] Explicitar custos excluídos da cronometragem, avaliações de gradiente separadas e análise de sensibilidade em S1.

## 3. P0 — Aprofundar resultados e discussão

### 6.1 Desempenho dos algoritmos

| Método | Sucesso agregado | Mediana de avaliações de F (S1 / S2 / S3) |
|---|---:|---:|
| Powell | 100% | 1694 / 1999 / 3023 |
| BFGS | 100% | 21,5 / 21 / 30 |
| AG | 100% | 5000 / 5000 / 5000 |
| SA | 0% | 2298 / 2298 / 2298 |
| FA | 65,56% | 5000 / 5000 / 5000 |

- [ ] Discutir vantagem do BFGS em função da suavidade, convexidade, Hessiana constante e disponibilidade de gradiente analítico; contabilizar também as avaliações de gradiente.
- [ ] Discutir Powell como alternativa sem derivadas e AG como meta-heurística robusta sob o orçamento adotado.
- [ ] Explicar SA: parada pela temperatura mínima; fator 0,999 reduziu o gap médio de 0,0662 para 0,0120 no estudo de sensibilidade. Não generalizar o insucesso para outras configurações ou problemas.
- [ ] Discutir FA: 30/30, 24/30 e 5/30 sucessos; sensibilidade à população e ao cenário.
- [ ] Acrescentar gap médio F − F_ref em notação científica à tabela, calculado dos CSVs originais; diferenças da ordem de 10⁻¹⁶ não representam superioridade significativa.
- [ ] Distinguir avaliações totais de avaliações até o alvo; não usar as primeiras como se fossem as segundas.

### 6.2 Convergência, robustez e condicionamento

- [ ] Apresentar curvas de melhor F acumulado e gap por iteração e por avaliação, com mediana e intervalo interquartil.
- [ ] Explicar preenchimento após parada, piso logarítmico e tratamento de ciclos incompletos.
- [ ] Acrescentar tabela de posto, número de condição e, se disponível, autovalores extremos. Conferir nos artefatos qual matriz foi usada para calcular o condicionamento antes de citar os valores do parecer anterior (37,32; 39,55; 265,52).
- [ ] Relacionar o maior condicionamento de S3 ao aumento do esforço de Powell e BFGS como hipótese explicativa, não causalidade demonstrada; considerar também restrições ativas distintas.
- [ ] Relatar sensibilidade aos pontos iniciais e hiperparâmetros em S1, incluindo média e desvio padrão e número de execuções por configuração.

### 6.3 Validação física e Pareto

| Cenário | F uniforme | F espacial | Ganho em F | DNS teste uniforme | DNS teste espacial | Ganho DNS |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0,366505 | 0,358609 | 2,15% | 4,515e−4 | 4,407e−4 | 2,39% |
| S2 | 0,544795 | 0,529307 | 2,84% | 4,629e−4 | 4,423e−4 | 4,45% |
| S3 | 0,469164 | 0,467801 | 0,29% | 5,113e−4 | 5,096e−4 | 0,33% |

Percentuais aproximados, calculados dos valores arredondados da Tabela 2 do PDF. Recalcular a partir dos artefatos de precisão completa na versão final.

- [ ] Ampliar a tabela física com os três objetivos individuais normalizados e MSE DNS reservado, incluindo coarse, PINN integral, uniforme e espacial, quando disponíveis.
- [ ] Comparar F apenas entre soluções com os mesmos pesos; distinguir MSE de RMSE nos percentuais.
- [ ] Discutir a atenuação próxima ao degrau e a preservação da correção a jusante; não interpretar λ como fração de pontos corrigidos ou redução de custo.
- [ ] Explicar que as estações reservadas recebem λ próximo de 1 em S1/S2, limitando a evidência de melhoria sobre a PINN integral.
- [ ] Demonstrar inclusão do domínio uniforme no espacial e a desigualdade F*_espacial ≤ F*_uniforme para pesos fixos.
- [ ] Relatar 127/142 soluções uniformes dominadas por alguma espacial (89,44%), e nenhuma candidata espacial dominada pelas uniformes amostradas. Explicitar tolerância, deduplicação e dominância em três dimensões; não afirmar cobertura da fronteira contínua.
- [ ] Manter a divergência histórica do EXP-01 (0,544795 atual versus 0,544848 anterior) documentada; não atribuir causa sem evidência.

## 4. P1 — Figuras e apresentação

- [ ] Figura de convergência: manter os quatro painéis de S1; ampliar fontes e legendas.
- [ ] Figura Pareto: ampliar projeções, identificar pontos não dominados conjuntamente em 3D e esclarecer que as projeções não são fronteiras bidimensionais independentes.
- [ ] Adicionar gráfico λ(x/h) para S1/S2, com nós e referências uniformes; incluir S3 se legível.
- [ ] Adicionar mapas D_uniforme² − D_espacial² e D_PINN² − D_espacial²; escala divergente centrada em zero, máscara e sinal explicitados. Positivo indica redução local do erro de continuidade.
- [ ] Opcional: perfis DNS reservados, caso contribuam sem redundância.
- [ ] Corrigir espaço em branco excessivo da página 5; posicionar figuras próximas às respectivas discussões, padronizar símbolos, unidades, casas decimais e legendas.

## 5. P1 — Conclusões, referências e reprodutibilidade

- [ ] Responder aos objetivos de aplicação e comparação de algoritmos separadamente.
- [ ] Destacar BFGS como mais eficiente entre as variantes testadas para esta quadrática com gradiente disponível; Powell como alternativa sem derivadas; AG como meta-heurística com sucesso integral.
- [ ] Destacar ganhos S1/S2 e dominância amostrada, com ressalva de aumento do erro Fine.
- [ ] Limitações: um Reynolds, cinco nós fixos, perfis DNS esparsos, continuidade como medida parcial de física, ausência de demonstração de redução do custo total e de superioridade independente sobre a PINN integral.
- [ ] Trabalhos futuros: intensidade bidimensional/adaptativa, outros Reynolds e validação física ampliada, sem implementá-los agora.
- [ ] Conferir referências, DOI, hyperlinks, autoria completa e identificação institucional conforme template.
- [ ] Inserir URL do repositório e commit/tag reproduzível no apêndice; preservar comandos de testes e execução e indicar configuração e resultados.

## 6. P2 — Pós-processamento complementar (se necessário)

- [ ] Extrair dos históricos o primeiro número de avaliações em que o alvo foi atingido; reportar falhas como censuradas/não atingidas, não como sucesso no orçamento máximo.
- [ ] Verificar origem da diferença histórica EXP-01 comparando hashes, máscaras, integração e versões, sem alterar resultados retroativamente.
- [ ] Não realizar nova campanha de otimização salvo se uma inconsistência material for detectada.

## 7. Ordem de execução no repositório

1. Congelar a versão atual do artigo e identificar commit dos resultados.
2. Conferir números e metadados nos CSVs/configurações; produzir tabelas e figuras a partir dos artefatos existentes.
3. Revisar introdução, revisão bibliográfica e formulação matemática.
4. Revisar métodos, protocolo e discussão quantitativa.
5. Inserir figuras, revisar resumo e conclusões por último.
6. Compilar o PDF, verificar referências, legibilidade, numeração, links e aderência ao template.
7. Registrar alterações e evidências de validação no commit final.

## 8. Critérios de aceitação

- [ ] Todos os requisitos do template atendidos: dois clássicos, três heurísticos próprios, convergência, desempenho, robustez e códigos acessíveis.
- [ ] Todos os números rastreáveis aos artefatos; percentuais recalculados e coerentes com a métrica.
- [ ] Formulação completa e coerente com a implementação, incluindo normalização, restrições e KKT.
- [ ] Discussão explica resultados e limitações, sem extrapolar para generalização ou custo total.
- [ ] Figuras legíveis e PDF compilado sem referências indefinidas.
- [ ] Nenhum resultado experimental alterado sem justificativa e registro.

**Escopo desta revisão:** planejamento editorial e pós-processamento. Não foram reexecutados os notebooks nem alterados arquivos do repositório nesta etapa. Os valores adicionais não presentes no PDF devem ser confirmados nos artefatos antes da publicação.
