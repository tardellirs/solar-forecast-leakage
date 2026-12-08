# Registro de desvios do protocolo

> Nota: as notas de revisão interna citadas abaixo (`review/...`) não fazem parte deste repositório; as conclusões delas estão resumidas em cada entrada.

Este arquivo é a Seção 10 de `protocolo.md`. O protocolo continua congelado, e este registro fica à parte para que o hash dele não mude.

- **Protocolo congelado:** `docs/protocolo.md`, SHA256 `2d4cab64502cad7fc123bc5d6e1e220f6bf7630c83b842367e9c72ee5bd5744d`.

## 2026-12-07: decomposição (Seção 7), antes da rodada completa

### D1. Primeira linha de ajuste comum

- **Antes:** cada variante começava o treino onde tinha dados disponíveis, ou seja, na amostra 156 para sem decomposição, global e separada, 288 para a janela causal fixa e 420 para a janela causal expansível.
- **Agora:** todas as variantes ajustam nos mesmos meses-alvo. A primeira linha é 420 nos dados mensais e 2171 nos diários.
- **Por quê:** a comparação entre variantes precisa usar as mesmas linhas de treino. O protocolo não fixava isso, então se trata de um esclarecimento. A opção `--first own` refaz a versão antiga.

### D2. Detalhes de implementação do VMD

- **Comprimento ímpar:** o `vmdpy` descarta a amostra mais nova, que numa janela causal é a própria origem da previsão. Aqui descartamos a mais antiga.
- **Ordem dos modos:** eles são ordenados pela frequência central, para que o modo k represente a mesma faixa em todas as janelas.
- **Conferência:** a aritmética do VMD é idêntica à do `vmdpy`, com diferença 0 em 8 casos de teste (`scripts/vmd_core.py`).

### D3. Usos adicionais, fora da matriz congelada

Os usos `raw_to_sum` e `mode_sum_resid` (opção `--extras`) servem como controles para interpretar o "modo a modo e soma":

- **Defasagens brutas prevendo a soma dos modos:** separa o efeito de treinar contra um alvo suavizado do efeito das entradas em modos.
- **Modo a modo e soma, mais um componente para o resíduo da reconstrução.**

Esses resultados entram como análise exploratória, não como resultado principal.

### D4. Sensibilidade ao limite de iterações do VMD

- **Problema:** no controle AR(1) com janela expansível, 2346 de 3025 decomposições pararam no limite de 500 iterações sem convergir.
- **O que se faz:** a análise principal mantém 500, que é o padrão do `vmdpy` e o que se usa na prática. Uma análise de sensibilidade roda o AR(1) com `--niter 5000`.

### D5. Exposição a resultados de teste antes da rodada final

Depois que o protocolo foi congelado, os dados reservados (de 2023 em diante) não foram usados em nenhum momento. Antes disso, o piloto tocou esse trecho uma vez, com persistência e AR na série mensal bruta (`scripts/pilot_baselines.py`, saída em `results/pilot_baselines.txt`), como declara a Seção 2 do protocolo. Mesmo assim, houve três exposições a resultados de teste antes da rodada final:

- **Rodada pequena da primeira versão:** com α = 1000 e ciclos de teste 20 e 24, mostrou o RMSE de teste de todas as variantes no SSN e em três controles.
- **Revisão de código:** o revisor calculou, com a primeira versão, o RMSE de teste dos 13 ciclos para as variantes causais do SSN com α = 1000.
- **Consequência para a v2:** as correções que entraram na v2 vieram dessa revisão. Nenhuma escolha de modelo, de grade ou de variante foi feita a partir desses números.

### D6. Registros adicionais, sem mudança de método

- **Erro absoluto:** o erro absoluto de teste passa a ser registrado.
- **Previsões:** são salvas as previsões de teste da configuração escolhida na validação.
- **Convergência:** passa a ser registrada a convergência das decomposições globais e por blocos.
- **Por quê:** as Seções 7 e 8 exigem esses dados.

## 2026-12-07: decomposição com redes (Seção 7) e inferência (Seção 8)

### D7. Escopo das redes

- **O que rodou:** só o SSN e só α = 1000, o valor principal da Seção 7. Ficaram de fora o F10.7 e α = 200 e 5000, por custo.
- **Uso acrescentado:** `modes_plus_raw` no DLinear, com os modos junto da série bruta como canais de entrada. Corresponde ao nível "modos como atributos extras" da matriz do plano (Seção 6.3) e é o desenho mais próximo dos híbridos VMD-DLinear publicados.
- **Seleção:** segue a regra do `lead_nets.py` (média do RMSE de validação sobre 3 sementes).
- **Sementes:** cada rede de modo tem a sua.

### D8. Inferência

- **Diebold-Mariano:** é reportado com três larguras de banda (a regra max(h−1, n^{1/3}), 24 e 66 meses). A de 24 meses é a principal.
- **Por que mudou:** o diferencial de perdas é autocorrelacionado bem além da primeira regra, que dava p-valores pequenos demais.
- **Erro absoluto:** passa a ter também um teste de Diebold-Mariano.
- **Fases:** usam os máximos oficiais do SILSO (Seção 3), no lugar do pico de uma média móvel.
- **Diferença detectável:** é calculada por comparação, com poder de 80%.
- **Wilcoxon por ciclo:** está na mesma tabela, junto com a faixa obtida retirando um ciclo de cada vez.

### D9. Instabilidade da decomposição por blocos separados (achado, sem mudança de método)

- **O que acontece:** no ciclo 12, com α = 1000 e α = 5000, o VMD do bloco de teste divide o espectro de outra forma que o bloco de ajuste. O "modo 1" vira o ciclo de 11 anos e o erro explode.
- **Não é erro de código:** uma reimplementação independente reproduz as previsões, e a convergência completa não muda o resultado.
- **Contraprova:** começar o bloco de teste 300 meses antes restaura a partição usual.
- **Peso no resultado:** a frase anterior, "sem o ciclo 12, a razão agregada é 1,00", vale só para uma célula (α = 1000, `all_modes_direct`, h = 12). Foi corrigida em 7 de dezembro de 2026, depois da leitura de Jeon et al. (2026); ver `review/jeon-simsek-comparison.md`.
  - **Fora do ciclo 12, a variante separada guarda a maior parte do vazamento em horizontes curtos.** Em `mode_sum`, h = 1, a razão é 0,30 com α = 200 e 0,52 com α = 1000 (mediana por ciclo de 0,49, sem o ciclo 12 entre 0,49 e 0,53). Isso concorda com Jeon et al.: decompor separadamente não resolve.
  - A instabilidade é um efeito adicional, concentrado na troca de modos.
- **F10.7:** a mesma troca de bandas acontece no ciclo 23, com α = 1000.

Detalhes em `review/nets-inference-review.md`.

### D10. Referências de habilidade (Seção 8)

Todas estão em `scripts/baselines.py` e são causais: mudar os dados depois da origem não altera nenhuma delas.

- **Persistência:** o último valor observado.
- **Climatologia causal:** a média dos ciclos anteriores, alinhada ao último mínimo já reconhecido (12 meses depois).
- **McNish-Lincoln:** o coeficiente é ajustado com os dados anteriores ao ciclo de teste.
  - Aqui é aplicada à série que está sendo prevista: o SSN mensal bruto e o F10.7 diário. Tradicionalmente se usa o SSN suavizado.
- **Análogos:** só no SSN. O tamanho da janela, de 12, 24 ou 48 meses, e o número de vizinhos, de 3, 5 ou 10, são escolhidos na validação.
- **Recorrência de 27 dias:** só no F10.7, nas versões de 1 e de 3 rotações. A de 3 rotações foi acrescentada além do plano.
- **"Melhor referência":** é a de menor erro nos mesmos meses de teste. Escolher no teste favorece a referência, então a comparação fica conservadora para os modelos.

### D11. Referências na curva de antecedência efetiva (Seção 6.2)

- **O que foi acrescentado:** McNish-Lincoln e análogos sobre o SSN suavizado (`scripts/lead_refs.py`), além da persistência e da climatologia do `lead_curve.py`.
- **Atraso de publicação:** o valor suavizado do mês i só é conhecido 6 meses depois, em i + 6. O parâmetro `delay` de `baselines.py` aplica essa regra.
- **Avaliação:** mesmos meses-alvo e mesmos ciclos de teste do `lead_curve.py`. A persistência calculada aqui coincide com a do `lead_curve.py` em todos os ciclos.

### D12. Referência operacional externa (NOAA/SWPC)

- **O que é:** o método experimental atual da NOAA/SWPC (Miesch, 2024, documento de validação), reimplementado em `scripts/swpc_ref.py` e aplicado na mesma origem móvel da curva de antecedência efetiva.
- **Como funciona:** ajusta a curva de Hathaway (com os coeficientes b e c do painel de 2019) aos dados mensais do ciclo até a origem e tira a média com o ajuste feito 9 meses antes. Só se aplica a origens com pelo menos 24 meses de ciclo.
- **Não são previsões arquivadas:** a busca não encontrou um arquivo histórico das previsões mensais emitidas. O que entra no artigo é o algoritmo publicado, aplicado aqui.
- **Ressalva:** b e c foram calibrados por Hathaway em todo o registro, incluindo os ciclos de teste, o que favorece um pouco essa referência.

### D13. Curva de antecedência efetiva para o F10.7 (Seção 6.2, pendente do plano)

- **Script:** `scripts/lead_curve_f107.py`.
- **Alvo:** a média centrada de 81 dias do F10.7 diário. O valor do dia s precisa de dados até s + 40.
- **Ciclos:** teste nos ciclos 22 a 24, com validação no ciclo anterior.
- **Modelos:** persistência, McNish-Lincoln e AR com entradas A e B.
- **Inferência:** com 3 ciclos, a análise por ciclo é só descritiva (Seção 8).

### D14. Correções das referências após a revisão (`review/baselines-review.md`)

- **McNish-Lincoln:**
  - O alvo da regressão passa a ser o desvio que a previsão precisa.
  - O coeficiente C e os parâmetros dos análogos são ajustados só com dados conhecidos na origem mais antiga de cada ciclo, o que torna as previsões estritamente causais.
  - Entra também a forma original de 1949, com um coeficiente para cada fase do ciclo (`mcnish_lincoln_1949`).
- **Referência escolhida na validação:** passa a ser reportada (`skill_bestval`), como pede a Seção 8, ao lado da escolhida no teste.
- **SWPC:**
  - Passa a ter também a forma "composta", que usa os meses já observados dentro da janela de 13 meses do alvo, pela regra do período de transição do documento.
  - O resultado é reportado para origens a partir de 24 e de 36 meses de ciclo.
  - Janela, pontos de partida e limites do ajuste são escolhas nossas e precisam ser declarados no artigo.
- **Curva de antecedência:** passa a reportar intervalos por reamostragem dos 13 ciclos. Não significativo não é o mesmo que equivalente.
- **Primeira versão:** `scripts/baselines_v1.py`.

### D15. Conferência das fontes (`review/sources-check.md`)

- **Kiefer e Vogelsang (2005):** os coeficientes do valor crítico fixed-b estão confirmados no manuscrito dos autores. Para o núcleo de Bartlett a 97,5%, são 1,9600, 2,9694, 0,4160 e −0,5324, com b = (lag+1)/n.
- **Correção no teste de Diebold-Mariano:**
  - Antes, a decisão fixed-b usava a estatística já multiplicada pelo fator de Harvey-Leybourne-Newbold, o que corrigia duas vezes.
  - Agora a decisão usa a estatística sem esse fator. O valor-p continua o de Harvey-Leybourne-Newbold com t(n−1).
  - Mudaram 21 de 8.960 marcadores, todos para "significativo". Nenhum muda conclusão.
- **McNish-Lincoln:** o coeficiente depende da fase do ciclo.
  - No original de 1947/1949 há um coeficiente por ano do ciclo, com médias de 12 meses.
  - Na versão operacional da NOAA (Stewart e Ostrow, 1970) há um coeficiente por par (mês do ciclo, mês alvo), com o SSN suavizado de 13 meses e os ciclos a partir do 8.
  - A nossa `mcnish_lincoln_1949` corresponde à forma da NOAA. É assim que deve ser citada, referindo Clette, Jain e Podladchikova (2024), Solar Physics 299:22.

### D16. Comparações exploratórias com Jeon et al. (2026) e Şimşek et al. (2026)

- **Script:** `scripts/jeon_metrics.py`. **Saída:** `results/jeon_metrics.txt`.
- **Natureza:** exploratório. Feito depois de ver o teste. Usa só as previsões salvas e a decomposição global, sem reajustar nenhum modelo.
- **(1) Fração do vazamento que fica na variante separada, na métrica de Jeon, com MAE:**
  - **SSN, `mode_sum`, h = 1:** 0,95 a 1,04, conforme α. Concorda com os 77% a 101% de Jeon.
  - **SSN, horizontes maiores:** 0,6 a 0,8 com α = 200.
  - **SSN, usos diretos (`all_modes_direct` e `modes_plus_raw`):** com α = 200, cai para 0,1 a 0,5. Com α ≥ 1000, fica negativa no agregado por causa do ciclo 12, embora a mediana por ciclo continue entre 0 e 0,4.
  - **F10.7 (3 ciclos):** a variante separada guarda pouco ou nada do vazamento e muitas vezes fica pior que a causal.
- **(3) Previsões cortadas à faixa da série antes do ciclo de teste, como Jeon faz:**
  - Nos usos diretos, a explosão diminui: com α = 5000, h = 1, a razão vai de 17,4 para 3,2.
  - Mas a variante separada continua de 1,7 a 3,3 vezes pior que sem decomposição, e o pior ciclo fica de 6 a 12 vezes pior. **O corte não explica a instabilidade.**
  - Em `mode_sum`, o corte quase não muda nada.
  - No F10.7, o corte também prejudica a variante global em h = 1, porque o teste tem valores fora da faixa anterior.
- **(2) Piso de reconstrução, como em Şimşek:**
  - Na variante global com `mode_sum`, o erro de 1 passo fica entre 1,00 e 1,26 vez o erro de reconstrução do VMD (Şimşek relata 1,04).
  - Em `all_modes_direct`, o erro fica abaixo do piso: 0,26 a 0,84 vez. O piso não explica isso; a explicação é a inversão do filtro bilateral, que é contribuição nossa.
  - Ressalva: com α = 5000, o VMD diário do F10.7 não convergiu em 500 iterações.

### D17. Desvios que faltavam no registro (apontados pela redação do rascunho)

- **Redes:** o protocolo (Seção 6) lista LSTM, CNN, DLinear e N-BEATS. Rodaram só LSTM e DLinear, por custo. A LSTM representa as recorrentes e o DLinear as lineares profundas, que são o desenho dos híbridos VMD-DLinear publicados. A CNN e o N-BEATS ficam como trabalho futuro.
- **F10.7 causal:** no F10.7 diário, a janela causal expansível foi trocada por uma janela de 2.048 dias (`causal_long`). Decompor a série inteira em cada origem diária é inviável: cerca de 24 mil VMDs de até 28 mil pontos. A janela de 2.048 dias cobre quase dois ciclos.
- **Bootstrap antigo:** `results/bootstrap.txt` vem da divisão piloto 80/20, com o AR reajustado em treino e validação e as redes só em treino. Fica como exploratório. A comparação sob o protocolo é a de `lead_refs.py` (D11 e D14).
- **Nome nos arquivos:** a McNish-Lincoln por fase aparece como `mcnish_lincoln_1949`, por continuidade, mas é a forma operacional da NOAA (D15). Na decomposição e no F10.7 a referência é a forma de um coeficiente por antecedência; na curva de antecedência e na Figura 3 é a forma por fase.

### D18. Intervalos na comparação com a SWPC e contraprova do ciclo 12 como resultado

- **SWPC:** `scripts/swpc_intervals.py` → `results/swpc_intervals.txt`. Calcula a razão agregada de cada modelo para a SWPC, com intervalo de 95% por reamostragem dos 13 ciclos, como em `lead_refs.py`.
  - Contra a curva publicada, os modelos só ganham em 1 mês.
  - Contra a forma composta, nem em 1 mês.
  - Com origens a partir de 36 meses de ciclo, a curva supera o AR-B em 12 e 24 meses e o DLinear-B em 24 meses. As outras diferenças ficam sem resolução.
- **Ciclo 12, variante separada:** as conferências de `review/checks/n_separate_*.py` viraram `scripts/separate_block_*.py`, com saída em `results/separate_block_check.txt`, para SSN com α = 1000 e 5000 e para F10.7 com α = 1000.
  - No bloco de teste do ciclo 12, os modos 1 e 2 trocam a faixa de 11 anos: os períodos centrais vão de 639 e 13 meses para 2009 e 124 meses.
  - Basta trocar o bloco de avaliação para o erro voltar ao normal.

### D19. Inferência das redes na matriz de decomposição

- **Rodada:** 1144 células (LSTM: 13 ciclos × 4 horizontes × 9 variantes; DLinear: 13 × 4 × 13), todas concluídas, sem falhas, em 3h10 de relógio e cerca de 564 horas de CPU (`results/decomp_nets.log`).
- **Comparação principal:** cada variante contra a mesma rede sem decomposição, nos mesmos meses de teste (`results/decomp_nets_{LSTM,DLinear}_inference.*`). É a comparação que o plano previa ("razão em relação à mesma rede").
- **Comparação secundária:** cada variante contra a ridge sem decomposição (`--base results/decomp_pred`, arquivos `*_vs_ridge_inference.*`). Rodada antes, por engano de especificação; as conclusões são as mesmas e ela fica registrada como verificação.
- **Precisão:** float32, como na matriz linear (MAIN da inferência).

### D20. Análises de sensibilidade do protocolo (Seções 1 e 3)

- **Como rodaram:** com o mesmo código, escolhidas pela variável de ambiente `SOLAR_SENS` (`ssn1849` ou `f107adj`), para as curvas de antecedência efetiva (`lead_curve.py`, `lead_curve_f107.py`) e para a matriz de decomposição com ridge (`decomp_matrix.py`, todos os α e usos, sem as redes). A inferência (`inference.py`) lê a mesma variável, para usar a mesma série.
- **SSN desde 1849, matriz de decomposição:** os ciclos de teste são 15 a 24, e não 14 a 24 como diz o protocolo. Com a primeira linha de ajuste comum (420 meses, a maior exigência entre os regimes), o ciclo 14 fica sem nenhuma linha de treino. Na curva de antecedência efetiva os ciclos de teste são 14 a 24, como no protocolo.
- **SSN desde 1849, curva:** nada antes de 1849 é lido; os seis primeiros valores suavizados (1849-01 a 1849-06) também ficam fora, porque usam dados brutos de 1848.
- **Fechamentos acrescentados (`scripts/closing_checks.py`):** intervalo por reamostragem de ciclos para AR-B/AR-A, menor diferença detectável entre modelos e referências, e "escolhido na validação" contra "melhor no teste" para as redes. Respondem a três pedidos do protocolo (Seções 6.2, 6.4 e 8) que nenhum arquivo de resultado agregava.
- **Parte 1b (acrescentada depois da revisão completa do rascunho, 7 de dezembro de 2026):** a mesma razão AR-B/AR-A no registro completo, restrita aos ciclos 14 a 24, para comparar com o registro desde 1849 nos mesmos ciclos. Usa um gerador aleatório próprio (semente + 1); as partes 2 e 3 não mudam.

## 2026-12-08: resposta ao parecer independente (`review/referee2-report.md`)

### D21. Variante principal da decomposição: "modos + série bruta"

- **O que mudou:** a variante principal da ridge passa de `mode_sum` (modo a modo e soma) para `modes_plus_raw` (modos e série bruta como atributos). O protocolo nomeava `mode_sum` como representativa.
- **Por quê:** com K = 4 e τ = 0, a soma dos modos não reconstrói a série (resíduo com RMSE de cerca de 11,3 em α = 1000, `results/jeon_metrics.txt`). O erro global de um passo do `mode_sum` fica nesse piso, e a perda causal dele vem de não modelar o resíduo. `modes_plus_raw` reconstrói a entrada e contém o modelo sem decomposição, então a razão para "sem decomposição" mede só o que a decomposição acrescenta.
- **Momento:** decidido depois de ver os resultados de teste, em resposta ao parecer. Nenhum modelo foi reajustado; as duas variantes já estavam na matriz congelada e as duas continuam relatadas.
- **Redes:** o DLinear tem `modes_plus_raw`; a LSTM não (D7), e fica com "modos como canais" e `mode_sum`.

### D22. Sensibilidade ao número de modos (K = 8)

- **Como rodou:** `SOLAR_K=8 scripts/decomp_matrix.py --only ssn` (ridge, SSN, todos os α, regimes e usos), cache próprio `cache_k8`, saídas `results/decomp_k8_*`.
- **Momento:** pedida pelo parecer, depois de ver os resultados de teste. É análise de sensibilidade; não substitui K = 4.

### D23. Sensibilidade ao método de decomposição (MODWT e CEEMDAN)

- **Como rodou:** `SOLAR_METHOD=modwt` e `SOLAR_METHOD=ceemdan` em `scripts/decomp_matrix.py --only ssn` (ridge, SSN, todos os regimes e usos), com as decomposições em `scripts/decomp_alt.py`. MODWT: ondaleta LA(8), J = 3, análise de multirresolução (S3, D3, D2, D1), fronteira circular, conferida contra a PyWavelets (diferença < 1e-13). CEEMDAN: PyEMD (EMD-signal 1.10), 50 realizações, ε = 0,005, semente fixa, três IMFs mais o restante. Os dois somam exatamente a série e têm quatro componentes, como o VMD com K = 4. Sem parâmetro de banda: as células levam α = 0 como rótulo.
- **Ajuste numérico (R10):** com componentes que somam a série, "modos + bruto" fica exatamente colinear e a SVD padrão (gesdd) falhou em uma tarefa; o ajuste passa a usar o driver gesvd só quando a SVD padrão falha. Não altera nenhum resultado anterior (a falha nunca ocorreu com VMD).
- **Momento:** pedida pelos dois pareceres independentes, depois de ver os resultados de teste. É análise de sensibilidade; o VMD continua sendo o método principal.

## 2026-12-08: avaliação única da reserva

### D24. Plano da avaliação única da reserva (escrito e publicado antes de ler a reserva)

O protocolo (Seção 2) manda avaliar a reserva uma única vez, no fim, mas não fixa o desenho. Este plano foi escrito e publicado no repositório público antes de qualquer análise ler dados de 2023 em diante.

- **Dados:** a mesma cópia de 07/12/2026, sem atualização. Reserva = alvos a partir de 2023-01 até o fim dessa cópia: SSN suavizada até 2026-05, SSN mensal até 2026-11 (os últimos meses são provisórios no SILSO e entram como estão), F10.7 diário observado (OBS/INT) até 2026-12-06; valores previstos (PRD/PRM) não entram.
- **Desenho:** um único bloco de teste com os alvos da reserva. Validação nos dois ciclos anteriores (SSN: ciclos 23 e 24; F10.7: ciclo 24), como na origem móvel; treino antes deles; reajuste em tudo o que vem antes de 2023-01, sem que nenhum alvo de treino use dado bruto da reserva (Seção 3 do protocolo). Grades, regras de escolha e semente iguais às da origem móvel.
- **Análises (só estas):**
  1. Antecedência efetiva, SSN: persistência, climatologia, AR-A e AR-B, curva de L = −6 a 24 meses.
  2. Referências, SSN: McNish–Lincoln (forma da NOAA, por fase, e forma com um coeficiente por antecedência) e análogos, L = 1, 6, 12, 24.
  3. Antecedência efetiva, F10.7: persistência, McNish–Lincoln, AR-A e AR-B, mesmas antecedências da origem móvel.
  4. Decomposição, SSN: VMD K = 4, α = 1000, ridge, float32, regimes nenhum, global, blocos separados, causal fixa e causal expansível, os três usos dos modos, h = 1, 6, 12, 24. A decomposição global usa a série inteira da cópia, até 2026-11.
  Não entram: redes, MODWT, CEEMDAN, K = 8, substitutos e decomposição do F10.7.
- **Inferência:** um ciclo incompleto (cerca de 41 meses suavizados e 47 mensais): resultados descritivos. Razões de RMSE com bootstrap circular em blocos de 12 meses (F10.7: 81 dias), 4000 reamostragens, semente 20261208.
- **O que se espera, se os resultados da origem móvel valem:** (i) AR-A no horizonte nominal h tem erro próximo do AR-B na antecedência L = h − 6; (ii) a decomposição global tem razão bem abaixo de 1 em h = 1 e as causais ficam perto de 1; (iii) nenhuma previsão sobre redes contra McNish–Lincoln.
- **Execução única:** `scripts/reserve_eval.py`. Antes, um ensaio com o ciclo 24 no papel de reserva (dados cortados em 2023-01) tem de reproduzir os resultados já publicados desse ciclo. A execução final grava `results/reserve/LOCK` antes de ler os dados e se recusa a rodar de novo. O resultado entra no artigo como estiver.
- **Contato prévio com a reserva:** além do piloto (Seção 2 do protocolo), ao conferir o fim dos arquivos nesta sessão apareceram na tela os valores mensais brutos de 2026-10 e 2026-11 (e o primeiro dígito dos de 2026-09 a 2026-11). Nenhuma análise os usou.

### D24, resultado (8 de dezembro de 2026)

- **Ensaio (commit b42c6b7, publicado antes da execução final):** com o ciclo 24 no papel de reserva, `scripts/reserve_eval.py --dry-run` reproduziu os resultados publicados desse ciclo: antecedência e referências com diferença relativa de SSE de até 4e-16; decomposição até 2e-5 (float32 entre máquinas). Conferência em `scripts/reserve_dryrun_check.py`, saída em `results/reserve_dryrun/check.txt`.
- **Execução única:** `results/reserve/LOCK` gravado em 2026-12-08T10:03:39, depois do push do ensaio. Bloco: SSN suavizada 2023-01 a 2026-05 (41 meses), SSN mensal 2023-01 a 2026-11 (47 meses), F10.7 2023-01-01 a 2026-12-06 (1396 dias). Saídas em `results/reserve/` (`reserve_eval.txt`, `meta.json`, previsões).
- **Expectativas do plano:** (i) confirmada: AR-A relatado como h = 12 tem RMSE 19,6, perto do AR-B em L = 6 (19,3) e abaixo do AR-B em L = 12 (22,0); no F10.7, AR-A e AR-B diferem menos de 1 sfu na mesma antecedência efetiva. Acima de um ano o erro do AR-B quase não cresce com L, e o deslocamento não se lê ali. (ii) confirmada: decomposição global, modos + bruto, razão 0,11 em h = 1; regimes causais entre 0,96 e 1,03 em todos os h. Blocos separados instáveis de novo (a decomposição do bloco de teste, cerca de 200 meses, não convergiu em 500 iterações; razões de 3,8 a 26). Com a soma por modo, os regimes causais ficaram piores que sem decomposição (1,06 a 1,24). (iii) sem previsão: McNish–Lincoln teve o menor erro de 6 a 24 meses; em 1 mês o AR-B ficou abaixo da forma da NOAA (razão 0,88, intervalo 0,67 a 1,19).
- **No artigo:** Seção 3.5 (Resultados), ESM Seção S14 e Tabela S22 (numeração da versão submetida), frase no resumo e nas conclusões. Nenhum resultado da reserva contradiz a origem móvel.

## 2026-12-08: verificação final antes da submissão

Um parecer cego, feito só com o PDF do artigo e do ESM, levantou duas críticas técnicas que pediam análise nova. As duas rodaram depois de todos os resultados de teste e da reserva, e entram no artigo como saíram.

### D25. Ondaleta causal com correção de fronteira (MODWT-BC)

- **Motivo:** a MODWT do D23 é uma análise de multirresolução com fronteira circular. No regime causal, os valores do fim da janela dependem em parte de amostras do começo dela, configuração que Quilty e Adamowski (2018) desaconselham para previsão.
- **Como rodou:** `SOLAR_METHOD=modwt_bc` em `scripts/decomp_matrix.py --only ssn --out results/decomp_modwtbc --cache cache_alt`, depois `decomp_summary.py` e `inference.py`. Coeficientes de ondaleta W1, W2, W3 e de escala V3 da mesma MODWT LA(8), J = 3, calculados como filtros de um lado só (presente e passado); os primeiros 49 valores de cada segmento, que precisariam de amostras anteriores a ele, ficam fora. Conferido contra a MODWT circular longe do início (diferença < 1e-12). Os coeficientes não somam a série, então só entram os usos "modos + bruto" e "só modos". Com filtros de um lado só, a janela expansível equivale a uma transformada da série inteira, e a janela fixa (182 meses, para restarem 132 coeficientes válidos) dá os mesmos atributos; global e blocos separados não se aplicam.
- **Resultado:** a troca do futuro por ruído não muda nenhum atributo (diferença 0). Modos + bruto: razão 0,998 em h = 1 e 1,010 a 1,019 de 6 a 24 meses; só modos: 1,014 a 1,070. Nenhum ganho, como no VMD causal. Saídas em `results/decomp_modwtbc_*`.

### D26. McNish–Lincoln completado com os meses observados da janela do alvo

- **Motivo:** em L ≤ 6 a janela de 13 meses do alvo já contém meses observados na data de informação. O AR-B e as redes com entrada bruta leem esses meses; o McNish–Lincoln usado no artigo não.
- **Como rodou:** `scripts/ml_composite.py` → `results/ml_composite.txt` e `.csv`. Pela regra do período de transição da SWPC (D14, forma composta): suavização SILSO de 13 meses dos valores mensais observados até t e, depois de t, da previsão McNish–Lincoln (forma da NOAA) para cada mês a partir da mesma data de informação. Em L > 6 é igual ao McNish–Lincoln. Mesmos ciclos, meses-alvo e inferência de `lead_refs.py` (conferido: o McNish–Lincoln recalculado é igual ao de `lead_refs.csv`).
- **Resultado:** RMSE agregado do McNish–Lincoln completado 10,40 em L = 1 e 18,87 em L = 6 (contra 12,80 e 19,33 sem completar). Contra ele, nenhum modelo com dados tem erro menor em nenhuma antecedência: em L = 1 o AR-B tem razão 1,08 [1,01; 1,15] e o DLinear-B 1,06 [1,00; 1,12]. O ganho de um mês sobre o McNish–Lincoln vem dos meses da janela do alvo já observados, que a referência não usava. A reserva não foi reavaliada (D24: uma única execução).
