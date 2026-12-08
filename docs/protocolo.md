# Protocolo de avaliação (CONGELADO em 7 de dezembro de 2026)

Base: `plano-paper-v2.md`, Seção 6. Decisões aprovadas pelo pesquisador principal em 07/12/2026.
Qualquer mudança a partir daqui entra no registro de desvios, no fim.

## 1. Dados
- SILSO v2.0: SSN mensal e suavizada em 13 meses. F10.7 observado, CelesTrak `SW-All.csv`.
- Cópia baixada em 07/12/2026 (`data/`), usada sem atualização.
- F10.7: análise principal com o observado; sensibilidade com o ajustado.

## 2. Reserva intocada
- Tudo a partir de **janeiro de 2023** fica fora de treino, validação, escolha de modelo e figuras exploratórias. Avaliado **uma única vez**, no fim.
- Declarar no artigo que o piloto usou a divisão 80/20 (teste 1968 a 2022) e que o trecho de 2023 em diante foi tocado uma vez, com persistência e AR na série mensal bruta.
- A série suavizada termina em maio de 2026 na cópia atual.

## 3. Ciclos e origens
Datas oficiais do SILSO (https://www.sidc.be/SILSO/cyclesminmax, conferidas em 07/12/2026):

| Ciclo | Mínimo | Máximo | Ciclo | Mínimo | Máximo |
|---|---|---|---|---|---|
| 10 | 1855-12 | 1860-02 | 18 | 1944-02 | 1947-05 |
| 11 | 1867-03 | 1870-08 | 19 | 1954-04 | 1958-03 |
| 12 | 1878-12 | 1883-12 | 20 | 1964-10 | 1968-11 |
| 13 | 1890-03 | 1894-01 | 21 | 1976-03 | 1979-12 |
| 14 | 1902-01 | 1906-02 | 22 | 1986-09 | 1989-11 |
| 15 | 1913-07 | 1917-08 | 23 | 1996-08 | 2001-11 |
| 16 | 1923-08 | 1928-04 | 24 | 2008-12 | 2014-04 |
| 17 | 1933-09 | 1937-04 | 25 | 2019-12 | 2024-10 |

Decidido: tabela oficial. Ela difere do mínimo simples da série nos ciclos 6 (1810-07), 7 (1823-05), 16 (1923-08) e 23 (1996-08).

**SSN:** origem móvel em cada mínimo, ciclos **12 a 24** como teste (13 ciclos). Treino expansível desde 1749; validação nos dois ciclos anteriores à origem; teste no ciclo seguinte.
**F10.7** (dados desde 1957-10): ciclos **22 a 24** como teste; validação no ciclo anterior. O ciclo 21 fica fora porque deixaria só 7 anos de treino.
Decidido: SSN principal desde 1749. Sensibilidade com dados desde 1849, testando só os ciclos **14 a 24** (com o ciclo 12 sobrariam 6 anos de treino).

**Fim do período de teste e reserva.** O último teste é o ciclo 24 (até 2019-11). Os meses 2019-12 a 2022-12 só entram como treino da avaliação final. Nela, nenhum alvo de treino pode usar dados brutos de 2023 em diante: na série suavizada, o último alvo de treino é 2022-06.

## 4. Informação disponível
- No instante t só entra o que era conhecido em t. O valor suavizado em t exige dados até t+6.
- **Antecedência efetiva** = mês do alvo menos o último mês de dado bruto usado, direta ou indiretamente.
- Entre treino/validação e teste: intervalo que impeça alvos construídos com dados do teste (6 meses na série suavizada).
- Normalização, preenchimento de falhas e hiperparâmetros da decomposição: só com o treino de cada origem.

## 5. Horizontes
- SSN: antecedência efetiva 1, 6, 12 e 24 meses (principais); curva de −6 a +24.
- F10.7: 1, 7, 18 e 27 dias.

## 6. Modelos
**Linhas de base:** persistência; climatologia por fase; AR (defasagens 24, 48, 72, 132, 264); McNish-Lincoln; análogos; recorrência de 27 dias (F10.7).

**Climatologia causal:** perfil médio dos ciclos de treino, alinhado no último mínimo já reconhecido em t.
Decidido: o mínimo conta como reconhecido 12 meses depois de ocorrer.

**Redes:** LSTM, CNN, DLinear e N-BEATS.
- Grade: largura {32, 64}; taxa de aprendizado {1e-3, 3e-3}; entradas {24, 132} meses (SSN) ou {96} dias (F10.7).
- Escolha na validação com 3 sementes; resultado final com 10 sementes, relatado pelo conjunto (média das previsões).

**Regra de ajuste, igual para todos:** escolher na validação e **reajustar em treino + validação** (redes: pelo número de épocas escolhido).

## 7. Decomposição
Matriz da Seção 6.3 do plano. Fixado aqui:
- VMD: K = 4; α em {200, 1000, 5000}; `tau=0` principal.
- Modelo linear com ridge: λ em {1e-6, 1e-4, 1e-2, 1, 100}, escolhido na validação.
- Variante representativa principal: **modo a modo e soma**, janela ou trecho conforme o nível, float32.
- Alvo da métrica: **série original**.
- Registrar convergência de cada decomposição.
- Controles: ruído branco, AR(1) e 20 substitutos com o espectro da série (fases aleatórias).
- Diagnóstico: substituir o futuro após a origem e verificar se as entradas mudam.

## 8. Métricas e inferência
- RMSE (principal), MAE, habilidade contra persistência e climatologia, por horizonte.
- SSN: unidade de inferência **o ciclo** (13 ciclos). Diferença de RMSE por ciclo, teste de Wilcoxon pareado.
- F10.7: com 3 ciclos o Wilcoxon não atinge p < 0,05 (mínimo possível 0,25). Inferência por Diebold-Mariano e bootstrap em blocos; diferenças por ciclo só descritivas.
- Apoio: Diebold-Mariano com correção para autocorrelação e bootstrap em blocos de 24, 66 e 132 meses.
- Relatar sempre a menor diferença detectável. Não significância não é equivalência.
- Relatar lado a lado "escolhido na validação" e "melhor no teste".

**Fases do ciclo (só para estratificar a avaliação):** mínimo = ±12 meses de um mínimo; máximo = ±12 meses do máximo; ascendente e descendente = os intervalos entre eles.
Decidido: essa definição.

## 9. Critério de parada
Se, nas variantes representativas e com origem móvel, o efeito da decomposição global ou separada ficar abaixo de **10% do RMSE**, a parte de decomposição é reavaliada antes de prosseguir.

## 10. Registro de desvios
(vazio)
