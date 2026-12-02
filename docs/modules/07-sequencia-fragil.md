# Spec do Módulo 7 — Sequência Frágil e Regressão à Média no *Clutch* (`v2.2`)

**Versão:** `v2.2.0`  
**Referência:** [00-constituicao.md](../00-constituicao.md), [02-features.md](02-features.md) e [06-v3-sos-e-banco.md](06-v3-sos-e-banco.md)

---

## 1. Motivação e Hipótese Estatística

Uma pergunta clássica em análise esportiva é: **existe um padrão real nos times que entram em boas sequências de vitórias e acabam surpreendidos por adversários mais fracos (*trap games*)?**

Em vez de assumir intuições de senso comum, conduzimos uma análise sistemática de **resíduos fora da amostra** ($r_i = y_i - \hat{p}_i$) sobre as previsões do modelo `v2.1` ao longo de 4 temporadas (`2023-24` até `2026-27`, quase 4.000 jogos regulares), separando rigorosamente:
- **Passado de Desenvolvimento (`2023-24` + `2024-25`)** — descoberta de padrão;
- **Holdout Temporal Intocado (`2025-26` + `2026-27`)** — replicação independente.

### Mitos testados e descartados pelos dados
- **Sequência longa de vitórias por si só (`5+` ou `7+` seguidas):** *não* gera queda de desempenho. Favoritos com `7+` vitórias seguidas tiveram `73,4%` previstos vs. `73,6%` reais ($p = 0{,}94$).
- **Jogo "distrativo" (*look-ahead game* antes de um rival forte):** efeito nulo (`+0,3 pp`, $p = 0{,}87$).
- **Relaxamento após goleada (*post-blowout letdown*, vitória anterior por `>= 20` pts):** efeito inexistente (`+0,3 pp`, $p = 0{,}88$).
- **Favorito descansado vs. visitante azarão:** efeito estatisticamente indistinguível de zero.

### Padrão real e replicável descoberto: **Sequência Frágil (*Clutch Luck*)**
Quando um time acumula **vitórias muito apertadas (diferença $\le 5$ pontos)** nas últimas partidas, seu retrospecto recente (`win_ewm5`, `season_win_pct`, Elo) parece mais forte do que seu domínio real em quadra. Na NBA, jogos decididos por 1 ou 2 posses de bola possuem altíssima variância (uma bola de 3 no último segundo, um lance livre perdido ou um apito nos segundos finais).

Pela **Lei da Regressão à Média**, equipes que sobreviveram a múltiplas vitórias apertadas tendem a apresentar uma taxa real de vitórias **abaixo** da probabilidade prevista quando o modelo não enxerga essa fragilidade:

| Subgrupo (Favorito com $\hat{p} \ge 60\%$) | Passado (`2023-25`) | Holdout (`2025-27`) | Global (4 Temp.) |
| :--- | :---: | :---: | :---: |
| **`>= 2` vitórias por `<= 5` pts nos últimos 5 jogos** | `-4,66 pp` ($n=282$, $p=0{,}088$) | `-6,60 pp` ($n=193$, $p=0{,}051$) | **`-5,45 pp`** ($n=475$, $p=0{,}010$) |
| **`>= 3` vitórias por `<= 5` pts nos últimos 10 jogos** | `-3,98 pp` ($n=252$, $p=0{,}16$) | `-7,43 pp` ($n=200$, $p=0{,}024$) | **`-5,51 pp`** ($n=452$, $p=0{,}011$) |

O sinal apareceu **na mesma direção e com magnitude consistente** nos dois períodos independentes.

---

## 2. Variáveis Incorporadas na `v2.2` (+6 features → 78 features totais)

Calculadas em `src/nba_previsao/features/rolling.py` dentro de cada grupo `(team_id, season)` e consolidadas em `src/nba_previsao/features/builder.py` sob `CLUTCH_FEATURES_V22`:

Para cada jogo concluído $t$ de um time, definimos a variável indicadora de **vitória apertada**:

$$c_t = \mathbb{I}(\text{win}_t = 1 \;\land\; \text{pts\_margin}_t \le 5)$$

E aplicamos somas móveis **estritamente pré-jogo** (deslocamento `shift(1) → ffill() → fillna(0.0)`):

1. `home_close_wins_5` / `away_close_wins_5`: número de vitórias por $\le 5$ pontos nos **últimos 5 jogos concluídos** da temporada (valores entre `0` e `5`).
2. `diff_close_wins_5 = home_close_wins_5 - away_close_wins_5`: diferencial de vitórias apertadas recentes (5 jogos).
3. `home_close_wins_10` / `away_close_wins_10`: número de vitórias por $\le 5$ pontos nos **últimos 10 jogos concluídos** da temporada (valores entre `0` e `10`).
4. `diff_close_wins_10 = home_close_wins_10 - away_close_wins_10`: diferencial de vitórias apertadas em janela média (10 jogos).

### Regra de Zero *Data Leakage*
- A soma móvel é calculada **apenas** sobre partidas com `is_completed == True`;
- O deslocamento `shift(1)` garante que a partida do dia $D$ nunca enxerga o próprio placar;
- Partidas futuras consecutivas herdam o último valor real conhecido via `ffill()`;
- A primeira partida da temporada inicia com `0.0` (sem misturar temporadas anteriores);
- Todas as 6 colunas são cobertas pelo **Teste de Adulteração do Futuro** em `tests/test_no_leakage.py` (tolerância `0.0`).

---

## 3. Evidência Quantitativa (Teste A/B Controlado — `v2.1` vs. `v2.2`)

Em experimento controlado *Walk-Forward* (com *tuning* temporal estritamente `< 2025-26` e *Temperature Scaling*):

| Modelo | Features | Log-Loss Dev (`2023-25`) | Acurácia Holdout | Log-Loss Holdout | Acurácia 4 Temp. | Log-Loss 4 Temp. | Resíduo em Fav. `>=2 cw5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Controle `v2.1` | 72 | `0,5993` | `69,05%` | `0,5878` | `68,16%` | `0,5949` | `-5,45 pp` |
| **Candidato `v2.2` (`+close_wins 5j+10j`)** | **78** | **`0,5981`** | **`69,18%`** | **`0,5873`** | **`68,18%`** | **`0,5939`** | **`-3,30 pp`** |

- **Bootstrap Pareado (5.000 reamostragens nas 4 temporadas):** **95,2% de probabilidade** de a `v2.2` ter Log-Loss verdadeiramente menor que a `v2.1` ($\Delta \text{LL} = -0{,}00092$).
- **Redução do viés em sequências frágeis:** o erro sistemático de superconfiança sobre favoritos com $\ge 2$ vitórias apertadas caiu em **~40%** (`-5,45 pp → -3,30 pp`) porque o próprio modelo agora incorpora esse desconto na probabilidade final.
- **Parcimonioso:** apenas 6 variáveis simples, interpretáveis e com coerência física/estatística comprovada.

---

## 4. Explicabilidade no Relatório Diário (`explain.py` e `html_report.py`)

As 6 variáveis são agrupadas no motor de explicabilidade sob o 8º conceito intuitivo:
- **Conceito:** `"clutch"` → `"Estabilidade da Sequência (Vitórias Apertadas ≤ 5 pts)"`
- **Resumo legível:** `"Vitórias apertadas (≤5 pts): BOS 2/5j (3/10j) vs. LAL 0/5j (1/10j)"`
- **Grupo no relatório de avaliação (`avaliacao_v2.html`):** `"Sequência Frágil (v2.2)"`

---

## 5. Critérios de Aceite

- [x] Cálculo exato validado em testes unitários (vitórias `<= 5` pts contadas, vitórias `> 5` pts ignoradas, derrotas ignoradas, reset entre temporadas, jogos futuros herdando o último estado).
- [x] Zero *data leakage* provado pelo Teste de Adulteração do Futuro (`tests/test_no_leakage.py`, `check_exact=True`).
- [x] Explicabilidade integrada em `src/nba_previsao/reporting/explain.py` e `html_report.py`.
- [x] Modelo ativo retreinado (`treinar --versao v2`) e relatório diário gerado com a `v2.2`.
