# Spec do Módulo 2 — Engenharia de Variáveis (`02-features.md`)

**Ciclo:** 3.2  
**Referência:** [00-constituicao.md](../00-constituicao.md), [01-spec-produto.md](../01-spec-produto.md) e [02-arquitetura.md](../02-arquitetura.md)

---

## 1. Objetivo

Transformar a tabela limpa da Camada Silver (`data/processed/games.parquet`) na tabela de modelagem da **Camada Gold** (`data/features/matchup_features_v1.parquet`), contendo variáveis ricas de força relativa, eficiência, momento, fadiga e confronto direto — **100% calculadas com informações conhecidas antes do início de cada partida (zero *data leakage*)**.

---

## 2. Regra de Ouro Temporal (Como evitamos vazamento de dados)

Para qualquer partida $i$ que ocorre na data $D$:
1. **Elo:** primeiro lemos a nota atual dos dois times (`home_elo_pre`, `away_elo_pre`); **somente depois**, se `is_completed=True`, atualizamos as notas com o resultado da partida $i$.
2. **Médias Móveis / EWMA / Temporada / H2H:** usamos **apenas jogos com `is_completed=True` e anteriores** ao jogo $i$ (`shift(1)`). Jogos futuros (`is_completed=False`) herdam automaticamente o último estado pré-jogo conhecido do time sem corromper médias com `NaN`.
3. **Calendário / Fadiga:** usa exclusivamente as **datas e mandos** da agenda oficial (informação pública conhecida antes de qualquer placar).

---

## 3. Os 5 Blocos de Variáveis da v1 (Fórmulas Explicadas)

### Bloco 1 — Rating Elo Dinâmico (`src/nba_previsao/features/elo.py`)
- **Nota inicial:** todos os 30 times começam com `1500,0`.
- **Vantagem de mando (HCA):** `+70,0` pontos somados ao mandante apenas no cálculo da probabilidade esperada.
- **Probabilidade esperada de vitória do mandante:**
  $$P_{\text{elo}}(\text{Casa}) = \frac{1}{1 + 10^{-(\text{Elo}_{\text{casa}} + 70 - \text{Elo}_{\text{visitante}}) / 400}}$$
- **Multiplicador de Margem de Vitória (MOV):** recompensa vitórias mais folgadas com ganho logarítmico (evitando peso exagerado em placares elásticos) e desconta o efeito de um time muito forte bater um muito fraco:
  $$\text{MOV} = \frac{(|\text{pts\_casa} - \text{pts\_visitante}| + 3)^{0{,}8}}{7{,}5 + 0{,}006 \cdot (\text{Elo}_{\text{vencedor}} - \text{Elo}_{\text{perdedor}})}$$
- **Atualização pós-jogo ($K = 20$):**
  $$\Delta = 20 \cdot \text{MOV} \cdot (y_{\text{casa}} - P_{\text{elo}}(\text{Casa}))$$
  - Novo Elo Casa: $\text{Elo}_{\text{casa}} + \Delta$
  - Novo Elo Visitante: $\text{Elo}_{\text{visitante}} - \Delta$
  - *Conservação:* o que um time ganha é exatamente o que o outro perde (a média da liga continua `1500,0`).
- **Regressão à média entre temporadas:** ao virar a temporada, cada time puxa 25% de volta para `1500,0`:
  $$\text{Elo}_{\text{novo\_ano}} = 0{,}75 \cdot \text{Elo}_{\text{fim\_ano}} + 0{,}25 \cdot 1500$$
- **Features geradas:** `home_elo_pre`, `away_elo_pre`, `diff_elo_pre`, `elo_home_win_prob`.

---

### Bloco 2 — Eficiência por 100 Posses e *Four Factors* (`src/nba_previsao/features/efficiency.py`)
Calculados jogo a jogo a partir do *box score* de cada partida encerrada:
- **Posses estimadas do time:**
  $$\text{Poss} = \text{FGA} - \text{OREB} + \text{TOV} + 0{,}44 \cdot \text{FTA}$$
  *(O fator `0,44` é a constante clássica da NBA porque nem todo lance livre encerra uma posse — existem faltas técnicas, "and-one" e sequências de 3 lances livres).*
- **Ritmo do jogo (`pace`):** média das posses estimadas dos dois times na partida.
- **Eficiência por 100 posses:**
  - `off_rtg = 100 * pts / pace`
  - `def_rtg = 100 * opp_pts / pace`
  - `net_rtg = off_rtg - def_rtg`
- **Os 4 Fatores de Dean Oliver (Ataque e Defesa):**
  1. `efg_pct = (fgm + 0,5 * fg3m) / fga` — aproveitamento efetivo valorizando bolas de 3;
  2. `tov_pct = tov / (fga + 0,44 * fta + tov)` — taxa de posses desperdiçadas;
  3. `orb_pct = oreb / (oreb + opp_dreb)` — taxa de rebotes ofensivos capturados;
  4. `ftr = fta / fga` — taxa de idas à linha do lance livre;
  - Complementos de estilo: `fg3_rate = fg3a / fga` e `ast_ratio = ast / fgm`.

---

### Bloco 3 — Médias Exponenciais (EWMA), Temporada e Mando (`src/nba_previsao/features/rolling.py`)
Para capturar **fase recente** vs. **qualidade estável**, aplicamos sobre a série cronológica de cada time (dentro da temporada, sempre com `shift(1)`):
- **Janela curta (`EWMA span=5`):** `net_rtg_ewm5`, `off_rtg_ewm5`, `def_rtg_ewm5`, `efg_ewm5`, `pts_margin_ewm5`, `win_rate_ewm5`.
- **Janela média (`EWMA span=15`):** `net_rtg_ewm15`, `off_rtg_ewm15`, `def_rtg_ewm15`, `pace_ewm15`, todos os 4 Fatores ofensivos e defensivos (`efg`, `opp_efg`, `tov_pct`, `opp_tov_pct`, `orb_pct`, `opp_orb_pct`, `ftr`, `opp_ftr`) e `win_rate_ewm15`.
- **Acumulado da temporada (`expanding`):** `season_win_pct`, `season_net_rtg`, `season_games_played`.
- **Estabilidade da Sequência / *Clutch Luck* (`v2.2` — ver [07-sequencia-fragil.md](07-sequencia-fragil.md)):** `close_wins_5` e `close_wins_10` (contagem pré-jogo de vitórias por $\le 5$ pontos nos últimos 5 e 10 jogos da temporada, mais os diferenciais `diff_close_wins_5` e `diff_close_wins_10`).
- **Desempenho por mando (Casa / Fora — últimos 10 jogos no mesmo mando):**
  - `home_venue_win_rate_10`, `home_venue_net_rtg_10`
  - `away_venue_win_rate_10`, `away_venue_net_rtg_10`
- **Features do Baseline Projeto 2 (para comparação justa no Ciclo 3.3):**
  - `p2_vit_casa_5`, `p2_vit_visitante_5`, `p2_media_saldo_pontos_5` e `p2_vit_diretas_3` (todas reconstruídas sem *data leakage*).

---

### Bloco 4 — Fadiga, Descanso e Calendário (`src/nba_previsao/features/schedule_fatigue.py`)
- `home_rest_days`, `away_rest_days`: dias desde a última partida na temporada (limitado ao teto de `7` dias).
- `home_is_b2b`, `away_is_b2b`: `1` se jogou ontem (`rest_days == 1`), `0` caso contrário.
- `home_games_last_7d`, `away_games_last_7d`: quantidade de jogos disputados nos últimos 7 dias (excluindo hoje).
- `home_is_3in4`, `away_is_3in4`: `1` se for o 3º jogo em 4 noites (`>= 2` jogos nos últimos 3 dias).
- `away_road_trip_len`: número de jogos consecutivos do visitante jogando fora de casa (incluindo o jogo atual).
- Diferenciais: `diff_rest_days`, `diff_games_last_7d`, `ctx_b2b_advantage = away_is_b2b - home_is_b2b`.

---

### Bloco 5 — Confronto Direto (H2H) e Diferenciais (`h2h.py` e `builder.py`)
- `h2h_home_win_rate_5`: aproveitamento do mandante nos últimos 5 encontros concluídos contra esse adversário.
- `h2h_home_margin_5`: saldo médio de pontos do mandante nesses últimos 5 encontros.
- `h2h_games_count_5`: quantidade de confrontos prévios disponíveis (0 a 5).
- `ctx_season_progress`: progresso aproximado da temporada (`min(média_jogos / 82, 1.0)`).
- **Diferenciais (`diff_* = home_* - away_*`)** para Elo, Net/Off/Def Ratings, Four Factors, aproveitamento da temporada, desempenho por mando e descanso.

---

## 4. Critérios de Aceite

- [ ] `tests/test_elo.py`: prova conservação da soma dos Elos, subida/descida correta após vitórias, efeito do MOV e regressão de 25% entre temporadas.
- [ ] `tests/test_efficiency.py`: prova exatidão manual de Posses, `ORtg`, `DRtg`, `eFG%`, `TOV%`, `ORB%` e `FTr`.
- [ ] `tests/test_no_leakage.py`: **Teste de Adulteração do Futuro** — modifica propositalmente todos os placares e box scores em `game_date >= D` para valores extremos (`500 x 0`) e prova que **nenhuma** feature nos jogos `game_date <= D` sofre alteração (tolerância `0.0`).
- [ ] Geração da tabela Gold real (`data/features/matchup_features_v1.parquet`) sobre os 6.446 jogos encerrados + 930 futuros e inspeção detalhada de **1 jogo real da rodada de hoje**.
