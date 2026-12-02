# Spec da v2 — Estatísticas de Jogadores, Rotação e Impacto de Lesões (`05-jogadores-e-lesoes.md`)

**Etapa:** 5 (Evolução v1 → v2)  
**Referência:** [00-constituicao.md](../00-constituicao.md), [01-spec-produto.md](../01-spec-produto.md) e [03-modelagem.md](03-modelagem.md)

---

## 1. Objetivo Científico da v2

A **v1** atingiu **68,22% de acurácia** e **Log-Loss `0,6017`** no Holdout (`0,6057` em 4 temporadas / 3.986 jogos) olhando apenas estatísticas de **equipe + calendário**. Porém, a v1 é "cega" para **quem está em quadra naquela noite**: se o melhor jogador do time machuca ou é poupado em *back-to-back*, a v1 não sabe!

Na **v2**, vamos responder de forma científica e honesta à pergunta:
> *"Adicionar estatísticas individuais dos jogadores, forma recente do elenco, histórico contra o adversário e impacto de desfalques/lesões melhora ou piora o modelo frente à v1 nos mesmos 3.986 jogos?"*

---

## 2. Fontes de Dados Validadas (100% Gratuitas)

1. **Box Scores Individuais Históricos (`src/nba_previsao/ingest/players_client.py`):**
   - Endpoint oficial **`nba_api.stats.endpoints.LeagueGameLog(player_or_team_abbreviation="P", season_type_all_star="Regular Season")`**.
   - **1 única chamada por temporada** retorna todos os jogos de todos os jogadores (`~25.000` registros/temporada completa, `~6.500` na temporada atual `2026-27`).
   - Cache incremental em Bronze: `data/raw/player_games_<temporada>.parquet` (temporadas encerradas ficam no disco e não são re-baixadas!).
2. **Injury Report Diário em Tempo Real (`src/nba_previsao/ingest/injuries.py`):**
   - Endpoint público estruturado da ESPN NBA (`site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries`).
   - Retorna todos os jogadores atualmente listados como `Out`, `Doubtful`, `Questionable`, `Day-To-Day` ou `Probable`, mapeados para as 30 siglas oficiais da NBA (`BOS`, `LAL`, `HOU`, etc.).
   - Salvo diariamente em `data/raw/injuries_latest.parquet` com tolerância a falhas (se estiver offline, usa o último arquivo salvo ou assume elenco completo com aviso no relatório).

---

## 3. Conceitos Estatísticos da v2 (Explicados de Forma Didática)

### 3.1. Como resumir a qualidade de um jogador em 1 número? **Game Score (John Hollinger)**
Em vez de jogar 15 estatísticas por jogador para 12 jogadores (= 180 colunas e *overfitting* garantido!), usamos o **Game Score (`GmSc`)**, métrica clássica da NBA criada por John Hollinger para medir a contribuição total de um jogador numa partida:

$$\text{GmSc} = \text{PTS} + 0{,}4\cdot\text{FGM} - 0{,}7\cdot\text{FGA} - 0{,}4\cdot(\text{FTA}-\text{FTM}) + 0{,}7\cdot\text{OREB} + 0{,}3\cdot\text{DREB} + \text{STL} + 0{,}7\cdot\text{AST} + 0{,}7\cdot\text{BLK} - 0{,}4\cdot\text{PF} - \text{TOV}$$

- **Intuição rápida:** uma partida média de jogador titular vale cerca de `10` a `14` de `GmSc`; uma grande atuação de astro vale `25` a `35+`; uma noite ruim vale `< 5`.
- Combinamos o `GmSc` médio recente de cada jogador com seus **minutos médios (`MIN`)** e **`PLUS_MINUS`** nos últimos **15 jogos do time** (estritamente *antes* da partida!).

---

### 3.2. O "Segredo" do Treinamento: Reconstrução Histórica de Desfalques (Zero *Data Leakage*!)

> **Atenção — armadilha clássica de *Data Leakage* que vamos evitar!**  
> Para prever um jogo de **hoje**, sabemos *antes da bola subir* quem está fora (pelo *Injury Report*), mas **não sabemos** quanto tempo cada jogador vai jogar nem quantos pontos fará hoje!  
> Portanto, no histórico (6.446 jogos), **NUNCA** podemos usar os pontos ou minutos que o jogador fez *naquele jogo* como feature — podemos usar **apenas a lista de quem estava ativo (disponível) vs. ausente** cruzada com o histórico **anterior** (`< game_date`) daqueles jogadores!

**Como reconstruímos a rotação e os desfalques em cada jogo $i$ na data $D$:**
1. Olhamos os **últimos 15 jogos concluídos da equipe antes da data $D$** e montamos o "elenco de rotação esperado" daquele time (jogadores que entraram em quadra recentemente pelo time, com sua média pré-jogo de `MIN` e `GmSc` calculadas estritamente com jogos `< D`).
2. **Quem desfalcou o jogo $i$?**
   - **Nos jogos históricos (`is_completed = True`):** se um jogador da rotação esperada da equipe **não entrou em quadra** (`0` minutos naquele `game_id`), sua disponibilidade naquela noite foi `0,0` (ausente); se jogou, foi `1,0` (disponível).
   - **Nos jogos futuros (`is_completed = False`, ex.: rodada de hoje):** consultamos o **Injury Report** do dia e aplicamos **Valor Esperado (Esperança Matemática)**:
     - Não listado / `Available` → `p_jogar = 1,00`
     - `Probable` → `p_jogar = 0,85`
     - `Questionable` / `Day-To-Day` → `p_jogar = 0,50`
     - `Doubtful` → `p_jogar = 0,20`
     - `Out` / `Suspension` → `p_jogar = 0,00`

*(Nota honesta para estudo: nos jogos históricos, `0` minutos significa ausência certa `0%`, enquanto na previsão de hoje alguns jogadores estão em `Day-To-Day`/`50%`. Essa pequena diferença entre "escalação confirmada" e "relatório pré-jogo" é conhecida na literatura como **incerteza de pré-jogo** — quanto mais perto do horário da partida você rodar `atualizar` + `prever`, mais próximo de 100% preciso o Injury Report fica!)*

---

## 4. As Novas Variáveis de Jogadores & Elenco da v2 (`PLAYER_FEATURES_V2`)

Para cada time (Mandante `home_` e Visitante `away_`) + diferenciais (`diff_`), geraremos um bloco enxuto e poderoso (apenas **~15 novas variáveis**, evitando explodir a dimensionalidade!):

1. **Força do Elenco Disponível (`avail_gmsc_top8`):** soma do `GmSc` médio pré-jogo dos 8 melhores jogadores **disponíveis** do time naquela noite (ponderada por `p_jogar` no futuro).
2. **Impacto Perdido por Desfalques (`missing_gmsc`):** soma do `GmSc` médio pré-jogo dos jogadores da rotação que estão **fora** (ou fração esperada `1 - p_jogar`).
3. **% de Produção / Minutos Ausentes (`missing_impact_pct`):** fração do `GmSc` total da rotação que o time perdeu por lesão/desfalque naquela noite (`0,0` = elenco completo; `0,35` = perdeu 35% da força do time!).
4. **Ausência do Craque #1 (`top1_player_missing`):** fração de ausência (`0` a `1`) do jogador de maior `GmSc` médio da equipe! *(Na NBA, perder o astro #1 muda totalmente o jogo!)*
5. **Forma Curta do Núcleo Disponível (`avail_top3_form_ewm5`):** média de `GmSc` nos últimos 5 jogos dos **3 principais jogadores disponíveis** (mede se as estrelas que vão jogar hoje estão em fase quente ou fria!).
6. **Histórico dos Jogadores Disponíveis contra o Adversário (`avail_vs_opp_gmsc`):** média histórica pré-jogo de `GmSc` dos jogadores disponíveis especificamente quando enfrentaram aquele adversário (com recuo suave para a média geral do jogador quando há poucos jogos contra aquele time — *Empirical Bayes Shrinkage*, outro conceito clássico de estatística!).
7. **Diferenciais (`Casa - Visitante`):**
   - `diff_avail_gmsc_top8`
   - `diff_missing_gmsc` *(positivo significa que o mandante perdeu MAIS — favorece visitante!)*
   - `diff_missing_impact_pct`
   - `diff_top1_missing`
   - `diff_avail_top3_form_ewm5`
   - `diff_avail_vs_opp_gmsc`

---

## 5. Teste Científico A/B: v1 vs. v2 (Sem Achismo!)

No backtest cronológico (*Walk-Forward* em 4 temporadas = 3.986 jogos e Holdout = 1.526 jogos), compararemos **exatamente a mesma régua**:
- **v1 (`54` features de equipe/Elo/fadiga)** vs. **v2 (`54 + ~15` features com jogadores/lesões)**;
- Testando o **Ensemble 3 Famílias (`70% LogReg + 20% RF + 10% SVM`)** e todas as 5 famílias tunadas;
- **Regra da Constituição (Princípio 4):** a v2 só substitui a v1 como modelo ativo se **comprovadamente melhorar Log-Loss e/ou Acurácia** no Holdout e nas 4 temporadas! E o relatório `relatorios/avaliacao_v2.md` documentará exatamente quanto cada variável de jogador/lesão agregou (ou não) — e no relatório diário `previsoes_YYYY-MM-DD.md` passaremos a exibir a **seção de Situação do Elenco / Desfalques do Dia**!

---

## 6. Plano de Implementação da v2 (em 4 passos limpos)

1. **Passo 5.1 — Ingestão v2:** `players_client.py` (box scores individuais 2021-22..2026-27 em cache Bronze) + `injuries.py` (ESPN Injury Report diário) + testes.
2. **Passo 5.2 — Features de Jogadores (`src/nba_previsao/features/players.py`):** cálculo de `GmSc`, rotação pré-jogo, reconstrução histórica de desfalques, Valor Esperado nos jogos futuros + **Teste de Adulteração do Futuro (`test_no_leakage_v2`)**!
3. **Passo 5.3 — Experimento A/B (`v1` vs. `v2`):** treino, tuning temporal e relatório comparativo `relatorios/avaliacao_v2.md`.
4. **Passo 5.4 — Relatório Diário v2:** adicionar a lista real de desfalques/lesões por jogo em `relatorios/previsoes_YYYY-MM-DD.md` e integrar tudo nos comandos `atualizar`, `treinar` e `prever`!
