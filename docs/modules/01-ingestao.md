# Spec do Módulo 1 — Ingestão de Dados (`01-ingestao.md`)

**Ciclo:** 3.1  
**Referência:** [02-arquitetura.md](../02-arquitetura.md)

---

## 1. Objetivo

Coletar automaticamente os dados oficiais de partidas da **Temporada Regular da NBA** (estatísticas de equipe por jogo + calendário de partidas futuras), salvar os dados brutos localmente na **Camada Bronze** (`data/raw/`) com **cache incremental**, transformar tudo em uma tabela limpa na **Camada Silver** (`data/processed/games.parquet`) e validar 100% do resultado pelo contrato `validate_silver_games`.

---

## 2. Como a NBA identifica cada tipo de jogo (Detalhe Técnico Importante!)

No Projeto 2, era necessário manter manualmente um dicionário de datas-limite para tentar separar a temporada regular dos playoffs. Usando os dados oficiais da NBA, existe uma regra muito mais limpa e exata no próprio **`GAME_ID`** (um código de 10 dígitos):

| Prefixo do `GAME_ID` | Tipo de Evento na NBA | Entra no nosso modelo? |
| :--- | :--- | :---: |
| `001...` | Pré-temporada (*Preseason*) | Não |
| **`002...`** | **Temporada Regular (*Regular Season*)** | **Sim (100% garantido!)** |
| `003...` | *All-Star Game* | Não |
| `004...` | *Playoffs* | Não |
| `005...` | *Play-In Tournament* | Não |
| `006...` | Final da Copa NBA (*NBA Cup Championship* — não conta para classificação) | Não |

Portanto, filtrar `game_id.startswith("002")` garante isolamento cirúrgico da Temporada Regular!

---

## 3. Fluxo Técnico (Bronze → Silver)

### 3.1. Coleta Histórica de Box Scores (`src/nba_previsao/ingest/nba_client.py`)
- Consulta `nba_api.stats.endpoints.LeagueGameFinder` filtrando `league_id_nullable="00"` e `season_type_nullable="Regular Season"`, uma temporada por vez.
- **Resiliência:**
  - *Timeout* explícito (30s) e pausa educada entre temporadas (`1,2s`) para respeitar o servidor da NBA.
  - Até 3 tentativas automáticas com espera crescente (*backoff*) em caso de falha momentânea de rede.
  - Se uma temporada configurada ainda não tiver iniciado (0 registros), registra aviso amigável e segue sem erro.
- **Cache incremental em Bronze:**
  - Cada temporada é salva em `data/raw/team_games_<temporada>.parquet` (ex.: `team_games_2024-25.parquet`).
  - Por padrão, temporadas encerradas que já existem no disco **não são baixadas de novo** — apenas a temporada atual (ou qualquer temporada ausente no disco) é buscada.
  - A flag `--forcar-historico` permite re-baixar tudo do zero quando desejado.

### 3.2. Coleta da Agenda Futura (`src/nba_previsao/ingest/schedule.py`)
- Consulta `nba_api.stats.endpoints.ScheduleLeagueV2` para a temporada ativa (`league_id="00"`, `season=cfg.current_season`).
  - *(Nota SDD: originalmente previmos a URL direta da CDN `cdn.nba.com`, mas no teste real ela retornou HTTP `403 Forbidden`; o endpoint oficial `ScheduleLeagueV2` da própria `nba_api` entrega exatamente a mesma agenda com estabilidade total).*
- Salva a versão bruta em `data/raw/schedule_latest.parquet`.
- Extrai apenas jogos da Temporada Regular (`gameId` começando com `"002"`) das 30 franquias oficiais da NBA, mantendo `game_id`, `season`, `game_date`, `home_team_id`, `home_team_abbr`, `away_team_id`, `away_team_abbr` e `game_status` (`1` = agendado, `2` = ao vivo, `3` = encerrado).

### 3.3. Transformação para a Camada Silver (`src/nba_previsao/ingest/pipeline.py`)
1. **União Mandante × Visitante (incluindo jogos em quadra neutra):** na `nba_api`, cada partida encerrada vem em **2 linhas**:
   - Em jogos normais: o mandante traz `"CASA vs. VISITANTE"` e o visitante traz `"VISITANTE @ CASA"`.
   - Em jogos de **quadra neutra** (ex.: NBA Paris, Cidade do México e semifinais da Copa NBA em Las Vegas), **as duas linhas** vêm no formato `"VISITANTE @ CASA"`. Por isso, quando há `" @ "`, comparamos `TEAM_ABBREVIATION` com o time à esquerda (visitante) e à direita (mandante oficial). Assim recuperamos **100% das partidas** sem perder nenhum jogo!
2. **Alvo (`home_win`):**
   - Jogos encerrados (`is_completed = True`): `1` se `home_pts > away_pts`, `0` caso contrário (tipo `Int8` anulável).
   - Jogos futuros/agendados (presentes na agenda, mas ainda não presentes nos box scores encerrados): `is_completed = False`, `home_win = <NA>`, e todas as estatísticas de box score como `NaN`.
3. **Deduplicação e Ordenação:** remove qualquer sobreposição entre agenda e box scores (se um jogo já terminou e está nos box scores, prevalece o registro completo encerrado) e ordena por `game_date`, `game_id`.
4. **Validação de Contrato:** chama `validate_silver_games(df)` antes de gravar `data/processed/games.parquet`. Se houver qualquer inconsistência, falha imediatamente sem sobrescrever a base limpa.

---

## 4. Interface CLI

Conectar o comando `atualizar` em `src/nba_previsao/cli.py`:

```powershell
.venv\Scripts\python.exe -m nba_previsao atualizar
.venv\Scripts\python.exe -m nba_previsao atualizar --forcar-historico
```

Ao concluir, o terminal exibe um resumo claro:
- Total de temporadas carregadas;
- Total de jogos encerrados e período (`data_min` até `data_max`);
- Total de jogos futuros agendados (e quantos jogos existem para a próxima rodada);
- Caminho do arquivo Silver salvo.

---

## 5. Critérios de Aceite

- [ ] Testes unitários (`tests/test_ingest.py`) validando o pareamento `" vs. "` / `" @ "`, filtro `002...`, mesclagem com jogos futuros sem sobrescrever jogos encerrados e validação pelo contrato Silver.
- [ ] Execução real de `python -m nba_previsao atualizar` baixando os dados da NBA, gravando Bronze/Silver em Parquet e passando 100% no contrato `validate_silver_games`.
