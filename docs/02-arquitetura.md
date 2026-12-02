# Arquitetura e Contratos de Dados — NBA Previsão (`02-arquitetura.md`)

**Status:** Rascunho para revisão (Etapa 2)  
**Baseado em:** [00-constituicao.md](00-constituicao.md) e [01-spec-produto.md](01-spec-produto.md)

> **O que é este documento?**  
> Na Etapa 1 definimos **o que** o sistema precisa fazer. Agora, na Etapa 2, desenhamos **como** as peças vão se encaixar: de onde vêm os dados, como serão guardados no computador, qual é a estrutura de pastas em Python, quais são os "contratos" (formatos exatos) de cada tabela e como garantimos tecnicamente que nunca haverá vazamento de dados (*data leakage*).

---

## 1. Visão Geral da Arquitetura (Fluxo de Dados)

Em Engenharia de Dados e Machine Learning, é boa prática separar o projeto em **etapas independentes** em vez de colocar tudo em um único script gigante. Assim, se você quiser testar uma variável nova ou um modelo novo, não precisa baixar os dados da internet outra vez.

Nosso sistema segue um fluxo em **4 estágios** e guarda os dados em **3 camadas** (padrão conhecido no mercado como **Arquitetura Medallion: Bronze → Silver → Gold**):

```text
  [Fontes Externas]         (1) INGESTÃO            (2) FEATURES             (3) MODELAGEM           (4) RELATÓRIO
  ─────────────────        ──────────────          ──────────────           ───────────────         ───────────────
  nba_api (stats)   ───▶   data/raw/       ───▶    data/processed/  ───▶    data/features/   ───▶   models/
  CDN NBA (agenda)         (Camada Bronze)         (Camada Silver)          (Camada Gold)           (modelo + calib.)
  Injury Report(v2)        Dados brutos            1 linha = 1 jogo         Features limpas               │
                           por temporada           (só Temp. Regular)       (zero leakage)                ▼
                                                                                                    relatorios/
                                                                                                    previsoes_DATA.md
```

### Por que usar essas 3 camadas de dados (Bronze, Silver, Gold)?
- **Camada Bronze (`data/raw/`):** é a cópia fiel do que veio da API da NBA. Se descobrirmos um bug na limpeza ou quisermos criar uma estatística nova amanhã, os dados originais já estão salvos no seu computador — sem depender da internet nem correr risco de bloqueio (*rate-limit*).
- **Camada Silver (`data/processed/`):** dados já limpos, padronizados e conferidos. Aqui, cada linha representa **uma partida completa** (com as colunas do mandante e do visitante lado a lado), garantidamente apenas da **Temporada Regular**.
- **Camada Gold (`data/features/`):** tabela pronta para o Machine Learning. Contém apenas informações **conhecidas antes da bola subir** (Elo pré-jogo, médias móveis até a véspera, fadiga, etc.) e o alvo `target_home_win`.

### Por que salvar em arquivos `.parquet` em vez de `.csv`?
- **Parquet** é um formato colunar padrão em Ciência de Dados:
  - Preserva automaticamente os tipos das colunas (datas continuam sendo datas, inteiros continuam inteiros — sem bugs de conversão de texto).
  - Ocupa **5x a 10x menos espaço** em disco e é muito mais rápido para o `pandas` ler do que CSV.
  - (E sempre podemos exportar um resumo em Markdown ou CSV se você quiser abrir no Excel para estudar!).

---

## 2. Estratégia de Fontes de Dados (100% Gratuitas)

No Projeto 2, a coleta era feita raspando tabelas HTML do Basketball-Reference (que hoje aplica limites rígidos de acesso e só entrega o placar básico na página de calendário). No novo projeto, vamos usar **fontes estruturadas oficiais da própria NBA**:

| Necessidade | Fonte Escolhida | Versão | Por que essa fonte? |
| :--- | :--- | :---: | :--- |
| **Jogos encerrados + estatísticas de time (box scores)** | Biblioteca Python **`nba_api`** (endpoint `LeagueGameFinder`) | **v1** | Uma única requisição por temporada já traz todos os jogos da **Temporada Regular** (`Regular Season`) com `PTS`, `FGM`, `FGA`, `FG3M`, `FG3A`, `FTM`, `FTA`, `OREB`, `DREB`, `TOV`, `AST`, etc. — tudo que precisamos para calcular Posses, ORtg, DRtg e Four Factors! |
| **Calendário de jogos de hoje e futuros** | **`nba_api`** (endpoint `ScheduleLeagueV2`) | **v1** | Retorna toda a agenda oficial da temporada em andamento (datas, mandante, visitante e status do jogo) sem bloqueio `403` da CDN direta. |
| **Box scores individuais históricos** | **`nba_api`** (endpoint `LeagueGameLog` por jogador) | **v2** | Uma chamada por temporada retorna minutos e estatísticas de todos os jogadores em cada partida, permitindo reconstruir historicamente quem desfalcou cada time. |
| **Status diário de lesões (*Injury Report*)** | Relatório oficial da NBA / endpoint público de lesões (ESPN) | **v2** | Informa quem está `Out`, `Doubtful`, `Questionable` ou `Probable` antes da rodada do dia. |

### Janela Histórica e Atualização Incremental
- **Temporadas na base:** de **`2021-22` até a temporada atual** (cerca de 5 a 6 temporadas regulares completas → mais de 6.000 jogos).
  - *Por que começar em `2021-22`?* Dá histórico suficiente para o **Rating Elo** estabilizar e para fazermos múltiplos blocos de validação temporal, mantendo o estilo moderno da NBA (alto volume de bolas de 3 e ritmo atual).
- **Atualização incremental inteligente:**
  - Temporadas já encerradas são baixadas **uma única vez** e ficam congeladas em `data/raw/`.
  - Quando você rodar `atualizar` no terminal todo dia, o sistema **só baixa a temporada em andamento** e o calendário atualizado — levando apenas alguns segundos!
- **Resiliência:** todas as chamadas HTTP terão *timeout* configurado, pausas educadas entre requisições e tentativas automáticas (*retry* com espera progressiva) caso a API da NBA oscile.

---

## 3. Estrutura de Pastas do Projeto Python

Usaremos o padrão moderno **`src/` layout**, que evita erros de importação no Python e facilita os testes automatizados. Note que a **v2** já tem seus arquivos previstos, para que não precisemos "quebrar" a v1 quando chegarmos lá:

```text
nba-previsao/
├── docs/                              # Documentação SDD e guias didáticos
│   ├── 00-constituicao.md             # Regras permanentes do projeto
│   ├── 01-spec-produto.md             # O quê construir (v1 e v2) e métricas
│   ├── 02-arquitetura.md              # Este documento (arquitetura e contratos)
│   └── modules/                       # Specs detalhadas de cada módulo (Etapa 3+)
│
├── data/                              # Dados locais em Parquet (ignorados no Git)
│   ├── raw/                           # Bronze: dados brutos por temporada
│   ├── processed/                     # Silver: partidas limpas (1 linha = 1 jogo)
│   └── features/                      # Gold: dataset de features (zero leakage)
│
├── models/                            # Modelos treinados (.joblib) + metadados (.json)
├── relatorios/                        # Relatórios Markdown gerados para você ler
│
├── src/
│   └── nba_previsao/
│       ├── __init__.py
│       ├── __main__.py                # Permite rodar: python -m nba_previsao
│       ├── cli.py                     # Comandos do terminal (atualizar, treinar, prever)
│       ├── config.py                  # Caminhos, temporadas, hiperparâmetros globais
│       ├── schemas.py                 # Contratos de dados e validações de integridade
│       │
│       ├── ingest/                    # MÓDULO 1 — Coleta e persistência
│       │   ├── nba_client.py          # Cliente resiliente para a nba_api
│       │   ├── schedule.py            # Coleta da agenda de jogos futuros (CDN NBA)
│       │   ├── pipeline.py            # Orquestra atualização incremental Bronze -> Silver
│       │   └── injuries.py            # [v2] Coleta do Injury Report diário
│       │
│       ├── features/                  # MÓDULO 2 — Engenharia de Variáveis
│       │   ├── elo.py                 # Rating Elo dinâmico (com margem e regressão)
│       │   ├── efficiency.py          # Estimativa de Posses, ORtg, DRtg, Four Factors
│       │   ├── rolling.py             # Médias móveis e EWMA (janelas 5, 15, temporada)
│       │   ├── schedule_fatigue.py    # Descanso, Back-to-Back, densidade, road trip
│       │   ├── h2h.py                 # Confronto direto (Head-to-Head)
│       │   ├── players.py             # [v2] Rotação, impacto de elenco e desfalques
│       │   └── builder.py             # Monta a tabela Gold unindo todos os blocos
│       │
│       ├── modeling/                  # MÓDULO 3 — Treino, Backtest e Calibração
│       │   ├── splits.py              # Divisão temporal Walk-Forward
│       │   ├── baseline.py            # Reprodução justa do Baseline (Projeto 2)
│       │   ├── train.py               # Comparativo multi-famílias (LogReg, SVM, RF, LGBM, XGB, MLP) + Ensemble
│       │   ├── calibration.py         # Calibração de probabilidades (Sigmoid / Isotonic)
│       │   └── evaluation.py          # Acurácia, Log-Loss, Brier, ROC-AUC, Calibração
│       │
│       └── reporting/                 # MÓDULO 4 — Previsão Diária e Markdown
│           ├── predict.py             # Gera previsões calibradas para a data escolhida
│           ├── explain.py             # Calcula os fatores principais de cada palpite
│           └── markdown_report.py     # Gera o arquivo relatorios/previsoes_YYYY-MM-DD.md
│
├── tests/                             # Testes automatizados (pytest)
│   ├── test_schemas.py                # Verifica integridade dos contratos de dados
│   ├── test_elo.py                    # Valida matemática do Elo (conservação e direção)
│   ├── test_efficiency.py             # Valida fórmulas de Posses e Four Factors
│   ├── test_no_leakage.py             # Prova automatizada de ZERO data leakage
│   └── test_end_to_end.py             # Testa o fluxo completo com dados sintéticos
│
├── pyproject.toml                     # Definição do pacote Python e dependências
└── .gitignore                         # Mantém dados temporários/venv fora do Git
```

---

## 4. Contratos de Dados (O "Coração" do SDD)

> **O que é um Contrato de Dados?**  
> É uma definição formal das colunas, tipos e regras que cada tabela precisa obedecer. Se uma API mudar um nome de coluna ou vier com um número negativo impossível, o contrato acusa o erro imediatamente — em vez de deixar o modelo aprender lixo silenciosamente.

### Contrato 1 — Camada Silver (`data/processed/games.parquet`)
Cada linha representa **uma partida oficial da Temporada Regular** (já encerrada **ou** agendada no futuro).

| Coluna | Tipo | Regra / Descrição |
| :--- | :--- | :--- |
| `game_id` | `str` | Chave primária única oficial da NBA (ex.: `"0022500412"`). Nunca se repete. |
| `season` | `str` | Temporada no padrão da liga (ex.: `"2025-26"`). |
| `game_date` | `date` | Data oficial da partida (horário dos EUA / calendário da NBA). |
| `home_team_id` | `int` | ID numérico oficial do time mandante (30 franquias). |
| `home_team_abbr` | `str` | Sigla de 3 letras (ex.: `"BOS"`, `"LAL"`). |
| `away_team_id` | `int` | ID numérico oficial do time visitante. |
| `away_team_abbr` | `str` | Sigla de 3 letras do visitante. |
| `is_completed` | `bool` | `True` se o jogo já terminou com placar final; `False` se é jogo futuro/agendado. |
| `home_pts`, `away_pts` | `float` (nullable) | Pontos finais. Obrigatório se `is_completed=True`; `NaN` se `is_completed=False`. |
| `home_win` | `Int8` (nullable) | `1` se `home_pts > away_pts`, `0` se visitante venceu, **`<NA>` (nulo) se jogo futuro**. |
| `home_fgm`, `home_fga`, `home_fg3m`, `home_fg3a`, `home_ftm`, `home_fta`, `home_oreb`, `home_dreb`, `home_tov`, `home_ast` | `float` (nullable) | Estatísticas do *box score* do mandante (e colunas equivalentes `away_*` para o visitante). Preenchidas apenas quando `is_completed=True`. |

> **Regra de integridade:** `home_team_id != away_team_id`, nenhuma linha duplicada por `game_id`, e se `is_completed=False`, então `home_win` **deve** ser nulo (corrigindo definitivamente o bug do Projeto 2!).

---

### Contrato 2 — Camada Gold (`data/features/matchup_features_v1.parquet`)
Cada linha corresponde ao mesmo `game_id` da Silver, contendo **apenas variáveis conhecidas antes do jogo começar**.

As colunas seguem uma convenção de nomes que facilita a leitura e a explicabilidade:
- `home_*` → estatística pré-jogo do mandante (ex.: `home_elo_pre`, `home_net_rtg_ewm15`, `home_is_b2b`).
- `away_*` → estatística pré-jogo do visitante (ex.: `away_elo_pre`, `away_net_rtg_ewm15`, `away_is_b2b`).
- `diff_*` → diferencial `Casa - Visitante` (ex.: `diff_elo_pre`, `diff_net_rtg_ewm15`, `diff_rest_days`).
- `h2h_*` → histórico de confronto direto anterior (ex.: `h2h_home_win_rate_5`, `h2h_home_margin_5`).
- `ctx_*` → contexto geral da partida (ex.: `ctx_season_progress`, indicando se estamos no início, meio ou reta final da temporada).
- `target_home_win` → cópia de `home_win` (nula para jogos futuros).

*(Na v2, o arquivo `matchup_features_v2.parquet` herda todas as colunas da v1 e adiciona o bloco `roster_*` / `diff_missing_impact`, preservando compatibilidade total).*

---

### Contrato 3 — Artefato de Modelo (`models/active_model/`)
Quando rodamos `treinar`, o sistema salva dois arquivos juntos:
1. **`model.joblib`:** objeto único contendo o `Pipeline` completo (`SimpleImputer` + `StandardScaler` quando aplicável + Modelo/Ensemble + Calibrador de Probabilidades).
2. **`metadata.json`:** ficha técnica legível contendo:
   - versão (`v1` ou `v2`),
   - data/hora do treino e última data de jogo usada no treino,
   - lista ordenada exata das `feature_names` esperadas,
   - métricas obtidas na validação *Walk-Forward* (`accuracy`, `log_loss`, `brier_score`, `roc_auc`),
   - comparação direta com o Baseline do Projeto 2.

---

## 5. Arquitetura Anti-*Data Leakage* (Como provamos que não há trapaça)

Vazamento de dados é o erro mais silencioso e comum em projetos de previsão esportiva. Para impedir que ele aconteça, combinaremos **4 travas estruturais**:

1. **Deslocamento temporal explícito (`shift(1)`):**  
   Para calcular qualquer média móvel (ex.: últimos 5 ou 15 jogos de um time), ordenamos os jogos do time por data e deslocamos a série em 1 posição (`shift(1)`). Assim, o jogo #20 só enxerga até o jogo #19.
2. **Separação "Pré-Jogo" vs. "Pós-Jogo" no Rating Elo:**  
   No algoritmo do Elo, percorremos os jogos em ordem cronológica estrita:
   - Passo A: **registramos** o Elo atual dos dois times como feature daquele jogo (`home_elo_pre`, `away_elo_pre`).
   - Passo B: **somente se `is_completed=True`**, olhamos o placar e atualizamos o Elo para as próximas datas.
3. **Pré-processamento dentro de `sklearn.pipeline.Pipeline`:**  
   Imputação de valores ausentes e escalonamento ficam **dentro** do `Pipeline`. Durante o backtest *Walk-Forward*, em cada janela o `fit` roda exclusivamente no passado e o `transform` no futuro.
4. **Teste automatizado de "Adulteração do Futuro" (`tests/test_no_leakage.py`):**  
   Escreveremos um teste automático no `pytest` que faz a seguinte prova:
   - Escolhe uma data de corte $D$ no meio da temporada.
   - Gera as features de todos os jogos até a data $D$.
   - Em seguida, **sabota propositalmente** todos os placares dos jogos em $t \ge D$ (colocando placares absurdos como `500 x 0` e invertendo vencedores) e gera as features novamente.
   - **Condição para o teste passar:** todas as features dos jogos com `data <= D` precisam ser **100% idênticas** (diferença `0.0`). Se qualquer número mudar, significa que alguma feature "espiou" o futuro e o teste acusa o erro imediatamente!

---

## 6. Estratégia de Modelagem — Comparativo entre Famílias Diferentes

Não vamos testar apenas modelos baseados em árvores! Como parte fundamental da pesquisa (e dos seus estudos de Machine Learning), colocaremos **5 famílias distintas de algoritmos** para competir nas **mesmas divisões temporais (*Walk-Forward*)** e usando as **mesmas métricas** (Acurácia, Log-Loss, Brier Score e ROC-AUC):

| Família | Modelos Testados | Como pensa (explicação didática) | Ponto forte na NBA |
| :--- | :--- | :--- | :--- |
| **1. Linear / Probabilística** | **Regressão Logística (L2 / ElasticNet)** | Combina as variáveis com pesos lineares e passa pela função sigmoide para gerar probabilidades suaves. | Excelente calibração de probabilidade; difícil de dar *overfitting* com Elo e Net Rating. |
| **2. Margem / Kernel** | **SVM (RBF e Linear)** *(continuidade do Projeto 2)* | Procura a fronteira de maior margem separando vitórias de mandantes e visitantes (em espaços lineares ou curvos). | Boa generalização em bases médias; permite comparar diretamente o ganho das novas features sobre o seu Projeto 2. |
| **3. Bagging de Árvores** | **Random Forest** *(continuidade do Projeto 2)* | Cria centenas de árvores independentes com amostras sorteadas e tira a média dos votos. | Estável e pouco sensível a outliers; ótimo termômetro de evolução frente ao Projeto 2. |
| **4. Gradient Boosting** | **LightGBM** e **XGBoost** | Constrói árvores em sequência, onde cada nova árvore tenta corrigir os erros das anteriores. | Captura interações não lineares ricas (ex.: time em *back-to-back* contra defesa forte). |
| **5. Rede Neural Tabular** | **MLP (*Multi-Layer Perceptron*)** | Camadas de neurônios artificiais que aprendem combinações contínuas entre variáveis padronizadas. | Ótimo experimento comparativo para observar na prática como redes neurais se comportam em dados tabulares esportivos. |
| **Combinação (Ensemble)** | **Soft Voting / Stacking Calibrado** | Combina as probabilidades dos melhores modelos de **famílias diferentes** (ex.: Linear + Boosting + SVM). | Quando famílias diferentes cometem erros em jogos diferentes, a média ponderada costuma reduzir o Log-Loss e aumentar a estabilidade! |

> **Decisão orientada por dados:** o modelo (ou Ensemble) promovido a `active_model` será escolhido objetivamente pelos resultados do *Walk-Forward Backtest* — priorizando **menor Log-Loss** (probabilidades mais honestas) e **maior Acurácia**.

---

## 7. Stack Tecnológica (Enxuta e Didática)

| Biblioteca | Para que serve no projeto |
| :--- | :--- |
| **`pandas` + `pyarrow`** | Manipulação de tabelas e leitura/escrita em formato Parquet. |
| **`numpy` + `scipy`** | Operações matemáticas, fórmulas de Elo, médias exponenciais e testes estatísticos. |
| **`nba_api` + `requests`** | Coleta gratuita e oficial de jogos, box scores e calendário da NBA. |
| **`pydantic`** | Validação de configurações e contratos de dados. |
| **`scikit-learn`** | Pipelines, Regressão Logística, validação temporal, calibração de probabilidades e métricas (`log_loss`, `brier_score_loss`, `roc_auc_score`). |
| **`lightgbm`** | Algoritmo de *Gradient Boosting* em árvores (rápido, lida bem com relações não lineares e valores nulos). |
| **`xgboost`** | Segundo algoritmo de *Gradient Boosting* para comparação e composição de Ensemble. |
| **`shap`** | Explicabilidade: calcula matematicamente quanto cada variável "empurrou" a probabilidade para Casa ou Visitante em cada jogo. |
| **`typer`** | Cria a interface de linha de comando (CLI) limpa e autodocumentada (`--help`) para rodar no CMD/PowerShell. |
| **`joblib`** | Salva e carrega modelos treinados com segurança. |
| **`pytest`** | Executa os testes automatizados (incluindo o teste anti-*data leakage*). |

---

## 8. Como vamos construir a v1 a partir daqui (Etapa 3)

Com a arquitetura aprovada, implementaremos a **v1** em **5 pequenos ciclos SDD** (especifica o módulo → implementa → testa → valida com você):

1. **Ciclo 3.0 — Ambiente Python e esqueleto do projeto:** criar ambiente virtual, `pyproject.toml`, estrutura de pastas e `schemas.py`.
2. **Ciclo 3.1 — Módulo de Ingestão (`ingest`):** baixar o histórico da `nba_api` (2021-22 até hoje) + calendário futuro e validar os arquivos Bronze/Silver.
3. **Ciclo 3.2 — Módulo de Features (`features`):** implementar Elo, Eficiência/Four Factors, EWMA, Fadiga e H2H + rodar o teste `test_no_leakage.py` e explorar um **exemplo real de jogo** calculado passo a passo para seus estudos!
4. **Ciclo 3.3 — Módulo de Modelagem & Calibração (`modeling`):** reproduzir o Baseline do Projeto 2 de forma limpa, comparar as **5 famílias de modelos** (Regressão Logística, SVM, Random Forest, LightGBM/XGBoost e MLP) + Ensemble em validação *Walk-Forward*, calibrar probabilidades e documentar o vencedor.
5. **Ciclo 3.4 — CLI & Relatório Markdown (`reporting`):** entregar os comandos `atualizar`, `treinar` e `prever` gerando `relatorios/previsoes_YYYY-MM-DD.md` com explicabilidade por jogo!
