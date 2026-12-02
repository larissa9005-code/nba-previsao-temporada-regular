# Spec do Módulo 4 — Previsão Diária, Explicabilidade e Relatório HTML (`04-relatorio-diario.md`)

**Ciclo:** 3.4 / Atualizado na v2 para saída visual em **HTML autônomo (`.html`)**  
**Referência:** [01-spec-produto.md](../01-spec-produto.md) e [02-arquitetura.md](../02-arquitetura.md)

---

## 1. Objetivo

Entregar a rotina diária simples via terminal (CMD / PowerShell) para gerar previsões probabilísticas calibradas e explicáveis da rodada da NBA em um arquivo **HTML autônomo (`.html`)** moderno, com tabelas espaçadas, barras de probabilidade, badges de confiança e etiquetas de lesões — abrindo com 2 cliques no Chrome/Edge (sem servidor):

```powershell
# Passo 1: Atualiza todos os jogos, box scores individuais, lesoes e Gold v1/v2
.venv\Scripts\python.exe -m nba_previsao atualizar

# Passo 2: Gera o relatorio HTML da rodada de hoje (com --abrir ja abre no navegador!)
.venv\Scripts\python.exe -m nba_previsao prever --abrir
.venv\Scripts\python.exe -m nba_previsao prever --data 2026-11-30 --abrir
```

---

## 2. Componentes do Módulo (`src/nba_previsao/reporting/`)

### 2.1. Motor de Explicabilidade (`explain.py`)
Para cada jogo previsto, queremos responder **"Por que o Ensemble inclinou para esse time?"** em português claro (sem jogar nomes técnicos soltos).
- **Como calculamos a contribuição de cada grupo de variáveis:**
  - Para os modelos de árvore do Ensemble (`RandomForest`, `XGBoost`, `LightGBM`), usamos **TreeSHAP** (`shap.TreeExplainer`) — que calcula o impacto exato de cada feature na probabilidade daquele jogo.
  - Para a `LogReg`, usamos a contribuição linear exata (`coef * z_score`).
  - Combinamos as contribuições com os **mesmos pesos do Ensemble** e agrupamos variáveis da mesma família em **conceitos legíveis** (com os valores reais do jogo!):
    1. **Rating Elo** (ex.: `HOU 1643 vs LAL 1616 | Prob. Elo: 63,6%`)
    2. **Eficiência / Net Rating** (ex.: `EWMA 15j: +11,6 vs +5,2 | Curto 5j: +18,5 vs +4,9`)
    3. **Four Factors** (ex.: `eFG% +4,7%, TOV% -2,3%, ORB% +2,4%, FTr -5,1%`)
    4. **Fadiga / Calendário** (ex.: `HOU 2d descanso vs LAL B2B + 3em4 + 3º jogo fora`)
    5. **Desempenho no Mando & Temporada** (ex.: `Casa 90% (10j) vs Fora 80% (10j)`)
    6. **Confronto Direto (H2H)** (ex.: `Casa venceu 1 de 5 (saldo -6,0)`)
- Retornamos os **Top 4 fatores** ordenados pelo maior impacto absoluto sobre a partida, indicando claramente se cada fator empurrou a favor da **Casa** ou do **Visitante**.

### 2.2. Motor de Previsão (`predict.py`)
- Carrega `models/active_model/model.joblib` e `metadata.json`.
- Carrega `data/features/matchup_features_v1.parquet` (regenerando automaticamente se o Silver estiver mais novo que o Gold!).
- Filtra os jogos da data informada (`--data YYYY-MM-DD`; se omitida, escolhe a data de hoje ou a próxima rodada futura disponível na tabela).
- Para cada jogo:
  - Calcula `prob_home_raw`, `prob_home_calibrated`, `prob_away_calibrated = 1 - prob_home_calibrated`;
  - Coleta a previsão individual de **cada uma das 5 famílias** do Ensemble (`predict_components`) para gerar o **Consenso das Famílias** (ex.: `5/5 Casa`, `4/5 Visitante`, `Dividido 3x2`);
  - Classifica o **Nível de Confiança** pela probabilidade do favorito (`Alta >= 68%`, `Moderada 58%–67,9%`, `Baixa < 58%`);
  - Valida cada previsão pelo contrato `GamePrediction` (`schemas.py`).

### 2.3. Gerador de Relatórios HTML Autônomos (`html_report.py`)
Salva arquivos 100% autocontidos (CSS embutido, funciona offline no navegador):
1. **`relatorios/previsoes_YYYY-MM-DD.html`:**
   - Barra de KPIs do modelo ativo (Acurácia, Log-Loss, ECE, base treinada até);
   - Tabela Resumo da Rodada com barras visuais de probabilidade, badges de Confiança e Consenso das 3 Famílias;
   - Cards individuais por partida com barra dividida Casa × Visitante, Top 4 fatores explicativos (TreeSHAP + Linear), etiquetas coloridas de lesões (`Out`, `Day-To-Day`, `Questionable`) e voto individual de cada família (`LogReg`, `RandomForest`, `SVM_RBF`);
   - Guia Rápido de Leitura no rodapé.
2. **`relatorios/avaliacao_<versao>.html`:**
   - Cards didáticos explicando as 5 famílias, por que se complementam e como o Ensemble 3 Famílias funciona;
   - Tabelas formatadas de desempenho por regime, matriz de correlação com destaque de cor, comparativo completo de modelos, curva de calibração com barras visuais e Top 15 variáveis mais importantes.

---

## 3. Melhoria na Rotina Diária (`atualizar`)

Ao executar `python -m nba_previsao atualizar`, além de atualizar Bronze → Silver (`games.parquet`), o comando agora **também atualiza automaticamente a Camada Gold** (`matchup_features_v1.parquet`). Assim, o seu uso diário se resume a apenas **2 comandos** (sem risco de prever com features desatualizadas!).

---

## 4. Critérios de Aceite

- [ ] `tests/test_reporting.py` valida geração de previsões, consenso de famílias, explicabilidade e criação do arquivo `.md`.
- [ ] `pytest` passa 100% em toda a suíte.
- [ ] `python -m nba_previsao treinar` salva o Ensemble Diverso Regularizado em `models/active_model/` e o relatório didático atualizado em `relatorios/avaliacao_v1.md`.
- [ ] `python -m nba_previsao prever --data 2026-11-30` gera o relatório real da rodada de hoje (`relatorios/previsoes_2026-11-30.md`) pronto para leitura!
