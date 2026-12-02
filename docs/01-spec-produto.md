# Especificação do Produto — NBA Previsão (`01-spec-produto.md`)

**Status:** Rascunho para revisão (Etapa 1)  
**Metodologia:** SDD (*Spec-Driven Development*)  
**Público-alvo:** Uso pessoal, experimentação e estudo em Probabilidade, Estatística e Machine Learning.

---

## 1. Contexto e Linha do Tempo de Evolução

Este projeto nasce da evolução direta dos trabalhos anteriores desenvolvidos em 2025/2026:

| Versão | Abordagem | Variáveis Principais | Modelos | Resultado / Marco |
| :--- | :--- | :--- | :--- | :--- |
| **Projeto 1** | Notebook experimental | Médias simples de pontos feitos/sofridos (5 jogos) | Regressão Logística | Primeira prova de conceito (com viés para mandante) |
| **Projeto 2** | Notebook com backtesting | H2H (3 jogos), vitórias casa/fora (5 jogos), saldo de pontos (5 jogos) | Random Forest + SVM (GridSearch) | **62,7% de acurácia** no teste (Jan–Mar/2026), consenso entre modelos |
| **Novo Projeto — v1 (MVP)** | Projeto Python modular (SDD + CLI) | Eficiência por posse, Four Factors, Rating Elo dinâmico, janelas múltiplas, fadiga/calendário, H2H limpo | Baseline (LogReg) + LightGBM / XGBoost / CatBoost + Calibração | Superar 62,7% com probabilidades calibradas e relatório `.md` diário |
| **Novo Projeto — v2** | Extensão sobre a v1 | Tudo da v1 + estatísticas individuais, forma do núcleo titular, histórico contra o adversário e impacto de lesões/desfalques | Ensemble calibrado + explicabilidade (SHAP) | Capturar o impacto real de quem joga e quem desfalca na noite |

### Problemas do Projeto 2 que serão corrigidos estruturalmente
1. **Isolamento real da temporada regular:** garantir que jogos de *Play-In* e *Playoffs* jamais entrem nos dados de treino/features (no Projeto 2, o filtro foi criado mas não aplicado ao DataFrame de modelagem).
2. **Separação estrita entre jogos passados e futuros:** jogos ainda sem placar nunca podem virar `0` ("vitória do visitante") nos cálculos de histórico.
3. **Validação temporal de verdade:** trocar K-Fold tradicional por validação cronológica (*Walk-Forward*) para nunca misturar passado e futuro durante o ajuste de hiperparâmetros.
4. **Probabilidades coerentes:** remover distorções causadas por `class_weight='balanced'` + *Platt Scaling* e adotar calibração estatística real.

---

## 2. Escopo Funcional — Visão por Versões

### Versão 1 (MVP) — Força da Equipe, Eficiência e Calendário

O foco da **v1** é extrair o máximo de sinal estatístico olhando **como os times jogam** e **em que condições físicas/logísticas chegam à partida**, sem depender ainda de relatórios diários de lesões.

#### Blocos de Variáveis da v1 (explicados de forma didática)

1. **Rating Elo Dinâmico (Força relativa ajustada pelo adversário)**
   - **O que é?** Um sistema de pontuação criado originalmente para o xadrez (por Arpad Elo) e muito usado em esportes (como no famoso modelo da FiveThirtyEight). Todo time começa com uma nota base (ex.: `1500`). Quando vence, ganha pontos; quando perde, perde pontos.
   - **Por que é tão poderoso?** Porque considera **quem você enfrentou**. Vencer o líder da conferência fora de casa rende muito mais pontos de Elo do que vencer o último colocado em casa. Além disso, ajustamos o ganho pela **margem de pontos** (*Margin of Victory*) e fazemos uma "regressão à média" entre uma temporada e outra (pois os elencos mudam nas férias).

2. **Eficiência por 100 Posses (*Pace-Adjusted Ratings*)**
   - **O que é?** Em vez de olhar "pontos por jogo", olhamos quantos pontos o time marca e sofre a cada **100 posses de bola**:
     - **ORtg (*Offensive Rating*):** pontos marcados por 100 posses.
     - **DRtg (*Defensive Rating*):** pontos sofridos por 100 posses.
     - **Net Rating (`ORtg - DRtg`):** saldo real de qualidade do time.
     - **Pace:** ritmo de jogo (quantas posses por 48 minutos).
   - **Por que melhora o modelo?** Um time que joga muito acelerado pode fazer 122 pontos por jogo e ainda assim ter um ataque mediano, enquanto um time lento que faz 108 pontos pode ser super eficiente. Normalizar por posses elimina essa ilusão.

3. **Os *Four Factors* de Dean Oliver (os 4 pilares do basquete)**
   - Estatisticamente, quatro indicadores explicam quase toda a diferença entre vencer e perder no basquete:
     1. **`eFG%` (*Effective Field Goal %*):** aproveitamento de arremessos corrigido pelo fato de que bolas de 3 valem 50% a mais que bolas de 2:
        `eFG% = (Arremessos Certos + 0,5 * Bolas de 3 Certas) / Total de Arremessos`
     2. **`TOV%` (*Turnover %*):** percentual de posses desperdiçadas com erros/perdas de bola.
     3. **`ORB%` (*Offensive Rebound %*):** percentual de rebotes ofensivos recuperados (segundas chances de arremesso).
     4. **`FTr` (*Free Throw Rate*):** capacidade de cavar faltas e ir para a linha do lance livre.
   - Calculamos os Four Factors tanto no **ataque** (o que o time produz) quanto na **defesa** (o que o time cede ao adversário).

4. **Múltiplas Janelas Temporais e Médias Exponenciais (EWMA)**
   - **O que é EWMA (*Exponentially Weighted Moving Average*)?** Uma média móvel que dá **mais peso aos jogos mais recentes** e menos peso aos jogos mais antigos, sem jogar fora o histórico de repente.
   - **Por que usar várias janelas (ex.: 5 jogos, 15 jogos e temporada atual)?**
     - **5 jogos:** captura fase muito recente ("time quente" ou "em queda"), mas tem muito ruído estatístico (variância alta).
     - **15–20 jogos / temporada:** captura a qualidade real do elenco com menos ruído.
     - Dar ambas ao modelo permite que ele equilibre **talento real** vs. **momento atual**.
   - **Cuidado importante:** janelas móveis sempre respeitam a fronteira da temporada (ou combinam com o Elo regredido), sem misturar cegamente abril da temporada passada com outubro da nova.

5. **Fadiga, Descanso e Logística (Contexto do Calendário)**
   - Na NBA, são 82 jogos em cerca de 170 dias com viagens longas entre fusos horários. A fadiga derruba drasticamente o aproveitamento de arremessos e a intensidade defensiva:
     - **Back-to-Back (`is_b2b`):** o time jogou na noite anterior? (1 ou 0).
     - **Dias de descanso (`rest_days`):** quantos dias desde a última partida (limitado a um teto, ex.: 5+ dias).
     - **Densidade recente:** quantos jogos nos últimos 7 dias (ex.: "3 jogos em 4 noites" ou "4 em 6 noites").
     - **Sequência fora de casa (*Road Trip*):** há quantos jogos consecutivos o time está viajando fora de seus domínios.
     - **Fator Casa / Mando:** desempenho separado como mandante e visitante + diferença de descanso (`rest_casa - rest_visitante`).

6. **Confronto Direto (H2H — *Head-to-Head*)**
   - Mantemos o conceito que você trouxe no Projeto 2, mas refinado: aproveitamento e saldo médio no confronto direto na temporada atual e nos últimos jogos recentes, tratando corretamente casos sem confronto prévio.

7. **Diferenciais de Confronto (`Casa - Visitante`)**
   - Em vez de obrigar o modelo a descobrir sozinho a subtração entre dois números, fornecemos diretamente o **diferencial** das variáveis-chave (ex.: `diff_elo = elo_casa - elo_visitante`, `diff_net_rating_15`, `diff_rest_days`). Isso ajuda muito modelos lineares e de árvore.

---

### Versão 2 — Jogadores, Rotação e Impacto de Lesões

A **v2** conecta o que acontece **dentro do elenco** ao modelo da v1.

#### Blocos de Variáveis da v2 (explicados de forma didática)

1. **Reconstrução Histórica de Disponibilidade (para o modelo aprender)**
   - **O desafio:** para o modelo aprender o quanto a falta de um astro prejudica um time, ele precisa ver exemplos disso no **passado**, não apenas no dia da previsão.
   - **Como resolveremos:** usando os *box scores* individuais históricos, identificamos qual era a **rotação ativa** do time nos 15 jogos anteriores (ex.: jogadores com média relevante de minutos) e verificamos quem teve **0 minutos** naquele jogo. Assim conseguimos calcular exatamente quanto de produção o time perdeu naquela noite!

2. **Impacto Perdido por Desfalques (`missing_impact`)**
   - Em vez de criar uma coluna para cada um dos ~500 jogadores da liga (o que causaria *overfitting* — o modelo "decoraria" nomes em vez de padrões), agregamos a força perdida em poucas variáveis numéricas ricas:
     - **% de minutos da rotação ausentes**;
     - **Soma de impacto perdido** (baseado em métricas individuais como Pontos/36, **Game Score**, **PIE** — *Player Impact Estimate*, ou Plus-Minus ajustado) dos jogadores fora do jogo.

3. **Integração com o Relatório de Lesões Diário (*Injury Report*)**
   - Na hora de prever a rodada de hoje, cruzamos a rotação do time com o status oficial de cada jogador usando **probabilidade de participação esperada**:
     - `Available` (Disponível) → peso `1,00` (100% esperado em quadra)
     - `Probable` (Provável) → peso `0,85`
     - `Questionable` (Dúvida) → peso `0,50`
     - `Doubtful` (Improvável) → peso `0,20`
     - `Out` (Fora) → peso `0,00`
   - *Nota didática:* esse é um uso clássico de **Valor Esperado (Esperança Matemática)** em probabilidade! Se um jogador de impacto 10 está `Questionable` (50%), o impacto esperado dele em quadra é `10 × 0,50 = 5`, e o impacto esperado perdido é `5`.

4. **Momento do Núcleo Titular e Matchup Individual**
   - Forma recente (últimos 5–10 jogos) dos Top 3 a 5 jogadores disponíveis de cada equipe.
   - Histórico recente de desempenho do núcleo disponível contra o adversário da noite (quando houver amostra suficiente).

---

## 3. Conceitos de Estatística e Avaliação de Modelos (Guia de Estudo)

Para medir se o projeto realmente ficou melhor, não vamos olhar apenas um número. Usaremos um conjunto complementar de métricas:

### 3.1. Acurácia (*Accuracy*)
- **O que é?** Percentual de jogos em que o vencedor previsto foi o vencedor real.
- **Limitação:** trata igualmente um erro onde o modelo deu `51%` de chance (jogo super equilibrado) e um erro onde o modelo deu `90%` de chance (erro gravíssimo de confiança!).
- **Meta de referência:**
  - Baseline do Projeto 2: **62,7%**.
  - Alvo realista da v1: **65% – 67%+** (em validação temporal limpa).
  - Alvo realista da v2: **67% – 70%+** (lembrando que até modelos profissionais de mercado na NBA giram em torno de 69%–72% devido à aleatoriedade natural do esporte).

### 3.2. Log-Loss (*Logarithmic Loss* / Entropia Cruzada Binária)
- **O que é?** Mede a **qualidade das probabilidades** previstas. Quanto **menor**, melhor.
- **Intuição:** se a Casa realmente venceu (`y = 1`):
  - Prever `p = 0,80` gera uma penalidade pequena (`-ln(0,80) ≈ 0,22`).
  - Prever `p = 0,50` gera penalidade moderada (`-ln(0,50) ≈ 0,693` — esse é o valor de "jogar moeda").
  - Prever `p = 0,10` gera uma penalidade enorme (`-ln(0,10) ≈ 2,30`).
- **Por que usar?** Porque recompensa modelos honestos: confiantes quando têm base sólida, cautelosos quando o jogo é parelho.

### 3.3. Brier Score
- **O que é?** A média do erro quadrático entre a probabilidade prevista $p$ e o resultado real $y \in \{0, 1\}$:
  `Brier = média( (p - y)² )`
- **Intuição:** vai de `0` (perfeito) a `1` (pior possível). Um chute fixo de 50% dá `0,25`. Quanto **menor**, melhor — e é muito fácil de interpretar junto com o Log-Loss.

### 3.4. ROC-AUC
- **O que é?** Mede a capacidade de **ordenação (ranking)** do modelo: se pegarmos aleatoriamente um jogo em que a Casa ganhou e um em que a Casa perdeu, qual a chance de o modelo ter dado probabilidade maior para o jogo em que a Casa ganhou?
- `0,50` = puro acaso; `1,00` = separação perfeita.

### 3.5. Curva de Calibração (*Reliability Diagram*)
- **O que é?** Um gráfico que agrupa as previsões por faixas (ex.: jogos entre 60% e 70%) e compara a **probabilidade média prevista** com a **taxa real de vitórias** naquela faixa.
- Se um modelo estiver "superconfiante" (prevê 80% mas só acerta 68%), aplicamos **Calibração de Probabilidades** (*Platt Scaling / Sigmoid* ou *Isotonic Regression*) em uma janela temporal separada para corrigir essa distorção.

### 3.6. Validação Temporal (*Walk-Forward*)
- Em vez de dividir aleatoriamente, simulamos o tempo passando:
  - Treino até mês $T$ → avalia mês $T+1$
  - Treino até mês $T+1$ → avalia mês $T+2$
  - ...e assim por diante!
- Isso mede o desempenho **exatamente como o sistema funcionará no uso diário**.

---

## 4. Experiência de Uso Diário (CMD / Terminal → Relatório Markdown)

O sistema será operado por comandos simples no terminal do Windows (CMD ou PowerShell):

```powershell
# 1. Atualizar dados recentes (jogos encerrados, stats e, na v2, injury report)
python -m nba_previsao atualizar

# 2. (Opcional/periódico) Re-treinar e avaliar modelos com os dados atualizados
python -m nba_previsao treinar

# 3. Gerar o relatório Markdown com as previsões dos jogos de hoje (ou de uma data)
python -m nba_previsao prever
# ou para uma data específica:
python -m nba_previsao prever --data 2026-12-01
```

### Exemplo do Relatório `.md` gerado (`relatorios/previsoes_YYYY-MM-DD.md`)

```markdown
# 🏀 Previsões NBA — 01/12/2026

**Modelo ativo:** `v1_ensemble_calibrado` (Treinado até: 30/11/2026 | Acurácia Backtest: 66,8% | Log-Loss: 0,605)

## Resumo da Rodada

| Mandante | Visitante | Favorito | Prob. Casa | Prob. Visitante | Nível de Confiança | Fatores Principais |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| Boston Celtics | Chicago Bulls | **Casa** | 76,4% | 23,6% | Alta | Elo (+145), Net Rating (+9,8), Bulls em B2B |
| Denver Nuggets | Oklahoma City Thunder | **Visitante** | 46,2% | 53,8% | Baixa (Equilibrado) | OKC melhor DRtg (-4,1), Nuggets com fator casa |

## Detalhamento por Jogo
### 1. Boston Celtics (Casa) vs. Chicago Bulls (Visitante)
- **Probabilidade calibrada:** Celtics **76,4%** × **23,6%** Bulls
- **Por que o modelo inclinou para o Celtics?**
  - Diferença de Elo: `+145` pontos a favor do mandante
  - Net Rating (últimos 15 jogos): `+11,2` vs. `+1,4`
  - Fadiga: Bulls jogaram ontem (*back-to-back*), Celtics descansados (2 dias)
- *(Na v2)* **Situação de Elenco / Lesões:**
  - Celtics: elenco principal disponível (`missing_impact: 3%`)
  - Bulls: titular principal listado como `Out` (`missing_impact: 18%`)
```

> **Faixas sugeridas de confiança** (baseadas na distância para 50%, usando a probabilidade calibrada):
> - **Alta:** favorito com probabilidade $\ge 68\%$
> - **Moderada:** favorito entre $58\%$ e $67{,}9\%$
> - **Baixa (Jogo Equilibrado):** favorito entre $50\%$ e $57{,}9\%$

---

## 5. Requisitos Não-Funcionais e Restrições

- **Linguagem:** Python 3.11+ (ambiente virtual isolado).
- **Custo:** 100% baseado em fontes gratuitas e bibliotecas open-source.
- **Armazenamento local:** os dados históricos serão salvos localmente (cache incremental) para que o comando `atualizar` baixe **apenas os jogos novos** — sem precisar re-baixar 4 temporadas todos os dias!
- **Resiliência:** tratamento de *rate-limit* (limites de requisição) das APIs/fontes, com logs claros no terminal.
- **Testes automatizados:** testes unitários (com `pytest`), incluindo testes específicos que **garantem matematicamente que não há *data leakage*** no cálculo de features.

---

## 6. Critérios de Aceite (Quando cada versão está "Pronta"?)

### Critérios da v1 (MVP)
- [ ] Coleta histórica de múltiplas temporadas regulares (sem playoffs/play-in) salva localmente com atualização incremental.
- [ ] Pipeline de features (Elo, Eficiência/Four Factors, EWMA/janelas múltiplas, Fadiga/Calendário, H2H) passando em 100% dos testes anti-*data leakage*.
- [ ] Comparação documentada em validação *Walk-Forward* entre: Baseline Projeto 2 (reproduzido de forma justa), Regressão Logística, e modelos de Gradient Boosting (LightGBM/XGBoost/CatBoost), mostrando Acurácia, Log-Loss, Brier Score e Calibração.
- [ ] Comando CLI funcional gerando `relatorios/previsoes_YYYY-MM-DD.md` com probabilidades calibradas e os principais fatores explicativos de cada jogo.
- [ ] Documentação didática atualizada com glossário de termos e resultados dos experimentos.

### Critérios da v2 (Jogadores & Lesões)
- [ ] Coleta histórica de *box scores* individuais + coleta diária de status de lesões (*Injury Report*).
- [ ] Cálculo de impacto de elenco disponível, impacto perdido por desfalque (com Valor Esperado) e forma do núcleo titular, sem *data leakage*.
- [ ] Demonstração mensurável (em backtest cronológico) do impacto das features da v2 frente à v1 em Acurácia e Log-Loss.
- [ ] Relatório Markdown enriquecido com seção de situação do elenco/desfalques por jogo.
