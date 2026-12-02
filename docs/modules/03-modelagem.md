# Spec do Módulo 3 — Modelagem Multi-Famílias, Tuning Temporal e Calibração (`03-modelagem.md`)

**Ciclo:** 3.3  
**Referência:** [00-constituicao.md](../00-constituicao.md), [01-spec-produto.md](../01-spec-produto.md) e [02-arquitetura.md](../02-arquitetura.md)

---

## 1. Objetivo

Comparar de forma justa e cientificamente rigorosa **5 famílias distintas de algoritmos de Machine Learning** (além dos baselines do Projeto 2 e do Elo puro), realizar **ajuste de hiperparâmetros (*tuning*) sem vazamento temporal**, calibrar probabilidades, montar um **Ensemble** com as melhores famílias complementares e promover o vencedor para `models/active_model/`.

---

## 2. Estratégia de Validação Temporal (*Walk-Forward* + Holdout Intocado)

Na NBA, o tempo importa. Em vez de sortear jogos aleatoriamente (o que mistura passado e futuro), usamos uma **janela expansiva por temporada** (*Expanding-Window Walk-Forward*):

| Fold | Base de Treino (Passado) | Base de Validação (Futuro) | Jogos Avaliados |
| :---: | :--- | :--- | :---: |
| **Fold 1** | `2021-22` + `2022-23` (2.460 jogos) | **`2023-24`** | 1.230 |
| **Fold 2** | `2021-22` até `2023-24` (3.690 jogos) | **`2024-25`** | 1.230 |
| **Fold 3** | `2021-22` até `2024-25` (4.920 jogos) | **`2025-26`** *(Holdout)* | 1.230 |
| **Fold 4** | `2021-22` até `2025-26` (6.150 jogos) | **`2026-27`** *(Holdout atual)* | 296 |

- **Total avaliado fora da amostra (*Out-of-Sample*):** **3.986 jogos** reais em 4 temporadas!
- **Separação contra *overfitting* no Tuning:**
  - O **ajuste de hiperparâmetros** (`GridSearchCV` com `TimeSeriesSplit(n_splits=4)`, otimizando `neg_log_loss`) enxerga **apenas os dados até o fim de `2024-25`**.
  - As temporadas **`2025-26` + `2026-27` (1.526 jogos)** funcionam como **Holdout Temporal Intocado**: nenhum hiperparâmetro foi escolhido olhando para elas! Assim sabemos com honestidade se o tuning realmente melhorou a generalização.

---

## 3. Fases do Experimento

### Fase A — Baselines (Nossas réguas de comparação)
1. **`Baseline_P2_SVM` e `Baseline_P2_RF`:** reproduzem exatamente as **4 features do Projeto 2** (`p2_vit_diretas_3`, `p2_vit_casa_5`, `p2_vit_visitante_5`, `p2_media_saldo_pontos_5`), agora livres de *data leakage*, avaliadas nos mesmos 3.986 jogos.
2. **`Baseline_Elo_Puro`:** usa diretamente a probabilidade analítica `elo_home_win_prob` (sem nenhum modelo de ML) — excelente régua para medir quanto as outras 50 features agregam além do Elo!

### Fase B — Comparativo Inicial das 5 Famílias (Default / Padrão)
Todas treinadas dentro de `sklearn.pipeline.Pipeline` (com `SimpleImputer(strategy="median")` e `StandardScaler` para modelos sensíveis à escala, evitando qualquer vazamento):
1. **Linear / Probabilística:** `LogisticRegression` (regularização L2)
2. **Margem / Kernel:** `SVC` (kernel RBF com `probability=True`)
3. **Bagging de Árvores:** `RandomForestClassifier`
4. **Gradient Boosting:** `LightGBM` (`LGBMClassifier`) e `XGBoost` (`XGBClassifier`)
5. **Rede Neural Tabular:** `MLPClassifier` (*Multi-Layer Perceptron*)

### Fase C — Ajuste de Hiperparâmetros (*Tuning* Temporal)
Em previsão esportiva, o nível de ruído natural é alto (um time pode errar 10 bolas de 3 livres numa noite atípica). Por isso, o segredo do tuning aqui é **controlar a regularização** para que o modelo aprenda padrões verdadeiros sem "decorar" jogos isolados:
- **Regressão Logística:** força de regularização `C` (`[0.005, 0.02, 0.05, 0.1, 0.5, 1.0]`).
- **SVM (RBF):** `C` e `gamma` (com `class_weight=None` para preservar probabilidades reais sem distorção).
- **Random Forest:** `max_depth`, `min_samples_leaf` e `max_features` (poda forte reduz *overfitting* e derruba Log-Loss).
- **LightGBM:** `learning_rate`, `num_leaves`, `min_child_samples`, `reg_lambda`, `colsample_bytree`.
- **XGBoost:** `learning_rate`, `max_depth`, `min_child_weight`, `reg_lambda`, `subsample`, `colsample_bytree`.
- **MLP (Rede Neural):** arquitetura de camadas ocultas (`hidden_layer_sizes`) e regularização L2 (`alpha`).

### Fase D — Ensemble 3 Famílias Puras + Temperature Scaling (v2.1)
- **Por que removemos clones altamente correlacionados (`XGBoost` e `LightGBM` tinham correlação `0,991` entre si)?**  
  Manter modelos quase idênticos no Ensemble dá peso oculto excessivo para uma mesma família. Mantendo apenas as **3 famílias verdadeiramente distintas e menos correlacionadas**:
  - **Na v1 (54 features):** `70% LogReg + 20% RandomForest + 10% SVM_RBF` (sem calibração extra).
  - **Na v2 (72 features com jogadores/lesões):** `50% LogReg + 25% RandomForest + 25% SVM_RBF` + **Temperature Scaling** temporal!
- **O que é *Temperature Scaling* (Escalonamento por Temperatura)?**  
  Com 72 variáveis e regularização forte (`C = 0,003`, `min_samples_leaf = 50`), o modelo tende a ficar levemente "tímido" (*shrinkage*) nos jogos desequilibrados (`< 30%` e `>= 80%`). O *Temperature Scaling* ajusta **1 único parâmetro escalar $T$** no histórico passado:
  $$P_{\text{cal}} = \text{sigmoid}\!\left(\frac{\text{logit}(p)}{T}\right)$$
  - Como não existe termo de intercepto, o ponto `50%` permanece **100% imóvel** (preserva integralmente a acurácia do Ensemble!), enquanto $T < 1$ (ex.: $T \approx 0{,}85$) estica suavemente apenas as pontas, derrubando o **ECE** para `~0,0168` e o **Log-Loss** para `~0,5861`!

---

## 4. Critério Objetivo de Seleção do Campeão

Na v2 promovemos o **`Ensemble_3Fam_Temp` (`50% LogReg + 25% RandomForest + 25% SVM_RBF + Temperature Scaling`)** como modelo ativo oficial — unindo a maior acurácia robusta (`69,20%` no Holdout / `68,21%` em 4 temporadas), o melhor erro de calibração (`ECE 0,0168`) e o melhor Log-Loss (`0,5861`).

---

## 5. Artefatos Gerados por `python -m nba_previsao treinar`

1. **`models/active_model/model.joblib`** — modelo/ensemble final treinado com **todos os 6.446 jogos encerrados** até ontem, pronto para prever a rodada de hoje!
2. **`models/active_model/metadata.json`** — ficha técnica validada pelo contrato `ModelMetadata` (nome, data de corte, features, calibração e métricas de backtest).
3. **`relatorios/avaliacao_v1.md`** — relatório didático completo comparando Baselines × 5 Famílias (Default vs. Tunado) × Ensemble Calibrado, com tabela de calibração por faixa de probabilidade e importância das variáveis!

---

## 6. Critérios de Aceite

- [ ] `tests/test_modeling.py` valida splits cronológicos sem sobreposição temporal, exatidão de métricas (`accuracy`, `log_loss`, `brier`, `roc_auc`, `ece`), calibrador Platt e ciclo salvar/carregar do `active_model`.
- [ ] Execução real de `python -m nba_previsao treinar` sobre a Camada Gold produzindo `models/active_model/` e `relatorios/avaliacao_v1.md` com superação clara sobre o Baseline do Projeto 2.
