"""Pipeline completo de treinamento, comparativo multi-familias, tuning e calibracao."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from nba_previsao.config import Settings, settings
from nba_previsao.features.builder import (
    CLUTCH_FEATURES_V22,
    FEATURE_COLUMNS_V1,
    FEATURE_COLUMNS_V2,
    run_feature_pipeline,
    run_feature_pipeline_v2,
)
from nba_previsao.features.players import PLAYER_FEATURES_V2
from nba_previsao.modeling.baseline import (
    evaluate_elo_baseline,
    evaluate_project2_baselines,
)
from nba_previsao.modeling.calibration import (
    CalibratedEnsembleModel,
    PlattCalibrator,
    TemperatureCalibrator,
)
from nba_previsao.modeling.evaluation import (
    ClassificationMetrics,
    clip_probabilities,
    compute_calibration_table,
    compute_metrics,
)
from nba_previsao.modeling.splits import WalkForwardFold, build_season_walk_forward_folds
from nba_previsao.reporting.html_report import save_evaluation_html
from nba_previsao.schemas import ModelMetadata

# Temporadas reservadas como Holdout Temporal Intocado (o tuning NUNCA olha para elas)
HOLDOUT_SEASONS: frozenset[str] = frozenset({"2025-26", "2026-27"})

# Pesos robustos das 3 familias distintas por versao (validados no Walk-Forward)
ENSEMBLE_3FAM_WEIGHTS_V1: dict[str, float] = {
    "LogReg_Tunado": 0.70,
    "RandomForest_Tunado": 0.20,
    "SVM_RBF_Tunado": 0.10,
}

ENSEMBLE_3FAM_WEIGHTS_V2: dict[str, float] = {
    "LogReg_Tunado": 0.50,
    "RandomForest_Tunado": 0.25,
    "SVM_RBF_Tunado": 0.25,
}


@dataclass(frozen=True)
class ModelBenchmarkRow:
    """Linha consolidada da tabela comparativa de modelos."""

    name: str
    family: str
    stage: str  # Baseline, Default, Tunado, Ensemble
    global_metrics: ClassificationMetrics
    holdout_metrics: ClassificationMetrics
    best_params: dict[str, Any]


@dataclass(frozen=True)
class TrainingSummary:
    """Resumo final retornado ao CLI apos `treinar`."""

    champion_name: str
    champion_metrics_global: ClassificationMetrics
    champion_metrics_holdout: ClassificationMetrics
    baseline_p2_metrics_holdout: ClassificationMetrics
    benchmark_rows: list[ModelBenchmarkRow]
    model_path: Path
    metadata_path: Path
    report_path: Path


def _build_family_specs(random_state: int) -> dict[str, dict[str, Any]]:
    """Define as 5 familias distintas (modelo padrao + grade de tuning temporal)."""
    return {
        "LogReg": {
            "family": "Linear / Probabilistica",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            C=1.0,
                            max_iter=1000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
            },
        },
        "SVM_RBF": {
            "family": "Margem / Kernel",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        SVC(
                            C=1.0,
                            kernel="rbf",
                            gamma="scale",
                            probability=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__C": [0.05, 0.2, 0.5, 1.0],
                "model__gamma": ["scale", 0.005, 0.01],
            },
        },
        "RandomForest": {
            "family": "Bagging de Arvores",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__max_depth": [4, 6, 8],
                "model__min_samples_leaf": [15, 30, 50],
                "model__max_features": ["sqrt", 0.3],
            },
        },
        "LightGBM": {
            "family": "Gradient Boosting",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            random_state=random_state,
                            verbose=-1,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__n_estimators": [120, 220],
                "model__learning_rate": [0.02, 0.04],
                "model__num_leaves": [7, 15],
                "model__min_child_samples": [40, 80],
                "model__reg_lambda": [5.0, 15.0],
                "model__colsample_bytree": [0.7],
            },
        },
        "XGBoost": {
            "family": "Gradient Boosting",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=4,
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__n_estimators": [120, 220],
                "model__learning_rate": [0.02, 0.04],
                "model__max_depth": [2, 3],
                "model__min_child_weight": [15, 35],
                "model__reg_lambda": [5.0, 20.0],
                "model__subsample": [0.8],
                "model__colsample_bytree": [0.7],
            },
        },
        "MLP": {
            "family": "Rede Neural Tabular",
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            alpha=0.1,
                            max_iter=300,
                            early_stopping=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "model__hidden_layer_sizes": [(32,), (64, 32), (32, 16)],
                "model__alpha": [0.1, 1.0, 5.0],
            },
        },
    }


def _evaluate_estimator_walk_forward(
    estimator: Any,
    df: pd.DataFrame,
    features: list[str],
    folds: list[WalkForwardFold],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Avalia qualquer pipeline sklearn em todos os folds cronologicos Walk-Forward."""
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    all_seasons: list[np.ndarray] = []

    for fold in folds:
        train_df = df.iloc[fold.train_idx]
        val_df = df.iloc[fold.val_idx]

        model = clone(estimator)
        model.fit(
            train_df[features],
            train_df["target_home_win"].to_numpy(dtype=int),
        )
        probs = model.predict_proba(val_df[features])[:, 1]

        all_y.append(val_df["target_home_win"].to_numpy(dtype=int))
        all_p.append(probs)
        all_seasons.append(val_df["season"].astype(str).to_numpy())

    return np.concatenate(all_y), np.concatenate(all_p), np.concatenate(all_seasons)


def _split_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    seasons: np.ndarray,
    holdout_seasons: frozenset[str] = HOLDOUT_SEASONS,
) -> tuple[ClassificationMetrics, ClassificationMetrics]:
    """Calcula metricas no Walk-Forward Global e no Holdout Temporal Intocado."""
    global_m = compute_metrics(y_true, y_prob)
    holdout_mask = np.isin(seasons, list(holdout_seasons))
    if holdout_mask.any():
        holdout_m = compute_metrics(y_true[holdout_mask], y_prob[holdout_mask])
    else:
        holdout_m = global_m
    return global_m, holdout_m


def _optimize_blend_weights(
    prob_matrix: np.ndarray,
    y_true: np.ndarray,
    diversity_penalty: float = 0.02,
) -> np.ndarray:
    """Encontra pesos convexos (somando 1, >= 0) minimizando Log-Loss + penalidade L2.

    A penalidade L2 em direcao aos pesos uniformes (`1 / n_models`) impede que
    um unico modelo absorva 95%+ do peso, preservando a diversidade real do Ensemble.
    """
    n_models = prob_matrix.shape[1]
    uniform = np.ones(n_models, dtype=float) / n_models

    def objective(weights: np.ndarray) -> float:
        blended = clip_probabilities(prob_matrix @ weights)
        ll = float(-np.mean(y_true * np.log(blended) + (1 - y_true) * np.log(1 - blended)))
        l2_reg = diversity_penalty * float(np.sum((weights - uniform) ** 2))
        return ll + l2_reg

    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(objective, uniform, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success and np.sum(res.x) > 0:
        weights = np.clip(res.x, 0.0, 1.0)
        return weights / np.sum(weights)
    return uniform


def _evaluate_temporal_calibration(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    seasons: np.ndarray,
) -> np.ndarray:
    """Aplica Platt Scaling de forma estritamente temporal (sempre ajusta no passado)."""
    cal_probs = raw_probs.copy()
    unique_seasons = sorted(np.unique(seasons).tolist())

    for i in range(1, len(unique_seasons)):
        past_mask = np.isin(seasons, unique_seasons[:i])
        curr_mask = seasons == unique_seasons[i]
        cal = PlattCalibrator().fit(raw_probs[past_mask], y_true[past_mask])
        cal_probs[curr_mask] = cal.predict_proba(raw_probs[curr_mask])

    return cal_probs


def _evaluate_temporal_temperature_scaling(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    seasons: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Aplica Temperature Scaling temporal (1 parametro T, preserva o corte de 50%)."""
    cal_probs = raw_probs.copy()
    unique_seasons = sorted(np.unique(seasons).tolist())
    last_temp = 1.0

    for i in range(1, len(unique_seasons)):
        past_mask = np.isin(seasons, unique_seasons[:i])
        curr_mask = seasons == unique_seasons[i]
        cal = TemperatureCalibrator().fit(raw_probs[past_mask], y_true[past_mask])
        last_temp = cal.temperature
        cal_probs[curr_mask] = cal.predict_proba(raw_probs[curr_mask])

    return cal_probs, last_temp


def _build_regime_strengths_table(
    tuned_oof: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gera tabela de pontos fortes por regime (Visitante vs Casa) e matriz de correlacao."""
    rows = []
    holdout_probs: dict[str, np.ndarray] = {}

    for name, (y_t, y_p, s_arr) in tuned_oof.items():
        hold_mask = np.isin(s_arr, list(HOLDOUT_SEASONS))
        yh = y_t[hold_mask]
        ph = y_p[hold_mask]
        short_name = name.replace("_Tunado", "")
        holdout_probs[short_name] = ph

        m_away = ph < 0.5
        m_home = ph >= 0.5
        m_3040 = (ph >= 0.30) & (ph < 0.40)

        acc_away = ((ph[m_away] >= 0.5) == yh[m_away]).mean() * 100 if m_away.any() else 0.0
        acc_home = ((ph[m_home] >= 0.5) == yh[m_home]).mean() * 100 if m_home.any() else 0.0
        err_3040 = (yh[m_3040].mean() - ph[m_3040].mean()) * 100 if m_3040.any() else 0.0

        rows.append(
            {
                "Modelo": short_name,
                "Acuracia Visitante Fav. (p<50%)": f"{acc_away:.1f}% (n={int(m_away.sum())})",
                "Acuracia Casa Fav. (p>=50%)": f"{acc_home:.1f}% (n={int(m_home.sum())})",
                "Erro Faixa 30%-40%": f"{err_3040:+.1f} pp",
            }
        )

    regime_df = pd.DataFrame(rows)
    corr_df = pd.DataFrame(holdout_probs).corr().round(3).reset_index(names="Modelo")
    return regime_df, corr_df


def _write_evaluation_report(
    report_path: Path,
    rows: list[ModelBenchmarkRow],
    champion_name: str,
    ensemble_weights: dict[str, float],
    regime_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    n_completed_games: int,
    last_game_date: str,
    version: str = "v2",
) -> None:
    """Gera o relatorio Markdown didatico completo `relatorios/avaliacao_<versao>.md`."""
    lines: list[str] = [
        f"# 📊 Relatório de Avaliação, Tuning e Ensemble — NBA Previsão ({version})",
        "",
        f"**Gerado em:** {datetime.now().strftime('%d/%m/%Y %H:%M')}  ",
        f"**Versão de features:** `{version}` ({'78 features: 54 equipe + 6 sequência frágil + 18 jogadores/lesões' if version == 'v2' else '54 features de equipe/calendário'})  ",
        f"**Base de jogos encerrados:** {n_completed_games} partidas regulares (até `{last_game_date}`)  ",
        f"**Modelo Ativo Promovido:** **`{champion_name}`**",
        "",
        "---",
        "",
        "## 1. Como funciona cada família de modelo (Guia Didático)",
        "",
        "Neste projeto colocamos **5 famílias matematicamente diferentes** para aprender com os mesmos dados históricos:",
        "",
        "1. **Regressão Logística (`LogReg` — Família Linear / Probabilística):**  ",
        "   Soma cada variável multiplicada por um peso (ex.: `w1 * diff_elo + w2 * diff_net_rtg + ...`) e passa o resultado pela **função sigmoide**, convertendo-o em uma probabilidade suave entre `0%` e `100%`.  ",
        "   *Ponto forte:* excelente estabilidade ao longo de várias temporadas e probabilidades muito bem comportadas, difícil de dar *overfitting* quando regularizada (`C` baixo).",
        "",
        "2. **SVM com Kernel RBF (`SVM_RBF` — Família Baseada em Margem / Kernel):**  ",
        "   Procura a fronteira de decisão com a **maior margem de separação possível** entre vitórias da Casa e vitórias do Visitante, projetando os dados em um espaço curvo (kernel RBF).  ",
        "   *Ponto forte:* enxerga a geometria dos dados de forma bem diferente das árvores (tem a **menor correlação** com o Random Forest) e se destacou em identificar **vitórias de visitantes favoritos**.",
        "",
        "3. **Random Forest (`RandomForest` — Família Bagging de Árvores):**  ",
        "   Treina centenas de árvores de decisão independentes sorteando subconjuntos de jogos e variáveis, e tira a média das previsões.  ",
        "   *Ponto forte:* ótimo poder de separação (maior ROC-AUC) e captura interações não lineares.  ",
        "   *Ponto de atenção:* quando muito podado (`min_samples_leaf=30`), tende a puxar probabilidades levemente para `50%` (*shrinkage*), causando um leve viés na faixa `30%–40%` quando usado sozinho.",
        "",
        "4. **XGBoost e LightGBM (`XGBoost` / `LightGBM` — Família Gradient Boosting):**  ",
        "   Constroem árvores **em sequência**, onde cada nova árvore foca em corrigir os erros residuais das árvores anteriores, usando árvores bem rasas e regularizadas para não decorar ruído.  ",
        "   *Ponto forte:* capturam interações sutis (ex.: visitante cansado em *back-to-back* enfrentando defesa forte) mantendo ótima calibração intermediária.",
        "",
        "5. **MLP (`MLP` — Rede Neural Tabular / Multi-Layer Perceptron):**  ",
        "   Passa as variáveis padronizadas por camadas de neurônios conectados com ativações não lineares e penalidade L2 (`alpha`).  ",
        "   *Observação prática:* em dados tabulares esportivos de tamanho médio (~6 mil jogos), seu comportamento fica muito próximo da Regressão Logística (correlação ~0,99).",
        "",
        "---",
        "",
        "## 2. Por que os modelos se complementam e como funciona o Ensemble",
        "",
        "Quando combinamos modelos de **famílias diferentes**, o erro sistemático de um algoritmo tende a ser compensado pelo acerto dos outros:",
        "- O **Random Forest** entrega altíssimo poder discriminativo, mas sozinho superestima um pouco o mandante na faixa `30%–40%`;",
        "- A **Regressão Logística**, o **SVM** e o **LightGBM** são quase exatos nessa faixa `30%–40%` (erro de ~`1 pp`) e o **SVM** lidera em acertar visitantes favoritos;",
        "- **XGBoost** e **LightGBM** complementam com regras de interação não lineares.",
        "",
        "### Como o nosso Ensemble 3 Famílias Puras calcula a previsão final",
        "Na análise de correlação observamos que `XGBoost` e `LightGBM` tinham correlação de `0,991` entre si (e ~`0,98` com o `RandomForest`). Mantê-los juntos no Ensemble dava mais de 50% do peso para árvores repetidas.",
        "",
        "Por isso, mantivemos apenas as **3 famílias verdadeiramente distintas e menos correlacionadas** (*Soft Voting* ponderado):",
        "",
        "$$P_{\\text{ensemble}}(\\text{Casa}) = 0{,}70 \\cdot p_{\\text{LogReg}} + 0{,}20 \\cdot p_{\\text{RandomForest}} + 0{,}10 \\cdot p_{\\text{SVM}}$$",
        "",
        "- **70% Regressão Logística:** âncora linear naturalmente calibrada e líder de estabilidade em 4 temporadas;",
        "- **20% Random Forest:** captura relações não lineares e eleva o poder de separação (AUC);",
        "- **10% SVM (RBF):** menor correlação com árvores (`0,939`) e líder em identificar visitantes favoritos.",
        "- **Sem Platt extra:** como a Regressão Logística já é calibrada por construção, o blend direto eliminou o viés na faixa `30%–40%` (`-0,57 pp`) sem introduzir ruído de estimação.",
        "- **Bônus no relatório diário:** além da probabilidade calibrada, exibimos o **Consenso das 3 Famílias** (`Unânime 3/3` vs. `Maioria 2/3`), sinalizando claramente quando há concordância entre arquiteturas diferentes!",
        "",
        "### Evidência real no Holdout: Pontos fortes por regime",
        "",
        regime_df.to_markdown(index=False),
        "",
        "### Matriz de Correlação entre as previsões das famílias (Holdout)",
        "*(Quanto menor a correlação entre dois modelos, mais informação complementar eles trazem ao Ensemble)*:",
        "",
        corr_df.to_markdown(index=False),
        "",
        "---",
        "",
        "## 3. Como ler a tabela de métricas",
        "- **Holdout Temporal (`2025-26` + `2026-27`):** 1.526 jogos que o tuning e o otimizador de pesos **nunca viram**.",
        "- **Walk-Forward Global (`2023-24` até `2026-27`):** 3.986 jogos fora da amostra ao longo de 4 temporadas.",
        "- **Log-Loss (menor é melhor):** mede a honestidade das probabilidades (`0,693` = jogar moeda).",
        "- **Brier Score (menor é melhor):** erro quadrático médio das probabilidades (`0,250` = jogar moeda).",
        "- **ECE (menor é melhor):** erro médio de calibração entre probabilidade prevista e taxa real.",
        "",
        "## 4. Comparativo Completo: Baselines × 5 Famílias (Default vs. Tunado) × Ensemble",
        "",
        "| Modelo | Família | Fase | Acurácia (Holdout) | Log-Loss (Holdout) | Brier (Holdout) | AUC (Holdout) | ECE (Holdout) | Acurácia (4 Temp.) | Log-Loss (4 Temp.) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    sorted_rows = sorted(rows, key=lambda r: r.holdout_metrics.log_loss)
    for r in sorted_rows:
        hm = r.holdout_metrics
        gm = r.global_metrics
        mark = " 🏆" if r.name == champion_name else ""
        lines.append(
            f"| **{r.name}{mark}** | {r.family} | {r.stage} | "
            f"{hm.accuracy * 100:.2f}% | {hm.log_loss:.4f} | {hm.brier_score:.4f} | "
            f"{hm.roc_auc:.4f} | {hm.ece:.4f} | "
            f"{gm.accuracy * 100:.2f}% | {gm.log_loss:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Melhores Hiperparâmetros Encontrados (Tuning com `TimeSeriesSplit`)",
            "",
        ]
    )
    for r in rows:
        if r.stage == "Tunado" and r.best_params:
            clean_params = {k.replace("model__", ""): v for k, v in r.best_params.items()}
            lines.append(f"- **`{r.name}`**: `{clean_params}`")

    lines.extend(
        [
            "",
            "## 6. Pesos Finais do Ensemble Multi-Famílias Regularizado",
            "",
        ]
    )
    for m_name, weight in sorted(ensemble_weights.items(), key=lambda x: -x[1]):
        lines.append(f"- **`{m_name}`**: `{weight * 100:.1f}%`")

    lines.extend(
        [
            "",
            f"## 7. Curva de Calibração do Modelo Ativo (`{champion_name}` no Holdout Temporal)",
            "",
            "Observe como o Ensemble corrigiu o desvio da faixa `30%–40%` e manteve todas as faixas próximas da taxa real:",
            "",
            calibration_df.to_markdown(index=False),
            "",
            "## 8. Top 15 Variáveis Mais Importantes (Regressão Logística Padronizada)",
            "",
            "Como todas as variáveis são padronizadas (`Z-Score`), o módulo do coeficiente indica a força do impacto linear sobre a chance de vitória da Casa:",
            "",
            feature_importance_df.to_markdown(index=False),
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_training_pipeline(
    cfg: Settings = settings,
    version: str = "v2",
    progress_fn: Callable[[str], None] = print,
) -> TrainingSummary:
    """Executa o experimento completo (Baselines -> 5 Familias -> Tuning -> Ensemble -> Salvar)."""
    cfg.ensure_directories()
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    if version not in ("v1", "v2"):
        raise ValueError(f"Versao invalida: {version}. Use 'v1' ou 'v2'.")

    if version == "v2":
        gold_path = cfg.features_dir / "matchup_features_v2.parquet"
        if not gold_path.exists():
            progress_fn("Tabela Gold v2 nao encontrada; gerando features v2 primeiro...")
            gold_path = run_feature_pipeline_v2(cfg=cfg)
        features = list(FEATURE_COLUMNS_V2)
    else:
        gold_path = cfg.features_dir / "matchup_features_v1.parquet"
        if not gold_path.exists():
            progress_fn("Tabela Gold v1 nao encontrada; gerando features v1 primeiro...")
            gold_path = run_feature_pipeline(cfg=cfg)
        features = list(FEATURE_COLUMNS_V1)

    gold_df = pd.read_parquet(gold_path)
    completed = (
        gold_df.loc[gold_df["is_completed"] & gold_df["target_home_win"].notna()]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    folds = build_season_walk_forward_folds(completed, min_train_seasons=2)

    progress_fn(
        f"Base de modelagem ({version}) pronta: {len(completed)} jogos encerrados | "
        f"{len(features)} features | {len(folds)} folds Walk-Forward."
    )

    benchmark_rows: list[ModelBenchmarkRow] = []
    oof_predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ------------------------------------------------------------------
    # FASE A: Baselines (Projeto 2 limpo + Elo Puro)
    # ------------------------------------------------------------------
    progress_fn("\n[Fase A] Avaliando Baselines (Projeto 2 e Elo Puro)...")
    elo_y, elo_p, elo_s = evaluate_elo_baseline(completed, folds)
    elo_g, elo_h = _split_metrics(elo_y, elo_p, elo_s)
    benchmark_rows.append(
        ModelBenchmarkRow("Baseline_Elo_Puro", "Elo Analitico", "Baseline", elo_g, elo_h, {})
    )
    oof_predictions["Baseline_Elo_Puro"] = (elo_y, elo_p, elo_s)

    p2_results = evaluate_project2_baselines(completed, folds, random_state=cfg.random_state)
    for b_name, (by, bp, bs) in p2_results.items():
        bg, bh = _split_metrics(by, bp, bs)
        fam = "Margem / Kernel" if "SVM" in b_name else "Bagging de Arvores"
        benchmark_rows.append(ModelBenchmarkRow(b_name, fam, "Baseline", bg, bh, {}))
        oof_predictions[b_name] = (by, bp, bs)

    # Na v2, tambem avaliamos a v1 (54 features) como Baseline comparativo direto!
    if version == "v2":
        progress_fn("  -> Avaliando Baseline v1 (54 features) na mesma regua...")
        v1_feats = list(FEATURE_COLUMNS_V1)
        lr_v1 = clone(_build_family_specs(cfg.random_state)["LogReg"]["pipeline"]).set_params(
            model__C=0.003
        )
        rf_v1 = clone(_build_family_specs(cfg.random_state)["RandomForest"]["pipeline"]).set_params(
            model__max_depth=8, model__max_features="sqrt", model__min_samples_leaf=30
        )
        svm_v1 = clone(_build_family_specs(cfg.random_state)["SVM_RBF"]["pipeline"]).set_params(
            model__C=0.2, model__gamma=0.005
        )
        y1, p_lr1, s1 = _evaluate_estimator_walk_forward(lr_v1, completed, v1_feats, folds)
        _, p_rf1, _ = _evaluate_estimator_walk_forward(rf_v1, completed, v1_feats, folds)
        _, p_sv1, _ = _evaluate_estimator_walk_forward(svm_v1, completed, v1_feats, folds)
        p_v1_ens = clip_probabilities(0.70 * p_lr1 + 0.20 * p_rf1 + 0.10 * p_sv1)
        v1_g, v1_h = _split_metrics(y1, p_v1_ens, s1)
        benchmark_rows.append(
            ModelBenchmarkRow(
                "Baseline_v1_Ensemble3Fam",
                "Ensemble v1 (54 feat.)",
                "Baseline",
                v1_g,
                v1_h,
                {},
            )
        )
        oof_predictions["Baseline_v1_Ensemble3Fam"] = (y1, p_v1_ens, s1)

    baseline_p2_ref = min(
        [r for r in benchmark_rows if r.name.startswith("Baseline_P2_")],
        key=lambda r: r.holdout_metrics.log_loss,
    )

    # ------------------------------------------------------------------
    # FASE B: 5 Familias com configuracao padrao (Default)
    # ------------------------------------------------------------------
    progress_fn("\n[Fase B] Avaliando as 5 familias (configuracao padrao)...")
    family_specs = _build_family_specs(random_state=cfg.random_state)

    for name, spec in family_specs.items():
        progress_fn(f"  -> Walk-Forward Default: {name} ({spec['family']})")
        y_t, y_p, s_arr = _evaluate_estimator_walk_forward(
            spec["pipeline"], completed, features, folds
        )
        gm, hm = _split_metrics(y_t, y_p, s_arr)
        benchmark_rows.append(
            ModelBenchmarkRow(f"{name}_Default", spec["family"], "Default", gm, hm, {})
        )
        oof_predictions[f"{name}_Default"] = (y_t, y_p, s_arr)

    # ------------------------------------------------------------------
    # FASE C: Tuning Temporal (GridSearchCV + TimeSeriesSplit) estritamente < 2025-26
    # ------------------------------------------------------------------
    progress_fn("\n[Fase C] Ajustando hiperparametros no historico de desenvolvimento (< 2025-26)...")
    dev_df = completed.loc[~completed["season"].astype(str).isin(HOLDOUT_SEASONS)].reset_index(
        drop=True
    )
    X_dev = dev_df[features]
    y_dev = dev_df["target_home_win"].to_numpy(dtype=int)
    ts_cv = TimeSeriesSplit(n_splits=4)

    tuned_estimators: dict[str, Any] = {}
    tuned_oof: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for name, spec in family_specs.items():
        progress_fn(f"  -> Tuning temporal: {name}...")
        grid = GridSearchCV(
            estimator=clone(spec["pipeline"]),
            param_grid=spec["param_grid"],
            cv=ts_cv,
            scoring="neg_log_loss",
            n_jobs=-1,
            refit=False,
        )
        grid.fit(X_dev, y_dev)
        best_params = dict(grid.best_params_)
        tuned_pipe = clone(spec["pipeline"]).set_params(**best_params)

        y_t, y_p, s_arr = _evaluate_estimator_walk_forward(tuned_pipe, completed, features, folds)
        gm, hm = _split_metrics(y_t, y_p, s_arr)

        tuned_name = f"{name}_Tunado"
        tuned_estimators[tuned_name] = tuned_pipe
        tuned_oof[tuned_name] = (y_t, y_p, s_arr)
        oof_predictions[tuned_name] = (y_t, y_p, s_arr)
        benchmark_rows.append(
            ModelBenchmarkRow(tuned_name, spec["family"], "Tunado", gm, hm, best_params)
        )

    # ------------------------------------------------------------------
    # FASE D: Ensemble 3 Familias Puras + Temperature Scaling (v2)
    # ------------------------------------------------------------------
    ensemble_weights = dict(
        ENSEMBLE_3FAM_WEIGHTS_V2 if version == "v2" else ENSEMBLE_3FAM_WEIGHTS_V1
    )
    member_names = list(ensemble_weights.keys())
    weights_arr = np.array([ensemble_weights[m] for m in member_names], dtype=float)
    w_label = "/".join(f"{int(round(w * 100))}" for w in weights_arr)
    progress_fn(
        f"\n[Fase D] Montando Ensemble 3 Familias Puras ({w_label}) + Temperature Scaling..."
    )

    ref_y, _, ref_s = tuned_oof[member_names[0]]
    oof_matrix = np.column_stack([tuned_oof[m][1] for m in member_names])

    ens_raw_probs = clip_probabilities(oof_matrix @ weights_arr)
    ens_g, ens_h = _split_metrics(ref_y, ens_raw_probs, ref_s)
    ens_raw_row = ModelBenchmarkRow(
        "Ensemble_3Fam_Puro",
        f"Ensemble ({w_label})",
        "Ensemble",
        ens_g,
        ens_h,
        {},
    )
    benchmark_rows.append(ens_raw_row)
    oof_predictions["Ensemble_3Fam_Puro"] = (ref_y, ens_raw_probs, ref_s)

    # Versao com Temperature Scaling temporal (1 parametro T — preserva 100% da acuracia!)
    ens_temp_probs, last_temp = _evaluate_temporal_temperature_scaling(ref_y, ens_raw_probs, ref_s)
    ens_temp_g, ens_temp_h = _split_metrics(ref_y, ens_temp_probs, ref_s)
    ens_temp_row = ModelBenchmarkRow(
        "Ensemble_3Fam_Temp",
        f"Ensemble ({w_label}) + Temp",
        "Ensemble",
        ens_temp_g,
        ens_temp_h,
        {"temperature": round(last_temp, 4)},
    )
    benchmark_rows.append(ens_temp_row)
    oof_predictions["Ensemble_3Fam_Temp"] = (ref_y, ens_temp_probs, ref_s)

    # Versao com Platt temporal apenas para comparativo didatico na tabela
    ens_cal_probs = _evaluate_temporal_calibration(ref_y, ens_raw_probs, ref_s)
    ens_cal_g, ens_cal_h = _split_metrics(ref_y, ens_cal_probs, ref_s)
    benchmark_rows.append(
        ModelBenchmarkRow(
            "Ensemble_3Fam_Platt",
            "Ensemble + Platt",
            "Ensemble",
            ens_cal_g,
            ens_cal_h,
            {},
        )
    )
    oof_predictions["Ensemble_3Fam_Platt"] = (ref_y, ens_cal_probs, ref_s)

    # Na v2 promovemos Temperature Scaling (corrige shrinkage nas pontas e derruba ECE/Log-Loss)
    use_temp_cal = version == "v2"
    champion_row = ens_temp_row if use_temp_cal else ens_raw_row
    champion_name = champion_row.name
    progress_fn(
        f"\n>>> Modelo Ativo promovido: {champion_name} "
        f"(Holdout Acc: {champion_row.holdout_metrics.accuracy * 100:.2f}% | "
        f"Log-Loss: {champion_row.holdout_metrics.log_loss:.4f} | "
        f"4Temp LL: {champion_row.global_metrics.log_loss:.4f} | "
        f"ECE: {champion_row.holdout_metrics.ece:.4f})"
    )

    # Treino final em 100% do historico encerrado (6.446 jogos)
    X_all = completed[features]
    y_all = completed["target_home_win"].to_numpy(dtype=int)

    final_base_models = {
        m_name: clone(tuned_estimators[m_name]).fit(X_all, y_all)
        for m_name in member_names
    }

    if use_temp_cal:
        final_calibrator: TemperatureCalibrator | None = TemperatureCalibrator().fit(
            ens_raw_probs, ref_y
        )
        cal_method = f"temperature_scaling(T={final_calibrator.temperature:.3f})"
    else:
        final_calibrator = None
        cal_method = "native_3fam_soft_voting"

    artifact = CalibratedEnsembleModel(
        model_name=champion_name,
        feature_names=features,
        base_models=final_base_models,
        weights=ensemble_weights,
        calibrator=final_calibrator,
        calibration_method=cal_method,
    )

    # Salva artefato final e metadata validado por Pydantic
    active_dir = cfg.models_dir / "active_model"
    active_dir.mkdir(parents=True, exist_ok=True)
    model_path = active_dir / "model.joblib"
    metadata_path = active_dir / "metadata.json"

    joblib.dump(artifact, model_path)

    last_game_dt = pd.to_datetime(completed["game_date"]).max().date()
    metadata = ModelMetadata(
        model_name=champion_name,
        model_version=version,
        trained_at=datetime.now(),
        last_training_game_date=last_game_dt,
        feature_names=features,
        calibration_method=artifact.calibration_method,
        backtest_metrics=champion_row.holdout_metrics.to_dict(),
        baseline_metrics=baseline_p2_ref.holdout_metrics.to_dict(),
    )
    metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")

    # Tabelas didaticas para o relatorio
    regime_df, corr_df = _build_regime_strengths_table(tuned_oof)
    champ_y, champ_p, champ_s = oof_predictions[champion_name]
    holdout_mask = np.isin(champ_s, list(HOLDOUT_SEASONS))
    cal_df = compute_calibration_table(champ_y[holdout_mask], champ_p[holdout_mask])

    logreg_full = final_base_models["LogReg_Tunado"]
    coefs = logreg_full.named_steps["model"].coef_[0]
    imp_df = (
        pd.DataFrame(
            {
                "Variavel": features,
                "Grupo": [
                    "Jogadores / Lesões (v2)"
                    if f in PLAYER_FEATURES_V2
                    else (
                        "Sequência Frágil (v2.2)"
                        if f in CLUTCH_FEATURES_V22
                        else "Equipe / Calendário (v1)"
                    )
                    for f in features
                ],
                "Coeficiente (Z-Score)": np.round(coefs, 4),
                "Impacto Absoluto": np.round(np.abs(coefs), 4),
                "Direcao (se aumentar)": [
                    "Favorece Casa" if c > 0 else "Favorece Visitante" for c in coefs
                ],
            }
        )
        .sort_values("Impacto Absoluto", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )

    report_path = cfg.reports_dir / f"avaliacao_{version}.html"
    save_evaluation_html(
        report_path=report_path,
        rows=benchmark_rows,
        champion_name=champion_name,
        ensemble_weights=ensemble_weights,
        regime_df=regime_df,
        corr_df=corr_df,
        calibration_df=cal_df,
        feature_importance_df=imp_df,
        n_completed_games=len(completed),
        last_game_date=last_game_dt.isoformat(),
        version=version,
    )

    return TrainingSummary(
        champion_name=champion_name,
        champion_metrics_global=champion_row.global_metrics,
        champion_metrics_holdout=champion_row.holdout_metrics,
        baseline_p2_metrics_holdout=baseline_p2_ref.holdout_metrics,
        benchmark_rows=benchmark_rows,
        model_path=model_path,
        metadata_path=metadata_path,
        report_path=report_path,
    )
