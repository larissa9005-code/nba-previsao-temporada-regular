"""Motor de explicabilidade por jogo (TreeSHAP + contribuicao linear agrupada por conceito)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from nba_previsao.features.players import PLAYER_FEATURES_V2
from nba_previsao.modeling.calibration import CalibratedEnsembleModel
from nba_previsao.schemas import FeatureContribution


def _feature_to_concept(feature_name: str) -> str:
    """Agrupa variaveis tecnicas em 8 conceitos intuitivos de basquete."""
    if feature_name in PLAYER_FEATURES_V2:
        return "players"
    if "close_wins" in feature_name:
        return "clutch"
    if "elo" in feature_name:
        return "elo"
    if any(k in feature_name for k in ("rest_days", "b2b", "games_last_7d", "3in4", "road_trip")):
        return "fatigue"
    if feature_name.startswith("h2h_"):
        return "h2h"
    if any(k in feature_name for k in ("efg", "tov_pct", "orb_pct", "ftr")):
        return "four_factors"
    if any(k in feature_name for k in ("net_rtg", "off_rtg", "def_rtg", "pace", "pts_margin")):
        return "efficiency"
    return "season_venue"


_CONCEPT_LABELS: dict[str, str] = {
    "players": "Elenco, Jogadores e Desfalques (v2)",
    "clutch": "Estabilidade da Sequência (Vitórias Apertadas ≤ 5 pts)",
    "elo": "Rating Elo (Força Relativa)",
    "efficiency": "Eficiência / Net Rating",
    "four_factors": "Four Factors (Arremesso, Erros, Rebotes, LL)",
    "fatigue": "Fadiga e Calendário",
    "season_venue": "Campanha na Temporada e Mando",
    "h2h": "Confronto Direto (H2H)",
}


def _extract_model_attributions(
    pipeline: Any,
    X: pd.DataFrame,
) -> np.ndarray | None:
    """Extrai contribuicoes por feature na escala aproximada de log-odds."""
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline

    # Transforma X usando todas as etapas de pre-processamento do pipeline (imputer/scaler)
    X_trans = X.copy()
    if hasattr(pipeline, "steps"):
        for _, step in pipeline.steps[:-1]:
            X_trans = step.transform(X_trans)
    X_arr = np.asarray(X_trans, dtype=float)

    # 1. Regressao Logistica: contribuicao linear exata em log-odds (coef * z_score)
    if isinstance(model, LogisticRegression):
        return X_arr * model.coef_[0]

    # 2. Modelos de arvore (RF, XGBoost, LightGBM): TreeSHAP exato
    model_cls = type(model).__name__
    if isinstance(model, RandomForestClassifier) or model_cls in (
        "XGBClassifier",
        "LGBMClassifier",
    ):
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_arr)
        if isinstance(sv, list):
            sv = np.asarray(sv[1], dtype=float)
        else:
            sv = np.asarray(sv, dtype=float)
            if sv.ndim == 3:
                sv = sv[:, :, 1]

        # RandomForest retorna SHAP em probabilidade (~0.25x log-odds perto de 0.5)
        if isinstance(model, RandomForestClassifier):
            sv = sv * 4.0
        return sv

    # SVM RBF e MLP nao tem SHAP analitico rapido; os demais membros do ensemble cobrem
    return None


def _fmt(val: Any, fmt: str = ".1f", fallback: str = "N/D") -> str:
    if val is None or pd.isna(val):
        return fallback
    return format(float(val), fmt)


def _describe_concept(concept: str, row: pd.Series) -> str:
    """Gera um resumo legivel em portugues com os numeros reais do jogo."""
    home = str(row.get("home_team_abbr", "Casa"))
    away = str(row.get("away_team_abbr", "Vis"))

    if concept == "players":
        h_av = _fmt(row.get("home_avail_gmsc_top8"), ".1f")
        a_av = _fmt(row.get("away_avail_gmsc_top8"), ".1f")
        h_mp = row.get("home_missing_impact_pct", np.nan)
        a_mp = row.get("away_missing_impact_pct", np.nan)
        h_star = " *(astro #1 fora/dúvida)*" if pd.notna(row.get("home_top1_missing")) and float(row.get("home_top1_missing")) >= 0.5 else ""
        a_star = " *(astro #1 fora/dúvida)*" if pd.notna(row.get("away_top1_missing")) and float(row.get("away_top1_missing")) >= 0.5 else ""
        return (
            f"Força Top-8 disp. (GmSc): {home} {h_av} vs. {away} {a_av} | "
            f"Impacto ausente: {home} {_fmt(h_mp * 100 if pd.notna(h_mp) else np.nan, '.0f')}%{h_star} vs. "
            f"{away} {_fmt(a_mp * 100 if pd.notna(a_mp) else np.nan, '.0f')}%{a_star}"
        )

    if concept == "clutch":
        h5 = int(round(float(row.get("home_close_wins_5", 0) or 0)))
        a5 = int(round(float(row.get("away_close_wins_5", 0) or 0)))
        h10 = int(round(float(row.get("home_close_wins_10", 0) or 0)))
        a10 = int(round(float(row.get("away_close_wins_10", 0) or 0)))
        return (
            f"Vitórias apertadas (≤5 pts): {home} {h5}/5j ({h10}/10j) vs. "
            f"{away} {a5}/5j ({a10}/10j)"
        )

    if concept == "elo":
        return (
            f"{home} {_fmt(row.get('home_elo_pre'), '.0f')} vs. "
            f"{away} {_fmt(row.get('away_elo_pre'), '.0f')} "
            f"(Prob. Elo Casa: {_fmt(row.get('elo_home_win_prob', np.nan) * 100, '.1f')}%)"
        )

    if concept == "efficiency":
        return (
            f"NetRtg 15j: {home} {_fmt(row.get('home_net_rtg_ewm15'), '+.1f')} vs. "
            f"{away} {_fmt(row.get('away_net_rtg_ewm15'), '+.1f')} | "
            f"5j: {_fmt(row.get('home_net_rtg_ewm5'), '+.1f')} vs. "
            f"{_fmt(row.get('away_net_rtg_ewm5'), '+.1f')}"
        )

    if concept == "four_factors":
        efg = row.get("diff_efg_ewm15", np.nan)
        tov = row.get("diff_tov_pct_ewm15", np.nan)
        orb = row.get("diff_orb_pct_ewm15", np.nan)
        return (
            f"Dif. Casa−Vis (15j): eFG% {_fmt(efg * 100 if pd.notna(efg) else np.nan, '+.1f')} pp, "
            f"TOV% {_fmt(tov * 100 if pd.notna(tov) else np.nan, '+.1f')} pp, "
            f"ORB% {_fmt(orb * 100 if pd.notna(orb) else np.nan, '+.1f')} pp"
        )

    if concept == "fatigue":
        h_rest = _fmt(row.get("home_rest_days"), ".0f")
        a_rest = _fmt(row.get("away_rest_days"), ".0f")
        flags: list[str] = []
        if row.get("home_is_b2b", 0) == 1:
            flags.append(f"{home} em B2B")
        if row.get("away_is_b2b", 0) == 1:
            flags.append(f"{away} em B2B")
        if row.get("away_is_3in4", 0) == 1:
            flags.append(f"{away} 3-em-4 noites")
        if row.get("home_is_3in4", 0) == 1:
            flags.append(f"{home} 3-em-4 noites")
        rt = row.get("away_road_trip_len", 0)
        if pd.notna(rt) and float(rt) >= 3:
            flags.append(f"{away} {int(rt)}º jogo seguido fora")
        extra = f" ({', '.join(flags)})" if flags else ""
        return f"Descanso: {home} {h_rest}d vs. {away} {a_rest}d{extra}"

    if concept == "h2h":
        cnt = int(row.get("h2h_games_count_5", 0) or 0)
        if cnt == 0:
            return "Sem confrontos prévios recentes na base"
        wr = row.get("h2h_home_win_rate_5", np.nan)
        mg = row.get("h2h_home_margin_5", np.nan)
        wins = int(round(float(wr) * cnt)) if pd.notna(wr) else 0
        return f"Últimos {cnt} jogos: {home} venceu {wins}/{cnt} (saldo {_fmt(mg, '+.1f')} pts)"

    # season_venue
    hs = row.get("home_season_win_pct", np.nan)
    as_ = row.get("away_season_win_pct", np.nan)
    hv = row.get("home_venue_win_rate_10", np.nan)
    av = row.get("away_venue_win_rate_10", np.nan)
    return (
        f"Temp.: {home} {_fmt(hs * 100 if pd.notna(hs) else np.nan, '.0f')}% vs. "
        f"{away} {_fmt(as_ * 100 if pd.notna(as_) else np.nan, '.0f')}% | "
        f"Mando (10j): {_fmt(hv * 100 if pd.notna(hv) else np.nan, '.0f')}% casa vs. "
        f"{_fmt(av * 100 if pd.notna(av) else np.nan, '.0f')}% fora"
    )


def explain_games(
    artifact: CalibratedEnsembleModel,
    games_df: pd.DataFrame,
    top_k: int = 4,
) -> list[list[FeatureContribution]]:
    """Retorna os `top_k` fatores conceituais explicativos para cada partida."""
    if games_df.empty:
        return []

    X = games_df.loc[:, artifact.feature_names]
    n_games, n_features = X.shape

    blended_attr = np.zeros((n_games, n_features), dtype=float)
    total_w = 0.0

    for name, est in artifact.base_models.items():
        w = float(artifact.weights.get(name, 0.0))
        if w <= 0.0:
            continue
        attr = _extract_model_attributions(est, X)
        if attr is not None:
            blended_attr += w * attr
            total_w += w

    if total_w > 0.0:
        blended_attr /= total_w

    concepts = [_feature_to_concept(f) for f in artifact.feature_names]
    all_explanations: list[list[FeatureContribution]] = []

    for row_idx in range(n_games):
        row = games_df.iloc[row_idx]
        concept_sums: dict[str, float] = {}
        for feat_idx, concept in enumerate(concepts):
            concept_sums[concept] = concept_sums.get(concept, 0.0) + float(
                blended_attr[row_idx, feat_idx]
            )

        ranked = sorted(concept_sums.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        contributions = [
            FeatureContribution(
                feature_name=concept,
                display_label=_CONCEPT_LABELS[concept],
                value_summary=_describe_concept(concept, row),
                impact_on_home_win=round(impact, 4),
            )
            for concept, impact in ranked
        ]
        all_explanations.append(contributions)

    return all_explanations
