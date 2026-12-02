"""Motor de inferencia diaria: carrega o modelo ativo e gera previsoes validadas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from nba_previsao.config import Settings, settings
from nba_previsao.features.builder import run_feature_pipeline, run_feature_pipeline_v2
from nba_previsao.modeling.calibration import CalibratedEnsembleModel
from nba_previsao.reporting.explain import explain_games
from nba_previsao.schemas import GamePrediction, ModelMetadata


@dataclass(frozen=True)
class GamePredictionDetail:
    """Combina o contrato `GamePrediction` com os votos individuais e lista de lesoes."""

    prediction: GamePrediction
    component_probs_home: dict[str, float]
    consensus_label: str
    home_team_abbr: str
    away_team_abbr: str
    home_injuries: list[str]
    away_injuries: list[str]


@dataclass(frozen=True)
class RoundPredictions:
    """Pacote completo de previsoes de uma rodada pronta para virar Markdown."""

    target_date: date
    metadata: ModelMetadata
    ensemble_weights: dict[str, float]
    items: list[GamePredictionDetail]


def classify_confidence(
    prob_home: float,
    cfg: Settings = settings,
) -> str:
    """Classifica o nivel de confianca pela probabilidade do favorito."""
    fav_prob = max(prob_home, 1.0 - prob_home)
    if fav_prob >= cfg.high_confidence_threshold:
        return "Alta"
    if fav_prob >= cfg.moderate_confidence_threshold:
        return "Moderada"
    return "Baixa"


def compute_family_consensus(component_probs_home: dict[str, float]) -> str:
    """Resume quantas familias do Ensemble concordam no vencedor previsto."""
    if not component_probs_home:
        return "N/A"
    total = len(component_probs_home)
    home_votes = sum(1 for p in component_probs_home.values() if p >= 0.5)
    away_votes = total - home_votes
    if home_votes == total:
        return f"Unânime ({total}/{total} Casa)"
    if away_votes == total:
        return f"Unânime ({total}/{total} Visitante)"
    if home_votes > away_votes:
        return f"Maioria ({home_votes}/{total} Casa)"
    if away_votes > home_votes:
        return f"Maioria ({away_votes}/{total} Visitante)"
    return f"Empate ({home_votes}x{away_votes})"


def _load_or_refresh_gold(cfg: Settings, version: str) -> pd.DataFrame:
    silver_path = cfg.processed_dir / "games.parquet"
    injuries_path = cfg.raw_dir / "injuries_latest.parquet"

    if version == "v2":
        gold_path = cfg.features_dir / "matchup_features_v2.parquet"
        needs_refresh = not gold_path.exists()
        if not needs_refresh and silver_path.exists():
            needs_refresh = silver_path.stat().st_mtime > gold_path.stat().st_mtime
        if not needs_refresh and injuries_path.exists():
            needs_refresh = injuries_path.stat().st_mtime > gold_path.stat().st_mtime
        if needs_refresh:
            gold_path = run_feature_pipeline_v2(cfg=cfg)
        return pd.read_parquet(gold_path)

    gold_path = cfg.features_dir / "matchup_features_v1.parquet"
    if not gold_path.exists() or (
        silver_path.exists() and silver_path.stat().st_mtime > gold_path.stat().st_mtime
    ):
        gold_path = run_feature_pipeline(cfg=cfg)

    return pd.read_parquet(gold_path)


def _load_injuries_by_team(cfg: Settings) -> dict[str, list[str]]:
    injuries_path = cfg.raw_dir / "injuries_latest.parquet"
    if not injuries_path.exists():
        return {}
    inj_df = pd.read_parquet(injuries_path)
    if inj_df.empty:
        return {}
    by_team: dict[str, list[str]] = {}
    for row in inj_df.itertuples(index=False):
        abbr = str(row.team_abbr).upper()
        prob = float(row.play_prob)
        if prob >= 0.99:
            continue
        label = f"{row.player_name} ({row.status})"
        by_team.setdefault(abbr, []).append(label)
    return by_team


def _resolve_target_date(gold_df: pd.DataFrame, target_date_str: str | None) -> pd.Timestamp:
    """Resolve a data solicitada (ou hoje / proxima rodada futura se omitida)."""
    if target_date_str:
        return pd.to_datetime(target_date_str).normalize()

    today_ts = pd.Timestamp.today().normalize()
    if (gold_df["game_date"] == today_ts).any():
        return today_ts

    future = gold_df.loc[~gold_df["is_completed"]]
    if not future.empty:
        return pd.to_datetime(future["game_date"].min()).normalize()

    return pd.to_datetime(gold_df["game_date"].max()).normalize()


def predict_round(
    target_date_str: str | None = None,
    cfg: Settings = settings,
) -> RoundPredictions:
    """Gera previsoes calibradas, consenso de familias e explicacoes para a data escolhida."""
    active_dir = cfg.models_dir / "active_model"
    model_path = active_dir / "model.joblib"
    metadata_path = active_dir / "metadata.json"

    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Modelo ativo nao encontrado em `models/active_model/`. "
            "Execute `python -m nba_previsao treinar` primeiro."
        )

    artifact: CalibratedEnsembleModel = joblib.load(model_path)
    metadata = ModelMetadata.model_validate_json(metadata_path.read_text(encoding="utf-8"))

    gold_df = _load_or_refresh_gold(cfg, version=metadata.model_version)
    injuries_by_team = _load_injuries_by_team(cfg)
    gold_df["game_date"] = pd.to_datetime(gold_df["game_date"]).dt.normalize()

    target_ts = _resolve_target_date(gold_df, target_date_str)
    day_games = (
        gold_df.loc[gold_df["game_date"] == target_ts]
        .sort_values("game_id")
        .reset_index(drop=True)
    )

    if day_games.empty:
        return RoundPredictions(
            target_date=target_ts.date(),
            metadata=metadata,
            ensemble_weights=dict(artifact.weights),
            items=[],
        )

    probs_raw = artifact.predict_raw_proba_home(day_games)
    probs_cal = artifact.predict_proba_home(day_games)
    comp_dict = artifact.predict_components(day_games)
    explanations = explain_games(artifact, day_games, top_k=4)

    items: list[GamePredictionDetail] = []
    for i, row in day_games.iterrows():
        p_raw = float(probs_raw[i])
        p_home = float(probs_cal[i])
        p_away = round(1.0 - p_home, 6)
        p_home_clean = round(p_home, 6)

        winner = "Casa" if p_home_clean >= 0.5 else "Visitante"
        confidence = classify_confidence(p_home_clean, cfg=cfg)

        comp_for_game = {
            m_name.replace("_Tunado", ""): float(arr[i]) for m_name, arr in comp_dict.items()
        }
        consensus = compute_family_consensus(comp_for_game)

        pred = GamePrediction(
            game_id=str(row["game_id"]),
            game_date=target_ts.date(),
            home_team=str(row["home_team_abbr"]),
            away_team=str(row["away_team_abbr"]),
            prob_home_raw=round(p_raw, 6),
            prob_home_calibrated=p_home_clean,
            prob_away_calibrated=p_away,
            predicted_winner=winner,
            confidence_level=confidence,
            top_factors=explanations[i],
        )

        h_abbr = str(row["home_team_abbr"])
        a_abbr = str(row["away_team_abbr"])
        items.append(
            GamePredictionDetail(
                prediction=pred,
                component_probs_home=comp_for_game,
                consensus_label=consensus,
                home_team_abbr=h_abbr,
                away_team_abbr=a_abbr,
                home_injuries=injuries_by_team.get(h_abbr, []),
                away_injuries=injuries_by_team.get(a_abbr, []),
            )
        )

    # Ordena do jogo de maior confianca para o mais equilibrado
    items.sort(
        key=lambda item: max(
            item.prediction.prob_home_calibrated,
            item.prediction.prob_away_calibrated,
        ),
        reverse=True,
    )

    return RoundPredictions(
        target_date=target_ts.date(),
        metadata=metadata,
        ensemble_weights=dict(artifact.weights),
        items=items,
    )
