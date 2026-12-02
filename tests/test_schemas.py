"""Testes unitarios dos contratos de dados (Camada Silver e modelos Pydantic)."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from nba_previsao.config import Settings
from nba_previsao.schemas import (
    DataContractError,
    GamePrediction,
    ModelMetadata,
    validate_silver_games,
)


def _build_valid_silver_df() -> pd.DataFrame:
    """Cria uma tabela Silver sintetica valida com 1 jogo encerrado e 1 futuro."""
    return pd.DataFrame(
        [
            {
                "game_id": "0022500001",
                "season": "2025-26",
                "game_date": date(2025, 10, 22),
                "home_team_id": 1610612738,
                "home_team_abbr": "BOS",
                "away_team_id": 1610612752,
                "away_team_abbr": "NYK",
                "is_completed": True,
                "home_pts": 118.0,
                "away_pts": 109.0,
                "home_win": 1,
                "home_fgm": 44.0,
                "home_fga": 88.0,
                "home_fg3m": 18.0,
                "home_fg3a": 45.0,
                "home_ftm": 12.0,
                "home_fta": 15.0,
                "home_oreb": 10.0,
                "home_dreb": 35.0,
                "home_tov": 11.0,
                "home_ast": 29.0,
                "away_fgm": 41.0,
                "away_fga": 87.0,
                "away_fg3m": 12.0,
                "away_fg3a": 34.0,
                "away_ftm": 15.0,
                "away_fta": 19.0,
                "away_oreb": 9.0,
                "away_dreb": 31.0,
                "away_tov": 14.0,
                "away_ast": 23.0,
            },
            {
                "game_id": "0022500002",
                "season": "2025-26",
                "game_date": date(2026, 12, 1),
                "home_team_id": 1610612747,
                "home_team_abbr": "LAL",
                "away_team_id": 1610612744,
                "away_team_abbr": "GSW",
                "is_completed": False,
                "home_pts": np.nan,
                "away_pts": np.nan,
                "home_win": pd.NA,
                "home_fgm": np.nan,
                "home_fga": np.nan,
                "home_fg3m": np.nan,
                "home_fg3a": np.nan,
                "home_ftm": np.nan,
                "home_fta": np.nan,
                "home_oreb": np.nan,
                "home_dreb": np.nan,
                "home_tov": np.nan,
                "home_ast": np.nan,
                "away_fgm": np.nan,
                "away_fga": np.nan,
                "away_fg3m": np.nan,
                "away_fg3a": np.nan,
                "away_ftm": np.nan,
                "away_fta": np.nan,
                "away_oreb": np.nan,
                "away_dreb": np.nan,
                "away_tov": np.nan,
                "away_ast": np.nan,
            },
        ]
    )


def test_silver_valid_dataframe_passes() -> None:
    df = _build_valid_silver_df()
    validated = validate_silver_games(df)
    assert len(validated) == 2


def test_silver_rejects_future_game_with_non_null_target() -> None:
    """Garante que nunca repetiremos o bug de marcar jogo futuro como home_win=0."""
    df = _build_valid_silver_df()
    df.loc[1, "home_win"] = 0
    with pytest.raises(DataContractError, match="Jogos futuros"):
        validate_silver_games(df)


def test_silver_rejects_duplicate_game_id() -> None:
    df = _build_valid_silver_df()
    df.loc[1, "game_id"] = df.loc[0, "game_id"]
    with pytest.raises(DataContractError, match="duplicados"):
        validate_silver_games(df)


def test_silver_rejects_same_home_and_away_team() -> None:
    df = _build_valid_silver_df()
    df.loc[0, "away_team_id"] = df.loc[0, "home_team_id"]
    with pytest.raises(DataContractError, match="Mandante igual"):
        validate_silver_games(df)


def test_silver_rejects_inconsistent_home_win_label() -> None:
    df = _build_valid_silver_df()
    # Casa fez 118 x 109, mas marcamos home_win = 0 (errado!)
    df.loc[0, "home_win"] = 0
    with pytest.raises(DataContractError, match="Inconsistencia"):
        validate_silver_games(df)


def test_silver_rejects_tie_in_completed_game() -> None:
    df = _build_valid_silver_df()
    df.loc[0, "away_pts"] = df.loc[0, "home_pts"]
    with pytest.raises(DataContractError, match="Empates"):
        validate_silver_games(df)


def test_silver_rejects_negative_box_score_stat() -> None:
    df = _build_valid_silver_df()
    df.loc[0, "home_tov"] = -1.0
    with pytest.raises(DataContractError, match="negativos"):
        validate_silver_games(df)


def test_game_prediction_requires_probabilities_to_sum_to_one() -> None:
    valid = GamePrediction(
        game_id="0022500002",
        game_date=date(2026, 12, 1),
        home_team="LAL",
        away_team="GSW",
        prob_home_raw=0.61,
        prob_home_calibrated=0.60,
        prob_away_calibrated=0.40,
        predicted_winner="Casa",
        confidence_level="Moderada",
    )
    assert valid.prob_home_calibrated == 0.60

    with pytest.raises(ValidationError, match="somar 1.0"):
        GamePrediction(
            game_id="0022500002",
            game_date=date(2026, 12, 1),
            home_team="LAL",
            away_team="GSW",
            prob_home_raw=0.61,
            prob_home_calibrated=0.65,
            prob_away_calibrated=0.45,
            predicted_winner="Casa",
            confidence_level="Moderada",
        )


def test_model_metadata_and_settings_paths(tmp_path) -> None:
    cfg = Settings(project_root=tmp_path)
    cfg.ensure_directories()
    assert cfg.raw_dir.exists()
    assert cfg.processed_dir.exists()
    assert cfg.features_dir.exists()
    assert cfg.models_dir.exists()
    assert cfg.reports_dir.exists()

    meta = ModelMetadata(
        model_name="logreg_v1",
        model_version="v1",
        trained_at=datetime(2026, 11, 30, 14, 0, 0),
        last_training_game_date=date(2026, 11, 29),
        feature_names=["diff_elo_pre", "diff_net_rtg_ewm15"],
        calibration_method="sigmoid",
        backtest_metrics={"accuracy": 0.665, "log_loss": 0.608},
    )
    assert meta.model_version == "v1"
