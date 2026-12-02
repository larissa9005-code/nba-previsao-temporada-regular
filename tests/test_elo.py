"""Testes unitarios do Bloco 1 (Rating Elo Dinamico)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_previsao.features.elo import (
    HOME_COURT_ADVANTAGE,
    INITIAL_ELO,
    compute_elo_features,
    expected_home_win_prob,
)


def _make_game(
    game_id: str,
    season: str,
    game_date: str,
    home_id: int,
    away_id: int,
    home_pts: float | None,
    away_pts: float | None,
    is_completed: bool = True,
) -> dict:
    return {
        "game_id": game_id,
        "season": season,
        "game_date": pd.Timestamp(game_date),
        "home_team_id": home_id,
        "home_team_abbr": f"T{home_id}",
        "away_team_id": away_id,
        "away_team_abbr": f"T{away_id}",
        "is_completed": is_completed,
        "home_pts": home_pts if is_completed else np.nan,
        "away_pts": away_pts if is_completed else np.nan,
        "home_win": (1 if home_pts > away_pts else 0) if is_completed else pd.NA,
    }


def test_equal_teams_home_has_hca_advantage() -> None:
    p = expected_home_win_prob(1500.0, 1500.0, home_advantage=HOME_COURT_ADVANTAGE)
    # Com +70 de vantagem de mando, a probabilidade esperada e ~59.9%
    assert 0.59 < p < 0.61


def test_elo_zero_sum_conservation_and_season_regression() -> None:
    games = pd.DataFrame(
        [
            # Temporada 1: Time 1 vence Time 2 por 15 pontos em casa
            _make_game("0020001", "2024-25", "2024-10-25", 1, 2, 115.0, 100.0, True),
            # Ainda na Temporada 1: revanche -> Time 1 deve entrar com Elo > 1500
            _make_game("0020002", "2024-25", "2024-10-28", 2, 1, 100.0, 110.0, True),
            # Nova temporada 2025-26: ambos devem sofrer regressao de 25% para 1500
            _make_game("0020003", "2025-26", "2025-10-22", 1, 2, 105.0, 102.0, True),
        ]
    )

    elo = compute_elo_features(games)

    # Jogo 1: ambos comecam em 1500
    assert elo.loc[0, "home_elo_pre"] == pytest.approx(INITIAL_ELO)
    assert elo.loc[0, "away_elo_pre"] == pytest.approx(INITIAL_ELO)

    # Jogo 2: soma dos Elos conservada em 3000 (zero-sum) e Time 1 subiu
    sum_game2 = elo.loc[1, "home_elo_pre"] + elo.loc[1, "away_elo_pre"]
    assert sum_game2 == pytest.approx(2 * INITIAL_ELO)
    assert elo.loc[1, "away_elo_pre"] > INITIAL_ELO
    assert elo.loc[1, "home_elo_pre"] < INITIAL_ELO

    # Jogo 3 (nova temporada): soma ainda conservada em 3000 e regressao aplicada
    sum_game3 = elo.loc[2, "home_elo_pre"] + elo.loc[2, "away_elo_pre"]
    assert sum_game3 == pytest.approx(2 * INITIAL_ELO)
    assert elo.loc[2, "home_elo_pre"] > INITIAL_ELO


def test_future_games_do_not_alter_elo_ratings() -> None:
    games = pd.DataFrame(
        [
            _make_game("0020001", "2026-27", "2026-11-28", 1, 2, 120.0, 100.0, True),
            _make_game("0020002", "2026-27", "2026-11-30", 1, 2, None, None, False),
            _make_game("0020003", "2026-27", "2026-12-02", 1, 2, None, None, False),
        ]
    )
    elo = compute_elo_features(games)
    # Os dois jogos futuros devem herdar exatamente o mesmo Elo pre-jogo
    assert elo.loc[1, "home_elo_pre"] == pytest.approx(elo.loc[2, "home_elo_pre"])
    assert elo.loc[1, "away_elo_pre"] == pytest.approx(elo.loc[2, "away_elo_pre"])
