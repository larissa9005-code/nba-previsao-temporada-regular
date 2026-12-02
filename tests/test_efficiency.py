"""Testes unitarios do Bloco 2 (Posses, ORtg, DRtg, Net Rating e Four Factors)."""

from __future__ import annotations

import pandas as pd
import pytest

from nba_previsao.features.efficiency import build_team_game_efficiency


def test_efficiency_and_four_factors_match_manual_calculations() -> None:
    # Jogo sintetico com numeros redondos para conferir cada formula a mao:
    # Home: FGA=80, FGM=40, FG3M=10, FTA=25, OREB=10, DREB=30, TOV=10, PTS=110
    #   Poss_home = 80 - 10 + 10 + 0.44 * 25 = 91.0
    # Away: FGA=90, FGM=35, FG3M=10, FTA=25, OREB=10, DREB=30, TOV=10, PTS=100
    #   Poss_away = 90 - 10 + 10 + 0.44 * 25 = 101.0
    #   Game pace = (91 + 101) / 2 = 96.0 posses
    games = pd.DataFrame(
        [
            {
                "game_id": "0029990001",
                "season": "2026-27",
                "game_date": pd.Timestamp("2026-11-29"),
                "home_team_id": 1,
                "home_team_abbr": "HOM",
                "away_team_id": 2,
                "away_team_abbr": "AWY",
                "is_completed": True,
                "home_pts": 110.0,
                "away_pts": 100.0,
                "home_win": 1,
                "home_fgm": 40.0,
                "home_fga": 80.0,
                "home_fg3m": 10.0,
                "home_fg3a": 30.0,
                "home_ftm": 20.0,
                "home_fta": 25.0,
                "home_oreb": 10.0,
                "home_dreb": 30.0,
                "home_tov": 10.0,
                "home_ast": 24.0,
                "away_fgm": 35.0,
                "away_fga": 90.0,
                "away_fg3m": 10.0,
                "away_fg3a": 32.0,
                "away_ftm": 20.0,
                "away_fta": 25.0,
                "away_oreb": 10.0,
                "away_dreb": 30.0,
                "away_tov": 10.0,
                "away_ast": 20.0,
            }
        ]
    )

    long_df = build_team_game_efficiency(games)
    home = long_df.loc[long_df["is_home"]].iloc[0]
    away = long_df.loc[~long_df["is_home"]].iloc[0]

    assert home["pace"] == pytest.approx(96.0)
    assert home["off_rtg"] == pytest.approx(100.0 * 110.0 / 96.0)
    assert home["def_rtg"] == pytest.approx(100.0 * 100.0 / 96.0)
    assert home["net_rtg"] == pytest.approx(100.0 * 10.0 / 96.0)
    assert away["net_rtg"] == pytest.approx(-home["net_rtg"])

    # Four Factors conferidos a mao:
    # eFG% = (40 + 0.5 * 10) / 80 = 45 / 80 = 0.5625
    assert home["efg"] == pytest.approx(0.5625)
    # TOV% = 10 / (80 + 0.44 * 25 + 10) = 10 / 101
    assert home["tov_pct"] == pytest.approx(10.0 / 101.0)
    # ORB% = 10 / (10 + 30) = 0.25
    assert home["orb_pct"] == pytest.approx(0.25)
    # FTr = 25 / 80 = 0.3125
    assert home["ftr"] == pytest.approx(0.3125)
