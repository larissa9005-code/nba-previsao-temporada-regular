"""Testes unitarios do Bloco 4 (Fadiga, descanso, B2B, 3-em-4 e road trip)."""

from __future__ import annotations

import pandas as pd

from nba_previsao.features.schedule_fatigue import compute_schedule_fatigue_features


def test_schedule_fatigue_detects_b2b_3in4_games_last_7d_and_road_trip() -> None:
    # Calendario de 1 time na temporada 2026-27:
    # Jogo 1: 20/11 (Casa) -> 1o jogo da temporada: rest=7, b2b=0, g7=0, 3in4=0, road=0
    # Jogo 2: 24/11 (Fora) -> 4 dias depois: rest=4, b2b=0, g7=1, 3in4=0, road=1
    # Jogo 3: 26/11 (Fora) -> 2 dias depois: rest=2, b2b=0, g7=2, 3in4=0, road=2
    # Jogo 4: 27/11 (Fora) -> 1 dia depois (B2B + 3o jogo em 4 noites: 24, 26, 27!):
    #                         rest=1, b2b=1, g7=3, 3in4=1, road=3
    long_df = pd.DataFrame(
        [
            {"game_id": "g1", "season": "2026-27", "game_date": pd.Timestamp("2026-11-20"), "team_id": 1, "is_home": True},
            {"game_id": "g2", "season": "2026-27", "game_date": pd.Timestamp("2026-11-24"), "team_id": 1, "is_home": False},
            {"game_id": "g3", "season": "2026-27", "game_date": pd.Timestamp("2026-11-26"), "team_id": 1, "is_home": False},
            {"game_id": "g4", "season": "2026-27", "game_date": pd.Timestamp("2026-11-27"), "team_id": 1, "is_home": False},
        ]
    )

    out = compute_schedule_fatigue_features(long_df).sort_values("game_id").reset_index(drop=True)

    # Jogo 1
    assert out.loc[0, "rest_days"] == 7.0
    assert out.loc[0, "is_b2b"] == 0.0
    assert out.loc[0, "games_last_7d"] == 0.0
    assert out.loc[0, "is_3in4"] == 0.0
    assert out.loc[0, "road_trip_len"] == 0.0

    # Jogo 4 (27/11): B2B + 3o jogo em 4 noites + 3o jogo seguido fora + 3 jogos nos ultimos 7 dias
    assert out.loc[3, "rest_days"] == 1.0
    assert out.loc[3, "is_b2b"] == 1.0
    assert out.loc[3, "games_last_7d"] == 3.0
    assert out.loc[3, "is_3in4"] == 1.0
    assert out.loc[3, "road_trip_len"] == 3.0
