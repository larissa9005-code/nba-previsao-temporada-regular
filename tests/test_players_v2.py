"""Testes unitarios e prova de ZERO Data Leakage da v2 (Jogadores e Lesoes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_previsao.features.players import (
    PLAYER_FEATURES_V2,
    compute_game_score,
    compute_player_features,
    parse_minutes,
)
from nba_previsao.ingest.injuries import (
    normalize_player_name,
    parse_espn_injuries_payload,
    status_to_play_probability,
)


def test_game_score_and_minutes_parsing() -> None:
    df = pd.DataFrame(
        [
            {
                "PTS": 30,
                "FGM": 10,
                "FGA": 20,
                "FTM": 8,
                "FTA": 10,
                "OREB": 2,
                "DREB": 8,
                "STL": 2,
                "AST": 5,
                "BLK": 1,
                "PF": 3,
                "TOV": 2,
            }
        ]
    )
    # 30 + 4 - 14 - 0.8 + 1.4 + 2.4 + 2 + 3.5 + 0.7 - 1.2 - 2 = 26.0
    assert compute_game_score(df).iloc[0] == pytest.approx(26.0)
    assert parse_minutes("34:30") == pytest.approx(34.5)
    assert parse_minutes(28) == pytest.approx(28.0)


def test_injury_name_normalization_and_expected_value_mapping() -> None:
    assert normalize_player_name("Nikola Jokić") == "nikola jokic"
    assert normalize_player_name("Gary Trent Jr.") == "gary trent"
    assert status_to_play_probability("Out") == 0.0
    assert status_to_play_probability("Questionable") == 0.50
    assert status_to_play_probability("Day-To-Day", "Ruled out for tonight") == 0.0
    assert status_to_play_probability("Probable") == 0.85

    payload = {
        "injuries": [
            {
                "displayName": "Los Angeles Lakers",
                "injuries": [
                    {
                        "status": "Out",
                        "shortComment": "Ankle",
                        "athlete": {"displayName": "LeBron James"},
                    }
                ],
            }
        ]
    }
    df = parse_espn_injuries_payload(payload)
    assert len(df) == 1
    assert df.iloc[0]["team_abbr"] == "LAL"
    assert df.iloc[0]["player_name_norm"] == "lebron james"
    assert df.iloc[0]["play_prob"] == 0.0


def _build_synthetic_games_and_players() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cria 8 jogos encerrados + 1 jogo futuro entre Time 1 (BOS) e Time 2 (LAL)."""
    games = []
    plogs = []
    # 4 jogadores de rotacao por time (p101 e o craque de BOS com 30 pts; p201 e o craque de LAL)
    rosters = {
        1: [(101, "Jayson Tatum", 30.0), (102, "Jaylen Brown", 22.0), (103, "Derrick White", 15.0), (104, "Al Horford", 10.0)],
        2: [(201, "LeBron James", 28.0), (202, "Anthony Davis", 26.0), (203, "Austin Reaves", 16.0), (204, "Rui Hachimura", 11.0)],
    }

    for i in range(8):
        gid = f"00299000{i:02d}"
        dt = pd.Timestamp("2026-11-01") + pd.Timedelta(days=i * 2)
        h_id, a_id = (1, 2) if i % 2 == 0 else (2, 1)
        games.append(
            {
                "game_id": gid,
                "season": "2026-27",
                "game_date": dt,
                "home_team_id": h_id,
                "home_team_abbr": "BOS" if h_id == 1 else "LAL",
                "away_team_id": a_id,
                "away_team_abbr": "BOS" if a_id == 1 else "LAL",
                "is_completed": True,
                "home_pts": 112.0,
                "away_pts": 105.0,
                "home_win": 1,
            }
        )
        for tid in (1, 2):
            for pid, pname, pts in rosters[tid]:
                # No jogo 5, o craque p101 de BOS desfalca (nao entra em quadra)
                if i == 5 and pid == 101:
                    continue
                plogs.append(
                    {
                        "SEASON": "2026-27",
                        "GAME_ID": gid,
                        "GAME_DATE": dt,
                        "TEAM_ID": tid,
                        "TEAM_ABBREVIATION": "BOS" if tid == 1 else "LAL",
                        "PLAYER_ID": pid,
                        "PLAYER_NAME": pname,
                        "MIN": 32.0,
                        "PTS": pts,
                        "FGM": pts / 2.5,
                        "FGA": pts / 1.5,
                        "FG3M": 2.0,
                        "FG3A": 5.0,
                        "FTM": 4.0,
                        "FTA": 5.0,
                        "OREB": 1.0,
                        "DREB": 5.0,
                        "AST": 4.0,
                        "STL": 1.0,
                        "BLK": 1.0,
                        "TOV": 2.0,
                        "PF": 2.0,
                        "PLUS_MINUS": 5.0,
                    }
                )

    # Jogo futuro (jogo 8): BOS (Casa) vs LAL (Visitante)
    games.append(
        {
            "game_id": "0029900099",
            "season": "2026-27",
            "game_date": pd.Timestamp("2026-11-30"),
            "home_team_id": 1,
            "home_team_abbr": "BOS",
            "away_team_id": 2,
            "away_team_abbr": "LAL",
            "is_completed": False,
            "home_pts": np.nan,
            "away_pts": np.nan,
            "home_win": pd.NA,
        }
    )

    return pd.DataFrame(games), pd.DataFrame(plogs)


def test_player_features_detect_historical_absence_and_future_injury_expected_value() -> None:
    games, plogs = _build_synthetic_games_and_players()
    injuries = pd.DataFrame(
        [
            {
                "team_abbr": "BOS",
                "player_name": "Jayson Tatum",
                "player_name_norm": "jayson tatum",
                "status": "Out",
                "play_prob": 0.0,
            },
            {
                "team_abbr": "LAL",
                "player_name": "LeBron James",
                "player_name_norm": "lebron james",
                "status": "Questionable",
                "play_prob": 0.5,
            },
        ]
    )

    feats = compute_player_features(games, plogs, injuries_df=injuries)

    # Jogo 5 (index 5): BOS e visitante e p101 (craque #1) desfalcou!
    g5 = feats.iloc[5]
    assert g5["away_top1_missing"] == pytest.approx(1.0)
    assert g5["home_top1_missing"] == pytest.approx(0.0)
    assert g5["away_missing_gmsc"] > 15.0

    # Jogo futuro (index 8): BOS perde 100% do craque #1 (Out), LAL perde 50% (Questionable)
    g_fut = feats.iloc[8]
    assert g_fut["home_top1_missing"] == pytest.approx(1.0)
    assert g_fut["away_top1_missing"] == pytest.approx(0.5)
    assert g_fut["diff_missing_gmsc"] > 0.0  # Casa perdeu mais impacto que Visitante


def test_zero_data_leakage_v2_under_future_player_stat_tampering() -> None:
    """Prova matematica de ZERO leakage nos box scores individuais:
    alterar todos os pontos/stats dos jogadores em `game_date >= D` para 999
    NAO pode alterar nenhuma feature v2 nos jogos `game_date <= D`!
    """
    games, plogs = _build_synthetic_games_and_players()
    cutoff = pd.Timestamp("2026-11-11")

    clean_feats = compute_player_features(games, plogs)

    # Sabota todas as pontuacoes e stats individuais de jogos >= cutoff
    sabotaged_plogs = plogs.copy()
    mask_tamper = sabotaged_plogs["GAME_DATE"] >= cutoff
    assert mask_tamper.sum() > 0
    sabotaged_plogs.loc[mask_tamper, "PTS"] = 999.0
    sabotaged_plogs.loc[mask_tamper, "AST"] = 50.0
    sabotaged_plogs.loc[mask_tamper, "TOV"] = 0.0

    sabotaged_feats = compute_player_features(games, sabotaged_plogs)

    past_mask = games["game_date"] <= cutoff
    cols = list(PLAYER_FEATURES_V2)
    pd.testing.assert_frame_equal(
        clean_feats.loc[past_mask, cols].reset_index(drop=True),
        sabotaged_feats.loc[past_mask, cols].reset_index(drop=True),
        check_exact=True,
    )
