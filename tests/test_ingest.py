"""Testes unitarios do Modulo 1 (Ingestao Bronze -> Silver e parse da agenda)."""

from __future__ import annotations

import pandas as pd

from nba_previsao.ingest.pipeline import build_silver_games
from nba_previsao.ingest.schedule import normalize_schedule_dataframe


def _sample_raw_team_games() -> pd.DataFrame:
    """Simula retorno bruto da nba_api (2 linhas por jogo + 1 jogo de playoffs)."""
    return pd.DataFrame(
        [
            # Jogo regular 1: BOS (Casa) vence NYK (Visitante) por 118 x 109
            {
                "GAME_ID": "0022500001",
                "SEASON": "2025-26",
                "GAME_DATE": "2025-10-22",
                "TEAM_ID": 1610612738,
                "TEAM_ABBREVIATION": "BOS",
                "MATCHUP": "BOS vs. NYK",
                "WL": "W",
                "PTS": 118,
                "FGM": 44,
                "FGA": 88,
                "FG3M": 18,
                "FG3A": 45,
                "FTM": 12,
                "FTA": 15,
                "OREB": 10,
                "DREB": 35,
                "TOV": 11,
                "AST": 29,
            },
            {
                "GAME_ID": "0022500001",
                "SEASON": "2025-26",
                "GAME_DATE": "2025-10-22",
                "TEAM_ID": 1610612752,
                "TEAM_ABBREVIATION": "NYK",
                "MATCHUP": "NYK @ BOS",
                "WL": "L",
                "PTS": 109,
                "FGM": 41,
                "FGA": 87,
                "FG3M": 12,
                "FG3A": 34,
                "FTM": 15,
                "FTA": 19,
                "OREB": 9,
                "DREB": 31,
                "TOV": 14,
                "AST": 23,
            },
            # Jogo de Playoffs (prefixo 004): DEVE ser descartado!
            {
                "GAME_ID": "0042500101",
                "SEASON": "2025-26",
                "GAME_DATE": "2026-04-20",
                "TEAM_ID": 1610612738,
                "TEAM_ABBREVIATION": "BOS",
                "MATCHUP": "BOS vs. NYK",
                "WL": "W",
                "PTS": 110,
                "FGM": 40,
                "FGA": 85,
                "FG3M": 15,
                "FG3A": 40,
                "FTM": 15,
                "FTA": 18,
                "OREB": 8,
                "DREB": 33,
                "TOV": 10,
                "AST": 25,
            },
            {
                "GAME_ID": "0042500101",
                "SEASON": "2025-26",
                "GAME_DATE": "2026-04-20",
                "TEAM_ID": 1610612752,
                "TEAM_ABBREVIATION": "NYK",
                "MATCHUP": "NYK @ BOS",
                "WL": "L",
                "PTS": 102,
                "FGM": 38,
                "FGA": 86,
                "FG3M": 11,
                "FG3A": 33,
                "FTM": 15,
                "FTA": 17,
                "OREB": 11,
                "DREB": 30,
                "TOV": 12,
                "AST": 21,
            },
        ]
    )


def test_build_silver_pairs_regular_games_and_filters_playoffs() -> None:
    raw = _sample_raw_team_games()
    silver = build_silver_games(raw)

    # Deve conter apenas o jogo "0022500001" (o "004..." de playoffs foi removido)
    assert len(silver) == 1
    row = silver.iloc[0]
    assert row["game_id"] == "0022500001"
    assert row["home_team_abbr"] == "BOS"
    assert row["away_team_abbr"] == "NYK"
    assert row["home_pts"] == 118.0
    assert row["away_pts"] == 109.0
    assert bool(row["is_completed"]) is True
    assert int(row["home_win"]) == 1


def test_build_silver_merges_future_schedule_without_duplicating_completed() -> None:
    raw = _sample_raw_team_games()
    schedule = pd.DataFrame(
        [
            # Ja existe encerrado -> nao deve duplicar nem sobrescrever
            {
                "game_id": "0022500001",
                "season": "2025-26",
                "game_date": pd.Timestamp("2025-10-22"),
                "home_team_id": 1610612738,
                "home_team_abbr": "BOS",
                "away_team_id": 1610612752,
                "away_team_abbr": "NYK",
                "game_status": 3,
            },
            # Jogo futuro -> deve entrar com is_completed=False e home_win=<NA>
            {
                "game_id": "0022500999",
                "season": "2025-26",
                "game_date": pd.Timestamp("2026-12-01"),
                "home_team_id": 1610612747,
                "home_team_abbr": "LAL",
                "away_team_id": 1610612744,
                "away_team_abbr": "GSW",
                "game_status": 1,
            },
        ]
    )

    silver = build_silver_games(raw, schedule_df=schedule)
    assert len(silver) == 2

    future_row = silver.loc[silver["game_id"] == "0022500999"].iloc[0]
    assert bool(future_row["is_completed"]) is False
    assert pd.isna(future_row["home_win"])
    assert pd.isna(future_row["home_pts"])


def test_normalize_schedule_keeps_only_regular_season_nba_games() -> None:
    raw_schedule = pd.DataFrame(
        [
            # Pre-temporada (001): ignorar
            {
                "seasonYear": "2026-27",
                "gameId": "0012600010",
                "gameDateEst": "2026-10-10T00:00:00Z",
                "gameStatus": 3,
                "homeTeam_teamId": 1610612738,
                "homeTeam_teamTricode": "BOS",
                "awayTeam_teamId": 1610612752,
                "awayTeam_teamTricode": "NYK",
            },
            # Temporada Regular (002): manter
            {
                "seasonYear": "2026-27",
                "gameId": "0022600001",
                "gameDateEst": "2026-10-20T00:00:00Z",
                "gameStatus": 1,
                "homeTeam_teamId": 1610612747,
                "homeTeam_teamTricode": "LAL",
                "awayTeam_teamId": 1610612744,
                "awayTeam_teamTricode": "GSW",
            },
        ]
    )

    season, df = normalize_schedule_dataframe(raw_schedule)
    assert season == "2026-27"
    assert len(df) == 1
    assert df.iloc[0]["game_id"] == "0022600001"
    assert df.iloc[0]["home_team_abbr"] == "LAL"
    assert df.iloc[0]["away_team_abbr"] == "GSW"


def test_build_silver_handles_neutral_site_games_with_both_at_matchups() -> None:
    """Jogos em quadra neutra (Paris, Las Vegas, Mexico) trazem 'AWAY @ HOME' nas duas linhas."""
    neutral_raw = pd.DataFrame(
        [
            {
                "GAME_ID": "0022400633",
                "SEASON": "2024-25",
                "GAME_DATE": "2025-01-25",
                "TEAM_ID": 1610612754,
                "TEAM_ABBREVIATION": "IND",
                "MATCHUP": "IND @ SAS",
                "WL": "W",
                "PTS": 136,
                "FGM": 50,
                "FGA": 90,
                "FG3M": 16,
                "FG3A": 35,
                "FTM": 20,
                "FTA": 24,
                "OREB": 11,
                "DREB": 36,
                "TOV": 10,
                "AST": 31,
            },
            {
                "GAME_ID": "0022400633",
                "SEASON": "2024-25",
                "GAME_DATE": "2025-01-25",
                "TEAM_ID": 1610612759,
                "TEAM_ABBREVIATION": "SAS",
                "MATCHUP": "IND @ SAS",
                "WL": "L",
                "PTS": 98,
                "FGM": 36,
                "FGA": 88,
                "FG3M": 10,
                "FG3A": 32,
                "FTM": 16,
                "FTA": 20,
                "OREB": 9,
                "DREB": 28,
                "TOV": 15,
                "AST": 22,
            },
        ]
    )

    silver = build_silver_games(neutral_raw)
    assert len(silver) == 1
    row = silver.iloc[0]
    assert row["home_team_abbr"] == "SAS"
    assert row["away_team_abbr"] == "IND"
    assert int(row["home_win"]) == 0
