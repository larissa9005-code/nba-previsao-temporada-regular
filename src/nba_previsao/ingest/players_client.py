"""Coleta historica de box scores individuais por temporada via `nba_api` (v2)."""

from __future__ import annotations

import time
from typing import Callable

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

from nba_previsao.config import Settings, settings
from nba_previsao.ingest.nba_client import OFFICIAL_NBA_TEAM_IDS

# Colunas necessarias para calcular Game Score (Hollinger), minutos e rotacao
PLAYER_LOG_COLUMNS: tuple[str, ...] = (
    "SEASON",
    "GAME_ID",
    "GAME_DATE",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "PLAYER_ID",
    "PLAYER_NAME",
    "MATCHUP",
    "MIN",
    "PTS",
    "FGM",
    "FGA",
    "FG3M",
    "FG3A",
    "FTM",
    "FTA",
    "OREB",
    "DREB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
    "PLUS_MINUS",
)


def fetch_season_player_games(
    season: str,
    cfg: Settings = settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Baixa todos os box scores individuais da Temporada Regular (`002...`).

    Uma unica chamada retorna ~25.000 registros para uma temporada completa.
    """
    last_error: Exception | None = None

    for attempt in range(1, cfg.api_max_retries + 1):
        try:
            endpoint = leaguegamelog.LeagueGameLog(
                player_or_team_abbreviation="P",
                season=season,
                season_type_all_star="Regular Season",
                timeout=cfg.api_timeout_seconds,
            )
            df = endpoint.get_data_frames()[0]
            if df.empty:
                return pd.DataFrame(columns=list(PLAYER_LOG_COLUMNS))

            df = df.copy()
            df["GAME_ID"] = df["GAME_ID"].astype(str)
            df["TEAM_ID"] = pd.to_numeric(df["TEAM_ID"], errors="coerce")
            df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce")

            mask_regular = df["GAME_ID"].str.startswith("002")
            mask_nba = df["TEAM_ID"].isin(OFFICIAL_NBA_TEAM_IDS)
            df = df.loc[mask_regular & mask_nba].dropna(subset=["TEAM_ID", "PLAYER_ID"]).copy()

            df["SEASON"] = season
            df["TEAM_ID"] = df["TEAM_ID"].astype(int)
            df["PLAYER_ID"] = df["PLAYER_ID"].astype(int)

            # Garante presenca de todas as colunas padronizadas
            for col in PLAYER_LOG_COLUMNS:
                if col not in df.columns:
                    df[col] = 0.0

            return df.loc[:, list(PLAYER_LOG_COLUMNS)].reset_index(drop=True)

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < cfg.api_max_retries:
                sleep_fn(cfg.api_pause_seconds * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"Falha ao coletar box scores individuais ({season}) apos "
        f"{cfg.api_max_retries} tentativas: {last_error}"
    ) from last_error
