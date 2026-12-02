"""Coleta do calendario oficial da NBA (jogos de hoje e futuros) via `nba_api`."""

from __future__ import annotations

import time
from typing import Callable

import pandas as pd
from nba_api.stats.endpoints import scheduleleaguev2

from nba_previsao.config import Settings, settings
from nba_previsao.ingest.nba_client import OFFICIAL_NBA_TEAM_IDS

_SCHEDULE_COLUMNS = [
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "home_team_abbr",
    "away_team_id",
    "away_team_abbr",
    "game_status",
]


def normalize_schedule_dataframe(
    raw_df: pd.DataFrame,
    default_season: str = "",
) -> tuple[str | None, pd.DataFrame]:
    """Padroniza o DataFrame do `ScheduleLeagueV2` mantendo apenas Temporada Regular."""
    if raw_df is None or raw_df.empty:
        return default_season or None, pd.DataFrame(columns=_SCHEDULE_COLUMNS)

    df = raw_df.copy()
    df["game_id"] = df["gameId"].astype(str)

    # Prefixo "002" garante apenas jogos de Temporada Regular
    df = df.loc[df["game_id"].str.startswith("002")].copy()
    if df.empty:
        return default_season or None, pd.DataFrame(columns=_SCHEDULE_COLUMNS)

    df["home_team_id"] = pd.to_numeric(df["homeTeam_teamId"], errors="coerce")
    df["away_team_id"] = pd.to_numeric(df["awayTeam_teamId"], errors="coerce")
    mask_nba = df["home_team_id"].isin(OFFICIAL_NBA_TEAM_IDS) & df["away_team_id"].isin(
        OFFICIAL_NBA_TEAM_IDS
    )
    df = df.loc[mask_nba].copy()

    # `gameDateEst` traz a data oficial do calendario da NBA (fuso Eastern)
    date_source = df["gameDateEst"] if "gameDateEst" in df.columns else df["gameDate"]
    parsed_dates = pd.to_datetime(date_source, errors="coerce")
    if parsed_dates.dt.tz is not None:
        parsed_dates = parsed_dates.dt.tz_localize(None)
    df["game_date"] = parsed_dates.dt.normalize()
    df = df.dropna(subset=["game_date"]).copy()

    season_year = (
        str(df["seasonYear"].iloc[0])
        if "seasonYear" in df.columns and not df["seasonYear"].isna().all()
        else default_season
    )
    df["season"] = season_year
    df["home_team_id"] = df["home_team_id"].astype(int)
    df["away_team_id"] = df["away_team_id"].astype(int)
    df["home_team_abbr"] = df["homeTeam_teamTricode"].astype(str)
    df["away_team_abbr"] = df["awayTeam_teamTricode"].astype(str)
    df["game_status"] = pd.to_numeric(df["gameStatus"], errors="coerce").fillna(1).astype(int)

    clean = (
        df.loc[:, _SCHEDULE_COLUMNS]
        .drop_duplicates(subset=["game_id"], keep="last")
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    return season_year or None, clean


def fetch_current_schedule(
    season: str | None = None,
    cfg: Settings = settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str | None, pd.DataFrame]:
    """Baixa o calendario oficial da temporada ativa via `ScheduleLeagueV2`."""
    target_season = season or cfg.current_season
    last_error: Exception | None = None

    for attempt in range(1, cfg.api_max_retries + 1):
        try:
            endpoint = scheduleleaguev2.ScheduleLeagueV2(
                league_id="00",
                season=target_season,
                timeout=cfg.api_timeout_seconds,
            )
            raw_df = endpoint.get_data_frames()[0]
            return normalize_schedule_dataframe(raw_df, default_season=target_season)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < cfg.api_max_retries:
                sleep_fn(cfg.api_pause_seconds * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"Falha ao baixar calendario da NBA ({target_season}) apos "
        f"{cfg.api_max_retries} tentativas: {last_error}"
    ) from last_error
