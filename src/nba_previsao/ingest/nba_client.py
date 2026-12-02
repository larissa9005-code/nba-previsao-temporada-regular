"""Cliente resiliente para coletar box scores historicos da NBA via `nba_api`."""

from __future__ import annotations

import time
from typing import Callable

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
from nba_api.stats.static import teams as nba_teams

from nba_previsao.config import Settings, settings

# IDs oficiais das 30 franquias da NBA (filtra times internacionais/exibicao)
OFFICIAL_NBA_TEAM_IDS: frozenset[int] = frozenset(
    int(team["id"]) for team in nba_teams.get_teams()
)


def fetch_season_team_games(
    season: str,
    cfg: Settings = settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Baixa todos os registros de box score por equipe da Temporada Regular.

    Na API da NBA, cada partida aparece em duas linhas:
    - Mandante: coluna `MATCHUP` contem `" vs. "`
    - Visitante: coluna `MATCHUP` contem `" @ "`
    """
    last_error: Exception | None = None

    for attempt in range(1, cfg.api_max_retries + 1):
        try:
            finder = leaguegamefinder.LeagueGameFinder(
                league_id_nullable="00",
                season_nullable=season,
                season_type_nullable="Regular Season",
                timeout=cfg.api_timeout_seconds,
            )
            df = finder.get_data_frames()[0]

            if df.empty:
                return pd.DataFrame()

            # Filtra cirurgicamente apenas jogos de Temporada Regular ("002...")
            # e apenas as 30 franquias oficiais da NBA.
            df = df.copy()
            df["GAME_ID"] = df["GAME_ID"].astype(str)
            df["TEAM_ID"] = pd.to_numeric(df["TEAM_ID"], errors="coerce")
            mask_regular = df["GAME_ID"].str.startswith("002")
            mask_nba_team = df["TEAM_ID"].isin(OFFICIAL_NBA_TEAM_IDS)
            df = df.loc[mask_regular & mask_nba_team].copy()
            df["SEASON"] = season
            return df.reset_index(drop=True)

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < cfg.api_max_retries:
                wait_time = cfg.api_pause_seconds * (2 ** (attempt - 1))
                sleep_fn(wait_time)

    raise RuntimeError(
        f"Falha ao coletar temporada {season} na nba_api apos "
        f"{cfg.api_max_retries} tentativas: {last_error}"
    ) from last_error
