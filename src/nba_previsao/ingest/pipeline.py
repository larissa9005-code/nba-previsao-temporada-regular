"""Orquestracao da Camada Bronze -> Silver com cache incremental e validacao."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from nba_previsao.config import Settings, settings
from nba_previsao.ingest.injuries import fetch_current_injuries
from nba_previsao.ingest.nba_client import fetch_season_team_games
from nba_previsao.ingest.players_client import fetch_season_player_games
from nba_previsao.ingest.schedule import fetch_current_schedule
from nba_previsao.schemas import (
    BOX_SCORE_STAT_SUFFIXES,
    SILVER_BOX_SCORE_COLUMNS,
    SILVER_REQUIRED_COLUMNS,
    validate_silver_games,
)

# Mapa entre colunas brutas da nba_api (MAIUSCULAS) e nossos nomes padronizados
_RAW_STAT_MAP: dict[str, str] = {
    "PTS": "pts",
    "FGM": "fgm",
    "FGA": "fga",
    "FG3M": "fg3m",
    "FG3A": "fg3a",
    "FTM": "ftm",
    "FTA": "fta",
    "OREB": "oreb",
    "DREB": "dreb",
    "TOV": "tov",
    "AST": "ast",
}


@dataclass(frozen=True)
class IngestSummary:
    """Resumo amigavel exibido no terminal apos rodar `atualizar`."""

    seasons_loaded: list[str]
    active_season: str | None
    completed_games: int
    future_games: int
    min_completed_date: str | None
    max_completed_date: str | None
    next_game_date: str | None
    next_game_count: int
    silver_path: Path
    player_records_loaded: int = 0
    active_injuries_count: int = 0


def build_silver_games(
    raw_team_games: pd.DataFrame,
    schedule_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Transforma dados brutos (2 linhas/jogo) + agenda futura na Camada Silver.

    Passos principais:
    1. Mantem apenas jogos de Temporada Regular (`002...`) ja encerrados (`WL` em W/L).
    2. Separa mandantes (`" vs. "`) e visitantes (`" @ "`) e une pelo `game_id`.
    3. Calcula `home_win` (`1` ou `0`) apenas para jogos encerrados.
    4. Acrescenta jogos futuros da agenda com `is_completed=False` e `home_win=<NA>`.
    5. Valida 100% da tabela pelo contrato `validate_silver_games`.
    """
    completed_df = _pair_completed_games(raw_team_games)
    completed_ids = set(completed_df["game_id"].tolist())

    future_df = _build_future_games(schedule_df, completed_ids)

    parts = [df for df in (completed_df, future_df) if not df.empty]
    if not parts:
        empty = pd.DataFrame(columns=list(SILVER_REQUIRED_COLUMNS))
        return validate_silver_games(empty)

    silver = pd.concat(parts, ignore_index=True)
    silver["game_date"] = pd.to_datetime(silver["game_date"]).dt.normalize()
    silver["home_win"] = silver["home_win"].astype("Int8")
    silver["is_completed"] = silver["is_completed"].astype(bool)

    silver = (
        silver.loc[:, list(SILVER_REQUIRED_COLUMNS)]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    return validate_silver_games(silver)


def _pair_completed_games(raw_team_games: pd.DataFrame) -> pd.DataFrame:
    """Une a linha do mandante e a linha do visitante de cada jogo encerrado."""
    if raw_team_games is None or raw_team_games.empty:
        return pd.DataFrame(columns=list(SILVER_REQUIRED_COLUMNS))

    df = raw_team_games.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str)

    # Garante apenas jogos da Temporada Regular ja encerrados
    df = df.loc[df["GAME_ID"].str.startswith("002")].copy()
    if "WL" in df.columns:
        df = df.loc[df["WL"].isin(["W", "L"])].copy()

    # Converte estatisticas numericas de forma segura
    for raw_col in _RAW_STAT_MAP:
        if raw_col not in df.columns:
            df[raw_col] = np.nan
        df[raw_col] = pd.to_numeric(df[raw_col], errors="coerce")

    df = df.dropna(subset=["PTS", "TEAM_ID", "MATCHUP", "GAME_DATE"]).copy()
    df["TEAM_ID"] = df["TEAM_ID"].astype(int)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).dt.normalize()

    # Remove eventual duplicidade do mesmo time no mesmo jogo
    df = df.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="last")

    # Identifica mandante e visitante (cobre jogos normais e quadra neutra)
    # - Normal: mandante tem " vs. ", visitante tem " @ "
    # - Quadra neutra (ex.: Paris, Mexico, Las Vegas): ambos trazem "AWAY @ HOME";
    #   neste caso, quem aparece depois do " @ " e o mandante oficial.
    matchup_str = df["MATCHUP"].astype(str)
    team_abbr = df["TEAM_ABBREVIATION"].astype(str)

    is_vs = matchup_str.str.contains(" vs. ", regex=False)
    is_at = matchup_str.str.contains(" @ ", regex=False)
    right_team = matchup_str.str.split(" @ ", n=1).str[-1].str.strip()

    is_home = is_vs | (is_at & (team_abbr == right_team))
    is_away = is_at & (team_abbr != right_team)

    home_raw = df.loc[is_home].copy()
    away_raw = df.loc[is_away].copy()

    stat_raw_cols = list(_RAW_STAT_MAP.keys())

    home_cols = ["GAME_ID", "SEASON", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", *stat_raw_cols]
    home_rename = {
        "GAME_ID": "game_id",
        "SEASON": "season",
        "GAME_DATE": "game_date",
        "TEAM_ID": "home_team_id",
        "TEAM_ABBREVIATION": "home_team_abbr",
        **{raw_c: f"home_{clean_c}" for raw_c, clean_c in _RAW_STAT_MAP.items()},
    }
    home_clean = home_raw.loc[:, home_cols].rename(columns=home_rename)

    away_cols = ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", *stat_raw_cols]
    away_rename = {
        "GAME_ID": "game_id",
        "TEAM_ID": "away_team_id",
        "TEAM_ABBREVIATION": "away_team_abbr",
        **{raw_c: f"away_{clean_c}" for raw_c, clean_c in _RAW_STAT_MAP.items()},
    }
    away_clean = away_raw.loc[:, away_cols].rename(columns=away_rename)

    # Inner join garante que so mantemos partidas com os dois lados completos
    merged = home_clean.merge(away_clean, on="game_id", how="inner")

    # Descarta qualquer registro anomalo de empate (impossivel em jogo finalizado da NBA)
    merged = merged.loc[merged["home_pts"] != merged["away_pts"]].copy()

    merged["is_completed"] = True
    merged["home_win"] = (merged["home_pts"] > merged["away_pts"]).astype("Int8")

    return merged.loc[:, list(SILVER_REQUIRED_COLUMNS)]


def _build_future_games(
    schedule_df: pd.DataFrame | None,
    completed_ids: set[str],
) -> pd.DataFrame:
    """Formata os jogos futuros/agendados com alvo e box scores nulos."""
    if schedule_df is None or schedule_df.empty:
        return pd.DataFrame(columns=list(SILVER_REQUIRED_COLUMNS))

    fut = schedule_df.copy()
    fut["game_id"] = fut["game_id"].astype(str)

    # Inclui jogos agendados (1) ou em andamento (2) que ainda nao estao nos box scores
    mask_not_done = ~fut["game_id"].isin(completed_ids)
    if "game_status" in fut.columns:
        mask_not_done &= fut["game_status"].isin([1, 2])

    fut = fut.loc[mask_not_done].copy()
    if fut.empty:
        return pd.DataFrame(columns=list(SILVER_REQUIRED_COLUMNS))

    fut["is_completed"] = False
    fut["home_win"] = pd.Series(pd.NA, index=fut.index, dtype="Int8")
    for col in SILVER_BOX_SCORE_COLUMNS:
        fut[col] = np.nan

    return fut.loc[:, list(SILVER_REQUIRED_COLUMNS)]


def run_ingest_pipeline(
    cfg: Settings = settings,
    force_history: bool = False,
    progress_fn: Callable[[str], None] = print,
) -> IngestSummary:
    """Executa a coleta incremental (Bronze) e gera a tabela Silver validada."""
    cfg.ensure_directories()

    # 1. Baixa primeiro o calendario oficial da temporada ativa via ScheduleLeagueV2
    progress_fn(f"Baixando calendario oficial da NBA ({cfg.current_season})...")
    active_season, schedule_df = fetch_current_schedule(season=cfg.current_season, cfg=cfg)
    schedule_path = cfg.raw_dir / "schedule_latest.parquet"
    schedule_df.to_parquet(schedule_path, index=False)
    progress_fn(
        f"  -> Temporada ativa detectada: {active_season or 'desconhecida'} "
        f"({len(schedule_df)} jogos de temporada regular na agenda)."
    )

    # Garante que a temporada ativa esteja incluida na lista de temporadas a buscar
    seasons_to_process = list(cfg.seasons)
    if active_season and active_season not in seasons_to_process:
        seasons_to_process.append(active_season)

    # 2. Coleta incremental por temporada (Bronze)
    raw_frames: list[pd.DataFrame] = []
    seasons_loaded: list[str] = []

    for season in seasons_to_process:
        bronze_path = cfg.raw_dir / f"team_games_{season}.parquet"
        is_active = season in {active_season, cfg.current_season}
        must_fetch = force_history or is_active or not bronze_path.exists()

        if must_fetch:
            progress_fn(f"Coletando temporada {season} na nba_api...")
            df_season = fetch_season_team_games(season=season, cfg=cfg)
            if df_season.empty:
                progress_fn(f"  -> Temporada {season}: sem jogos encerrados ainda (ignorada).")
            else:
                df_season.to_parquet(bronze_path, index=False)
                raw_frames.append(df_season)
                seasons_loaded.append(season)
                progress_fn(
                    f"  -> Salvo em cache Bronze: {len(df_season)} registros de equipes "
                    f"({len(df_season) // 2} partidas)."
                )
            time.sleep(cfg.api_pause_seconds)
        else:
            df_cached = pd.read_parquet(bronze_path)
            raw_frames.append(df_cached)
            seasons_loaded.append(season)
            progress_fn(
                f"Temporada {season}: carregada do cache local "
                f"({len(df_cached) // 2} partidas)."
            )

    raw_all = pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()

    # 3. Transforma e valida a Camada Silver
    progress_fn("Montando e validando Camada Silver (games.parquet)...")
    silver_df = build_silver_games(raw_all, schedule_df=schedule_df)

    silver_path = cfg.processed_dir / "games.parquet"
    silver_df.to_parquet(silver_path, index=False)

    # 3b. [v2] Coleta incremental de box scores individuais (Bronze -> Silver jogadores)
    player_frames: list[pd.DataFrame] = []
    for season in seasons_to_process:
        p_bronze = cfg.raw_dir / f"player_games_{season}.parquet"
        is_active = season in {active_season, cfg.current_season}
        must_fetch_p = force_history or is_active or not p_bronze.exists()

        if must_fetch_p:
            progress_fn(f"Coletando box scores individuais {season} na nba_api...")
            df_p = fetch_season_player_games(season=season, cfg=cfg)
            if not df_p.empty:
                df_p.to_parquet(p_bronze, index=False)
                player_frames.append(df_p)
                progress_fn(f"  -> Salvo em cache Bronze jogadores: {len(df_p)} atuacoes.")
            time.sleep(cfg.api_pause_seconds)
        else:
            df_p_cached = pd.read_parquet(p_bronze)
            player_frames.append(df_p_cached)
            progress_fn(f"Jogadores {season}: carregados do cache local ({len(df_p_cached)} atuacoes).")

    player_records_loaded = 0
    if player_frames:
        all_players = pd.concat(player_frames, ignore_index=True)
        all_players["GAME_DATE"] = pd.to_datetime(all_players["GAME_DATE"]).dt.normalize()
        all_players = all_players.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"], keep="last")
        all_players = all_players.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID", "PLAYER_ID"]).reset_index(drop=True)
        all_players.to_parquet(cfg.processed_dir / "player_games.parquet", index=False)
        player_records_loaded = int(len(all_players))

    # 3c. [v2] Coleta do Injury Report diario (com fallback seguro se offline)
    injuries_path = cfg.raw_dir / "injuries_latest.parquet"
    active_injuries_count = 0
    try:
        progress_fn("Baixando Injury Report diario da NBA (ESPN)...")
        inj_df = fetch_current_injuries(cfg=cfg)
        inj_df.to_parquet(injuries_path, index=False)
        active_injuries_count = int(len(inj_df))
        progress_fn(f"  -> Injury Report atualizado: {active_injuries_count} jogadores listados.")
    except Exception as exc:  # noqa: BLE001
        progress_fn(f"  -> Aviso: nao foi possivel baixar Injury Report agora ({exc}).")
        if injuries_path.exists():
            active_injuries_count = int(len(pd.read_parquet(injuries_path)))

    # 4. Calcula estatisticas de resumo
    completed = silver_df.loc[silver_df["is_completed"]]
    future = silver_df.loc[~silver_df["is_completed"]]

    min_date = completed["game_date"].min().strftime("%Y-%m-%d") if not completed.empty else None
    max_date = completed["game_date"].max().strftime("%Y-%m-%d") if not completed.empty else None

    if not future.empty:
        next_dt = future["game_date"].min()
        next_game_date = next_dt.strftime("%Y-%m-%d")
        next_game_count = int((future["game_date"] == next_dt).sum())
    else:
        next_game_date = None
        next_game_count = 0

    return IngestSummary(
        seasons_loaded=seasons_loaded,
        active_season=active_season,
        completed_games=int(len(completed)),
        future_games=int(len(future)),
        min_completed_date=min_date,
        max_completed_date=max_date,
        next_game_date=next_game_date,
        next_game_count=next_game_count,
        silver_path=silver_path,
        player_records_loaded=player_records_loaded,
        active_injuries_count=active_injuries_count,
    )
