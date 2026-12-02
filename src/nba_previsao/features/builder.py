"""Orquestrador do Modulo 2: monta a Camada Gold (`matchup_features_v1.parquet`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_previsao.config import Settings, settings
from nba_previsao.features.efficiency import build_team_game_efficiency
from nba_previsao.features.elo import compute_elo_features
from nba_previsao.features.h2h import compute_h2h_features
from nba_previsao.features.players import PLAYER_FEATURES_V2, compute_player_features
from nba_previsao.features.rolling import compute_rolling_team_features
from nba_previsao.features.schedule_fatigue import compute_schedule_fatigue_features
from nba_previsao.schemas import validate_silver_games

# Colunas de identificacao e alvo (NAO entram como X no modelo)
METADATA_COLUMNS: tuple[str, ...] = (
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "home_team_abbr",
    "away_team_id",
    "away_team_abbr",
    "is_completed",
    "target_home_win",
)

# As 4 features exatas do Projeto 2 (para comparacao justa de baseline)
BASELINE_P2_FEATURES: tuple[str, ...] = (
    "p2_vit_diretas_3",
    "p2_vit_casa_5",
    "p2_vit_visitante_5",
    "p2_media_saldo_pontos_5",
)

# Conjunto oficial de features da v1 (MVP)
FEATURE_COLUMNS_V1: tuple[str, ...] = (
    # 1. Elo dinamico
    "home_elo_pre",
    "away_elo_pre",
    "diff_elo_pre",
    "elo_home_win_prob",
    # 2. Forma curta (EWMA 5 jogos)
    "home_net_rtg_ewm5",
    "away_net_rtg_ewm5",
    "diff_net_rtg_ewm5",
    "home_off_rtg_ewm5",
    "away_off_rtg_ewm5",
    "home_def_rtg_ewm5",
    "away_def_rtg_ewm5",
    "diff_efg_ewm5",
    "diff_pts_margin_ewm5",
    "diff_win_ewm5",
    # 3. Qualidade consolidada e Four Factors (EWMA 15 jogos)
    "home_net_rtg_ewm15",
    "away_net_rtg_ewm15",
    "diff_net_rtg_ewm15",
    "diff_off_rtg_ewm15",
    "diff_def_rtg_ewm15",
    "home_pace_ewm15",
    "away_pace_ewm15",
    "diff_efg_ewm15",
    "diff_opp_efg_ewm15",
    "diff_tov_pct_ewm15",
    "diff_opp_tov_pct_ewm15",
    "diff_orb_pct_ewm15",
    "diff_opp_orb_pct_ewm15",
    "diff_ftr_ewm15",
    "diff_opp_ftr_ewm15",
    "diff_win_ewm15",
    # 4. Forca acumulada na temporada e desempenho por mando
    "home_season_win_pct",
    "away_season_win_pct",
    "diff_season_win_pct",
    "diff_season_net_rtg",
    "home_venue_win_rate_10",
    "away_venue_win_rate_10",
    "diff_venue_win_rate_10",
    "diff_venue_net_rtg_10",
    # 5. Fadiga, descanso e calendario
    "home_rest_days",
    "away_rest_days",
    "diff_rest_days",
    "home_is_b2b",
    "away_is_b2b",
    "ctx_b2b_advantage",
    "home_games_last_7d",
    "away_games_last_7d",
    "diff_games_last_7d",
    "home_is_3in4",
    "away_is_3in4",
    "away_road_trip_len",
    # 6. Confronto direto (H2H) e contexto da temporada
    "h2h_home_win_rate_5",
    "h2h_home_margin_5",
    "h2h_games_count_5",
    "ctx_season_progress",
)

# Bloco v2.2: estabilidade da sequencia / vitorias apertadas (<= 5 pts)
CLUTCH_FEATURES_V22: tuple[str, ...] = (
    "home_close_wins_5",
    "away_close_wins_5",
    "diff_close_wins_5",
    "home_close_wins_10",
    "away_close_wins_10",
    "diff_close_wins_10",
)

# Conjunto oficial de features da v2.2 (54 v1 + 6 sequencia fragil + 18 jogadores/lesoes = 78)
FEATURE_COLUMNS_V2: tuple[str, ...] = (
    *FEATURE_COLUMNS_V1,
    *CLUTCH_FEATURES_V22,
    *PLAYER_FEATURES_V2,
)


def build_feature_table_v1(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Constroi a tabela Gold completa (v1 + colunas do baseline P2) sem leakage."""
    df = validate_silver_games(silver_df).sort_values(["game_date", "game_id"]).reset_index(
        drop=True
    )

    # 1. Elo pre-jogo
    elo_df = compute_elo_features(df)

    # 2. Eficiencia (long format) -> Rolling/EWMA + Fadiga
    long_df = build_team_game_efficiency(df)
    rolling_df = compute_rolling_team_features(long_df)
    fatigue_df = compute_schedule_fatigue_features(long_df)

    team_pre = rolling_df.merge(
        fatigue_df,
        on=["game_id", "team_id", "is_home"],
        how="inner",
    )

    # Separa lado mandante e lado visitante com prefixos `home_` e `away_`
    team_feat_cols = [c for c in team_pre.columns if c not in ("game_id", "team_id", "is_home")]

    home_pre = (
        team_pre.loc[team_pre["is_home"], ["game_id", *team_feat_cols]]
        .rename(columns={c: f"home_{c}" for c in team_feat_cols})
        .reset_index(drop=True)
    )
    away_pre = (
        team_pre.loc[~team_pre["is_home"], ["game_id", *team_feat_cols]]
        .rename(columns={c: f"away_{c}" for c in team_feat_cols})
        .reset_index(drop=True)
    )

    # 3. Confronto direto (H2H)
    h2h_df = compute_h2h_features(df)

    # 4. Junta todos os blocos pela chave unica `game_id`
    gold = (
        df[
            [
                "game_id",
                "season",
                "game_date",
                "home_team_id",
                "home_team_abbr",
                "away_team_id",
                "away_team_abbr",
                "is_completed",
                "home_win",
            ]
        ]
        .rename(columns={"home_win": "target_home_win"})
        .merge(elo_df, on="game_id", how="inner")
        .merge(home_pre, on="game_id", how="inner")
        .merge(away_pre, on="game_id", how="inner")
        .merge(h2h_df, on="game_id", how="inner")
    )

    # 5. Diferenciais (Casa - Visitante)
    diff_pairs = [
        "net_rtg_ewm5",
        "efg_ewm5",
        "pts_margin_ewm5",
        "win_ewm5",
        "net_rtg_ewm15",
        "off_rtg_ewm15",
        "def_rtg_ewm15",
        "efg_ewm15",
        "opp_efg_ewm15",
        "tov_pct_ewm15",
        "opp_tov_pct_ewm15",
        "orb_pct_ewm15",
        "opp_orb_pct_ewm15",
        "ftr_ewm15",
        "opp_ftr_ewm15",
        "win_ewm15",
        "season_win_pct",
        "season_net_rtg",
        "venue_win_rate_10",
        "venue_net_rtg_10",
        "rest_days",
        "games_last_7d",
        "close_wins_5",
        "close_wins_10",
    ]
    for metric in diff_pairs:
        gold[f"diff_{metric}"] = gold[f"home_{metric}"] - gold[f"away_{metric}"]

    # Vantagem de B2B: +1 se so o visitante jogou ontem, -1 se so o mandante jogou ontem
    gold["ctx_b2b_advantage"] = gold["away_is_b2b"] - gold["home_is_b2b"]

    # Progresso aproximado da temporada (0.0 no inicio -> 1.0 no fim)
    avg_played = 0.5 * (gold["home_season_games_played"] + gold["away_season_games_played"])
    gold["ctx_season_progress"] = np.clip(avg_played / 82.0, 0.0, 1.0)

    # Colunas exatas do Baseline Projeto 2 (limpas de data leakage)
    gold["p2_vit_casa_5"] = gold["home_p2_venue_win_rate_5"]
    gold["p2_vit_visitante_5"] = gold["away_p2_venue_win_rate_5"]
    gold["p2_media_saldo_pontos_5"] = gold["home_p2_pts_margin_5"] - gold["away_p2_pts_margin_5"]

    ordered_cols = list(
        dict.fromkeys(
            (*METADATA_COLUMNS, *FEATURE_COLUMNS_V1, *CLUTCH_FEATURES_V22, *BASELINE_P2_FEATURES)
        )
    )
    return (
        gold.loc[:, ordered_cols]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )


def run_feature_pipeline(cfg: Settings = settings) -> Path:
    """Le a Camada Silver, gera as features v1 e salva a Camada Gold em Parquet."""
    cfg.ensure_directories()
    silver_path = cfg.processed_dir / "games.parquet"
    if not silver_path.exists():
        raise FileNotFoundError(
            f"Arquivo Silver nao encontrado em {silver_path}. "
            "Execute `python -m nba_previsao atualizar` primeiro."
        )

    silver_df = pd.read_parquet(silver_path)
    gold_df = build_feature_table_v1(silver_df)

    gold_path = cfg.features_dir / "matchup_features_v1.parquet"
    gold_df.to_parquet(gold_path, index=False)
    return gold_path


def build_feature_table_v2(
    silver_df: pd.DataFrame,
    player_games_df: pd.DataFrame,
    injuries_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Constroi a tabela Gold v2 = Gold v1 + 18 features de jogadores/desfalques sem leakage."""
    gold_v1 = build_feature_table_v1(silver_df)
    player_feats = compute_player_features(silver_df, player_games_df, injuries_df=injuries_df)

    gold_v2 = gold_v1.merge(player_feats, on="game_id", how="inner")
    ordered_cols = list(
        dict.fromkeys((*METADATA_COLUMNS, *FEATURE_COLUMNS_V2, *BASELINE_P2_FEATURES))
    )
    return (
        gold_v2.loc[:, ordered_cols]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )


def run_feature_pipeline_v2(cfg: Settings = settings) -> Path:
    """Le Silver (jogos + jogadores) e Injury Report e salva `matchup_features_v2.parquet`."""
    cfg.ensure_directories()
    silver_path = cfg.processed_dir / "games.parquet"
    player_path = cfg.processed_dir / "player_games.parquet"
    injuries_path = cfg.raw_dir / "injuries_latest.parquet"

    if not silver_path.exists() or not player_path.exists():
        raise FileNotFoundError(
            "Arquivos Silver de jogos ou jogadores nao encontrados. "
            "Execute `python -m nba_previsao atualizar` primeiro."
        )

    silver_df = pd.read_parquet(silver_path)
    player_df = pd.read_parquet(player_path)
    injuries_df = pd.read_parquet(injuries_path) if injuries_path.exists() else None

    gold_v2 = build_feature_table_v2(silver_df, player_df, injuries_df=injuries_df)
    gold_v2_path = cfg.features_dir / "matchup_features_v2.parquet"
    gold_v2.to_parquet(gold_v2_path, index=False)
    return gold_v2_path
