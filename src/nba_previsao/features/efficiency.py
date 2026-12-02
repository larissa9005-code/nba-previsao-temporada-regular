"""Bloco 2: Eficiencia por 100 posses (ORtg, DRtg, Net Rating) e Four Factors.

Transforma os numeros brutos do box score em metricas ajustadas pelo ritmo
(Pace) e pelos 4 pilares estatisticos do basquete (Dean Oliver).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Constante classica da NBA para converter tentativas de lance livre em posses
FTA_POSSESSION_FACTOR: float = 0.44


def _safe_div(num: pd.Series, denom: pd.Series) -> pd.Series:
    """Divisao vetorizada segura: retorna NaN quando o denominador e zero ou nulo."""
    denom_clean = denom.where(denom > 0, np.nan)
    return num / denom_clean


def estimate_possessions(
    fga: pd.Series,
    oreb: pd.Series,
    tov: pd.Series,
    fta: pd.Series,
) -> pd.Series:
    """Estima o numero de posses de bola de uma equipe na partida."""
    return fga - oreb + tov + FTA_POSSESSION_FACTOR * fta


def build_team_game_efficiency(games_df: pd.DataFrame) -> pd.DataFrame:
    """Converte a tabela Silver (1 linha/jogo) em visao longa (2 linhas/jogo)
    com metricas de eficiencia e Four Factors por partida encerrada.

    Jogos futuros (`is_completed=False`) permanecem na tabela com estatisticas NaN
    para que os modulos de rolling e fadiga gerem suas features pre-jogo.
    """
    df = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    home_poss = estimate_possessions(
        df["home_fga"], df["home_oreb"], df["home_tov"], df["home_fta"]
    )
    away_poss = estimate_possessions(
        df["away_fga"], df["away_oreb"], df["away_tov"], df["away_fta"]
    )
    game_pace = 0.5 * (home_poss + away_poss)

    # Four Factors do mandante e do visitante na partida
    home_efg = _safe_div(df["home_fgm"] + 0.5 * df["home_fg3m"], df["home_fga"])
    away_efg = _safe_div(df["away_fgm"] + 0.5 * df["away_fg3m"], df["away_fga"])

    home_tov_pct = _safe_div(
        df["home_tov"],
        df["home_fga"] + FTA_POSSESSION_FACTOR * df["home_fta"] + df["home_tov"],
    )
    away_tov_pct = _safe_div(
        df["away_tov"],
        df["away_fga"] + FTA_POSSESSION_FACTOR * df["away_fta"] + df["away_tov"],
    )

    home_orb_pct = _safe_div(df["home_oreb"], df["home_oreb"] + df["away_dreb"])
    away_orb_pct = _safe_div(df["away_oreb"], df["away_oreb"] + df["home_dreb"])

    home_ftr = _safe_div(df["home_fta"], df["home_fga"])
    away_ftr = _safe_div(df["away_fta"], df["away_fga"])

    home_off_rtg = 100.0 * _safe_div(df["home_pts"], game_pace)
    away_off_rtg = 100.0 * _safe_div(df["away_pts"], game_pace)

    completed_float = df["is_completed"].astype(bool)
    home_win_float = pd.to_numeric(df["home_win"], errors="coerce").astype(float)
    away_win_float = np.where(completed_float, 1.0 - home_win_float, np.nan)

    home_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "team_id": df["home_team_id"],
            "team_abbr": df["home_team_abbr"],
            "is_home": True,
            "is_completed": completed_float,
            "win": home_win_float,
            "pts_margin": df["home_pts"] - df["away_pts"],
            "pace": game_pace,
            "off_rtg": home_off_rtg,
            "def_rtg": away_off_rtg,
            "net_rtg": home_off_rtg - away_off_rtg,
            "efg": home_efg,
            "opp_efg": away_efg,
            "tov_pct": home_tov_pct,
            "opp_tov_pct": away_tov_pct,
            "orb_pct": home_orb_pct,
            "opp_orb_pct": away_orb_pct,
            "ftr": home_ftr,
            "opp_ftr": away_ftr,
        }
    )

    away_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "team_id": df["away_team_id"],
            "team_abbr": df["away_team_abbr"],
            "is_home": False,
            "is_completed": completed_float,
            "win": away_win_float,
            "pts_margin": df["away_pts"] - df["home_pts"],
            "pace": game_pace,
            "off_rtg": away_off_rtg,
            "def_rtg": home_off_rtg,
            "net_rtg": away_off_rtg - home_off_rtg,
            "efg": away_efg,
            "opp_efg": home_efg,
            "tov_pct": away_tov_pct,
            "opp_tov_pct": home_tov_pct,
            "orb_pct": away_orb_pct,
            "opp_orb_pct": home_orb_pct,
            "ftr": away_ftr,
            "opp_ftr": home_ftr,
        }
    )

    long_df = (
        pd.concat([home_side, away_side], ignore_index=True)
        .sort_values(["team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )

    # Garantia explicita: jogos futuros nao possuem nenhuma estatistica de jogo preenchida
    stat_cols = [
        "win",
        "pts_margin",
        "pace",
        "off_rtg",
        "def_rtg",
        "net_rtg",
        "efg",
        "opp_efg",
        "tov_pct",
        "opp_tov_pct",
        "orb_pct",
        "opp_orb_pct",
        "ftr",
        "opp_ftr",
    ]
    long_df.loc[~long_df["is_completed"], stat_cols] = np.nan
    return long_df
