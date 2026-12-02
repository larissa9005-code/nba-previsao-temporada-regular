"""Bloco 3: Medias exponenciais (EWMA), acumulado sazonal e desempenho por mando.

Padrao anti-leakage usado em todas as series:
1. Calculamos a estatistica POS-JOGO apenas sobre linhas com `is_completed == True`.
2. Aplicamos `shift(1)` para deslocar em 1 jogo (cada partida enxerga so o passado).
3. Aplicamos `ffill()` para que jogos futuros consecutivos herdem o ultimo estado
   real conhecido do time (mantendo NaN no 1o jogo da temporada, sem passado).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EWM5_STATS: tuple[str, ...] = (
    "net_rtg",
    "off_rtg",
    "def_rtg",
    "efg",
    "pts_margin",
    "win",
)

_EWM15_STATS: tuple[str, ...] = (
    "net_rtg",
    "off_rtg",
    "def_rtg",
    "pace",
    "efg",
    "opp_efg",
    "tov_pct",
    "opp_tov_pct",
    "orb_pct",
    "opp_orb_pct",
    "ftr",
    "opp_ftr",
    "win",
)


def _pregame_ewm(series: pd.Series, completed: pd.Series, span: int) -> pd.Series:
    """Calcula EWMA estritamente pre-jogo ignorando linhas futuras sem placar."""
    post = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.loc[completed]
    if not valid.empty:
        post.loc[completed] = valid.ewm(span=span, min_periods=1).mean()
    return post.shift(1).ffill()


def _pregame_expanding_mean(series: pd.Series, completed: pd.Series) -> pd.Series:
    """Media acumulada na temporada estritamente pre-jogo."""
    post = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.loc[completed]
    if not valid.empty:
        post.loc[completed] = valid.expanding(min_periods=1).mean()
    return post.shift(1).ffill()


def _pregame_rolling_mean(
    series: pd.Series,
    completed: pd.Series,
    window: int,
    min_periods: int = 1,
) -> pd.Series:
    """Media movel simples estritamente pre-jogo sobre jogos encerrados."""
    post = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.loc[completed]
    if not valid.empty:
        post.loc[completed] = valid.rolling(window=window, min_periods=min_periods).mean()
    return post.shift(1).ffill()


def _pregame_rolling_sum(
    series: pd.Series,
    completed: pd.Series,
    window: int,
) -> pd.Series:
    """Soma movel simples estritamente pre-jogo sobre jogos encerrados."""
    post = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.loc[completed]
    if not valid.empty:
        post.loc[completed] = valid.rolling(window=window, min_periods=1).sum()
    return post.shift(1).ffill().fillna(0.0)


def compute_rolling_team_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona features pre-jogo de forma curta, media, sazonal e mando."""
    df = long_df.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
    result = df[["game_id", "team_id", "is_home"]].copy()

    # 1. Features DENTRO da temporada (evita misturar abril do ano passado com outubro)
    season_feature_cols: dict[str, pd.Series] = {}
    for col in _EWM5_STATS:
        season_feature_cols[f"{col}_ewm5"] = pd.Series(np.nan, index=df.index, dtype=float)
    for col in _EWM15_STATS:
        season_feature_cols[f"{col}_ewm15"] = pd.Series(np.nan, index=df.index, dtype=float)
    season_feature_cols["season_win_pct"] = pd.Series(np.nan, index=df.index, dtype=float)
    season_feature_cols["season_net_rtg"] = pd.Series(np.nan, index=df.index, dtype=float)
    season_feature_cols["season_games_played"] = pd.Series(0.0, index=df.index, dtype=float)
    season_feature_cols["close_wins_5"] = pd.Series(0.0, index=df.index, dtype=float)
    season_feature_cols["close_wins_10"] = pd.Series(0.0, index=df.index, dtype=float)

    for _, grp in df.groupby(["team_id", "season"], sort=False):
        idx = grp.index
        comp = grp["is_completed"].astype(bool)

        for col in _EWM5_STATS:
            season_feature_cols[f"{col}_ewm5"].loc[idx] = _pregame_ewm(grp[col], comp, span=5)

        for col in _EWM15_STATS:
            season_feature_cols[f"{col}_ewm15"].loc[idx] = _pregame_ewm(grp[col], comp, span=15)

        season_feature_cols["season_win_pct"].loc[idx] = _pregame_expanding_mean(grp["win"], comp)
        season_feature_cols["season_net_rtg"].loc[idx] = _pregame_expanding_mean(
            grp["net_rtg"], comp
        )
        # Numero de jogos ja concluidos na temporada ANTES deste jogo
        season_feature_cols["season_games_played"].loc[idx] = (
            comp.astype(float).cumsum().shift(1).fillna(0.0)
        )
        # Vitorias apertadas (diferenca <= 5 pts): sinal de sequencia fragil / clutch luck (v2.2)
        is_close_win = ((grp["win"] == 1.0) & (grp["pts_margin"] <= 5.0)).astype(float)
        season_feature_cols["close_wins_5"].loc[idx] = _pregame_rolling_sum(
            is_close_win, comp, window=5
        )
        season_feature_cols["close_wins_10"].loc[idx] = _pregame_rolling_sum(
            is_close_win, comp, window=10
        )

    for name, series in season_feature_cols.items():
        result[name] = series

    # 2. Features por MANDO (ultimos 10 jogos em casa ou fora) + Baseline Projeto 2 (5 jogos)
    result["venue_win_rate_10"] = np.nan
    result["venue_net_rtg_10"] = np.nan
    result["p2_venue_win_rate_5"] = np.nan
    result["p2_pts_margin_5"] = np.nan

    for _, grp in df.groupby(["team_id", "is_home"], sort=False):
        idx = grp.index
        comp = grp["is_completed"].astype(bool)
        result.loc[idx, "venue_win_rate_10"] = _pregame_rolling_mean(
            grp["win"], comp, window=10, min_periods=1
        )
        result.loc[idx, "venue_net_rtg_10"] = _pregame_rolling_mean(
            grp["net_rtg"], comp, window=10, min_periods=1
        )
        # Reproducao fiel do Projeto 2 (min_periods=3, janela=5)
        result.loc[idx, "p2_venue_win_rate_5"] = _pregame_rolling_mean(
            grp["win"], comp, window=5, min_periods=3
        )

    for _, grp in df.groupby("team_id", sort=False):
        idx = grp.index
        comp = grp["is_completed"].astype(bool)
        result.loc[idx, "p2_pts_margin_5"] = _pregame_rolling_mean(
            grp["pts_margin"], comp, window=5, min_periods=1
        )

    return result
