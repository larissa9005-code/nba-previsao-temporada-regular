"""Bloco 4: Fadiga, descanso e logistica do calendario.

Usa exclusivamente as datas e mandos da agenda oficial da NBA (informacao
conhecida antes de qualquer jogo comecar — zero vazamento de placares).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_REST_DAYS: float = 7.0


def compute_schedule_fatigue_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula descanso, back-to-back, densidade semanal e sequencia fora de casa."""
    df = long_df.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
    out = df[["game_id", "team_id", "is_home"]].copy()

    rest_days = pd.Series(MAX_REST_DAYS, index=df.index, dtype=float)
    is_b2b = pd.Series(0.0, index=df.index, dtype=float)
    games_last_7d = pd.Series(0.0, index=df.index, dtype=float)
    is_3in4 = pd.Series(0.0, index=df.index, dtype=float)
    road_trip_len = pd.Series(0.0, index=df.index, dtype=float)

    for _, grp in df.groupby(["team_id", "season"], sort=False):
        idx = grp.index
        dates = pd.to_datetime(grp["game_date"])

        # Dias desde a partida anterior na mesma temporada (teto de 7 dias)
        diffs = dates.diff().dt.days.fillna(MAX_REST_DAYS).clip(lower=1.0, upper=MAX_REST_DAYS)
        rest_days.loc[idx] = diffs.to_numpy(dtype=float)
        is_b2b.loc[idx] = (diffs == 1.0).astype(float).to_numpy()

        # Densidade de jogos usando dias inteiros (independente de unidade ns/us no pandas 3)
        day_nums = (
            (dates - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
        ).to_numpy(dtype=np.int64)
        g7 = np.zeros(len(day_nums), dtype=float)
        g3in4 = np.zeros(len(day_nums), dtype=float)

        for pos, current_day in enumerate(day_nums):
            # Jogos estritamente anteriores dentro da janela [d - 7, d - 1]
            left_7 = int(np.searchsorted(day_nums, current_day - 7, side="left"))
            right_prev = int(np.searchsorted(day_nums, current_day, side="left"))
            g7[pos] = float(max(right_prev - left_7, 0))

            # 3o jogo em 4 noites: >= 2 jogos nos 3 dias imediatamente anteriores
            left_3 = int(np.searchsorted(day_nums, current_day - 3, side="left"))
            g3in4[pos] = 1.0 if (right_prev - left_3) >= 2 else 0.0

        games_last_7d.loc[idx] = g7
        is_3in4.loc[idx] = g3in4

        # Sequencia consecutiva de jogos fora de casa (incluindo o jogo atual)
        away_streak = np.zeros(len(grp), dtype=float)
        streak = 0
        for pos, home_flag in enumerate(grp["is_home"].to_numpy(dtype=bool)):
            if home_flag:
                streak = 0
            else:
                streak += 1
            away_streak[pos] = float(streak)
        road_trip_len.loc[idx] = away_streak

    out["rest_days"] = rest_days
    out["is_b2b"] = is_b2b
    out["games_last_7d"] = games_last_7d
    out["is_3in4"] = is_3in4
    out["road_trip_len"] = road_trip_len
    return out
