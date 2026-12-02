"""Bloco 5: Historico de confronto direto (Head-to-Head / H2H) estritamente pre-jogo."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def compute_h2h_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estatisticas de confronto direto usando apenas partidas encerradas anteriores.

    Produz:
    - `h2h_home_win_rate_5`: aproveitamento do mandante nos ultimos 5 confrontos.
    - `h2h_home_margin_5`: saldo medio de pontos do mandante nesses 5 confrontos.
    - `h2h_games_count_5`: quantos confrontos previos existem na janela (0 a 5).
    - `p2_vit_diretas_3`: aproveitamento do mandante nos ultimos 3 confrontos
      (reproducao limpa da feature do Projeto 2).
    """
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # Historico por par ordenado (min_id, max_id): lista de (winner_id, margin_for_min_id)
    history: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    records: list[dict[str, float | str]] = []

    for row in ordered.itertuples(index=False):
        home_id = int(row.home_team_id)
        away_id = int(row.away_team_id)
        pair = (min(home_id, away_id), max(home_id, away_id))
        past_games = history[pair]

        # Janela de 5 confrontos (v1)
        last_5 = past_games[-5:]
        if last_5:
            wins_5 = sum(1 for winner_id, _ in last_5 if winner_id == home_id)
            margins_5 = [
                margin if home_id == pair[0] else -margin for _, margin in last_5
            ]
            win_rate_5 = wins_5 / len(last_5)
            avg_margin_5 = float(np.mean(margins_5))
            count_5 = float(len(last_5))
        else:
            win_rate_5 = np.nan
            avg_margin_5 = np.nan
            count_5 = 0.0

        # Janela de 3 confrontos (Baseline Projeto 2)
        last_3 = past_games[-3:]
        if last_3:
            wins_3 = sum(1 for winner_id, _ in last_3 if winner_id == home_id)
            p2_vit_3 = wins_3 / len(last_3)
        else:
            p2_vit_3 = np.nan

        records.append(
            {
                "game_id": str(row.game_id),
                "h2h_home_win_rate_5": win_rate_5,
                "h2h_home_margin_5": avg_margin_5,
                "h2h_games_count_5": count_5,
                "p2_vit_diretas_3": p2_vit_3,
            }
        )

        # Atualiza o historico SOMENTE se o jogo ja foi concluido
        if bool(row.is_completed) and pd.notna(row.home_pts) and pd.notna(row.away_pts):
            home_pts = float(row.home_pts)
            away_pts = float(row.away_pts)
            winner_id = home_id if home_pts > away_pts else away_id
            margin_home = home_pts - away_pts
            margin_for_first = margin_home if home_id == pair[0] else -margin_home
            history[pair].append((winner_id, margin_for_first))

    return pd.DataFrame(records)
