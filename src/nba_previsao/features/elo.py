"""Bloco 1: Rating Elo dinamico ajustado por margem de vitoria e regressao sazonal.

O Elo mede a forca relativa de cada time levando em conta QUEM ele enfrentou:
vencer um time forte fora de casa rende muito mais pontos do que bater um time
fraco em casa.
"""

from __future__ import annotations

import pandas as pd

INITIAL_ELO: float = 1500.0
HOME_COURT_ADVANTAGE: float = 70.0
K_FACTOR: float = 20.0
SEASON_REGRESSION_WEIGHT: float = 0.25  # Puxa 25% em direcao a media 1500 entre temporadas


def expected_home_win_prob(
    home_elo: float,
    away_elo: float,
    home_advantage: float = HOME_COURT_ADVANTAGE,
) -> float:
    """Probabilidade esperada de vitoria do mandante segundo a curva logistica do Elo."""
    elo_diff = (home_elo + home_advantage) - away_elo
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


def mov_multiplier(point_diff: float, elo_diff_winner: float) -> float:
    """Multiplicador de Margem de Vitoria (padrao FiveThirtyEight para NBA).

    - Usa expoente 0.8 para dar retorno decrescente a placares muito elasticos.
    - Desconta no denominador quando um grande favorito vence (evita inflar Elo).
    """
    denom = max(7.5 + 0.006 * elo_diff_winner, 1.0)
    return ((abs(point_diff) + 3.0) ** 0.8) / denom


def compute_elo_features(
    games_df: pd.DataFrame,
    initial_elo: float = INITIAL_ELO,
    home_advantage: float = HOME_COURT_ADVANTAGE,
    k_factor: float = K_FACTOR,
    season_regression: float = SEASON_REGRESSION_WEIGHT,
) -> pd.DataFrame:
    """Calcula features de Elo estritamente PRE-JOGO em ordem cronologica.

    Regra anti-leakage:
    1. Primeiro registramos `home_elo_pre`, `away_elo_pre` e `elo_home_win_prob`.
    2. Somente se `is_completed == True`, atualizamos o Elo com o placar real.
    """
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    ratings: dict[int, float] = {}
    last_season: str | None = None

    records: list[dict[str, float | str]] = []

    for row in ordered.itertuples(index=False):
        season = str(row.season)

        # Ao iniciar uma nova temporada, aplicamos regressao a media (elenco muda nas ferias)
        if last_season is not None and season != last_season:
            for tid in list(ratings.keys()):
                ratings[tid] = (
                    (1.0 - season_regression) * ratings[tid]
                    + season_regression * initial_elo
                )
        last_season = season

        home_id = int(row.home_team_id)
        away_id = int(row.away_team_id)

        home_elo = ratings.get(home_id, initial_elo)
        away_elo = ratings.get(away_id, initial_elo)
        prob_home = expected_home_win_prob(home_elo, away_elo, home_advantage)

        # Passo A: grava apenas informacoes PRE-JOGO
        records.append(
            {
                "game_id": str(row.game_id),
                "home_elo_pre": home_elo,
                "away_elo_pre": away_elo,
                "diff_elo_pre": home_elo - away_elo,
                "elo_home_win_prob": prob_home,
            }
        )

        # Passo B: atualiza notas somente para jogos ja finalizados
        if bool(row.is_completed) and pd.notna(row.home_pts) and pd.notna(row.away_pts):
            home_pts = float(row.home_pts)
            away_pts = float(row.away_pts)
            home_won = 1.0 if home_pts > away_pts else 0.0

            if home_won == 1.0:
                elo_diff_winner = (home_elo + home_advantage) - away_elo
            else:
                elo_diff_winner = away_elo - (home_elo + home_advantage)

            mult = mov_multiplier(home_pts - away_pts, elo_diff_winner)
            delta = k_factor * mult * (home_won - prob_home)

            ratings[home_id] = home_elo + delta
            ratings[away_id] = away_elo - delta

    return pd.DataFrame(records)
